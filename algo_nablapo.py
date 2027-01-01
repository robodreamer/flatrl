"""ALGORITHM: first-order policy optimization through a differentiable simulator with gradient-derived action targets.

Per update: a 64-step window starts from the previous window's end or a uniform sample of the collector's FIFO replay.
The window is unrolled with the deterministic actor plus small noise;
J = sum_t gamma^t r_t (episode-aware), plus gamma^k V(s) at the window end and at truncations (none at terminations),
minus a smooth penalty on the termination errors. dJ/da_t comes from the physics adjoint (per-sample cotangent clip to
kappa x the batch median at every step, rematerialized physics). The actor is then regressed for M minibatch steps
onto targets a_t + eta dJ/da_t, eta set so the target step has RMS step_rms in joint-setpoint units (rad), with
global-norm clipping. The critic is fit to TD(lambda) targets of the window. Needs an env whose step is
differentiable (task_g1_velocity_nabla). Same contract as algo_ppo.py: train / controller / save / load / export_actor.
"""
import time
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class Cfg:
    iters: int = 6000; horizon: int = 64; gamma: float = 0.99; lam: float = 0.95
    act_noise: float = 0.1                 # exploration noise std in action units (setpoint = default + 0.25 a)
    cot_clip: float = 3.0                  # per-sample cotangent clip: kappa x batch median (0: off)
    step_rms: float = 0.03                 # target step RMS in setpoint units (rad)
    step_floor: float = 0.3                # target step follows the lr cosine down to this fraction
    tgt_steps: int = 8; tgt_batch: int = 16384; lr: float = 6e-4; decay_iters: int = 16000; warmup: int = 100
    max_grad: float = 1.0                  # global-norm clip of every optimizer
    critic_lr: float = 5e-4; critic_steps: int = 8; critic_batch: int = 16384
    term_pen: float = 2.0; term_offsets: tuple = (0.08, 0.10)
    hidden: tuple = (512, 256, 128); obs_norm: bool = True; remat: bool = True
    eval_every: int = 50; budget_s: float = 0.0
    replay_rows: int = 0                   # FIFO capacity in batches of num_envs states (0: continue windows)
    collect_steps: int = 8                 # no-gradient collector steps per update when replay is enabled
    budget_include_eval: bool = False     # count periodic evaluation toward the optimization wall-clock budget
    ema_decay: float = 0.0                 # evaluate and save EMA actor weights when positive
    budget_lr_floor: float = 0.0           # after warmup, decay actor LR linearly to this fraction of lr


def mlp(i, o, h):
    L, d = [], i
    for k in h: L += [nn.Linear(d, k), nn.ELU()]; d = k
    return nn.Sequential(*L, nn.Linear(d, o))


class RMS(nn.Module):
    def __init__(self, d):
        super().__init__(); self.register_buffer('mean', torch.zeros(d)); self.register_buffer('var', torch.ones(d)); self.register_buffer('n', torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]); b = x.shape[0]; m, v = x.mean(0), x.var(0, unbiased=False); tot = self.n + b; d = m - self.mean
        self.mean += d * b / tot; self.var = (self.var * self.n + v * b + d ** 2 * self.n * b / tot) / tot; self.n = tot

    def forward(self, x): return ((x - self.mean) / (self.var.sqrt() + 1e-5)).clamp(-10, 10)


class Actor(nn.Module):
    def __init__(self, od, ad, cfg):
        super().__init__(); self.f = mlp(od, ad, cfg.hidden); self.rms = RMS(od); self.norm = cfg.obs_norm

    def mean(self, o): return self.f(self.rms(o) if self.norm else o)


def controller(actor):
    @torch.no_grad()
    def ctrl(od, env): return actor.mean(od['obs'])
    return ctrl


def save(path, actor, critic, cfg, env, **meta):
    torch.save({'algo': 'nablapo', 'cfg': asdict(cfg), 'dims': (env.obs_dim, env.action_dim), 'sd': actor.state_dict(),
                'critic': critic.state_dict(), **meta}, path)


def _cfg(d): return Cfg(**{**d, 'hidden': tuple(d['hidden']), 'term_offsets': tuple(d['term_offsets'])})


def load(path, env, expert, device):
    ck = torch.load(path, map_location=device); a = Actor(*ck['dims'], _cfg(ck['cfg'])).to(device); a.load_state_dict(ck['sd']); return controller(a)


class _Mean(nn.Module):
    def __init__(self, a): super().__init__(); self.a = a
    def forward(self, o): return self.a.mean(o)


def export_actor(path, device='cpu'):
    ck = torch.load(path, map_location=device); a = Actor(*ck['dims'], _cfg(ck['cfg'])); a.load_state_dict(ck['sd']); return _Mean(a).eval(), False


def cosine(it, cfg, floor):
    w = min(1.0, (it + 1) / max(cfg.warmup, 1)); x = min(it / max(cfg.decay_iters, 1), 1.0)
    return w * (floor + (1 - floor) * 0.5 * (1 + torch.cos(torch.tensor(x * torch.pi)).item()))


def term_penalty(info, cfg):
    pen = 0.0
    for (e, h), d in zip(info['hazards'], cfg.term_offsets): pen = pen + ((e - d).clamp(min=0) / (h - d)) ** 2
    return -cfg.term_pen * 0.02 * pen


def window(env, actor, critic, cfg):
    """Unroll one window; returns J (per env), the deltas (dJ/da leaves), stored obs / priv / rewards / masks for the fits."""
    H, N, dev = cfg.horizon, env.num_envs, env.device
    env.detach(); od = env.observe()
    if cfg.obs_norm: actor.rms.update(od['obs']); critic.rms.update(od['priv'])
    disc = torch.ones(N, device=dev); J = torch.zeros(N, device=dev)
    rec = {k: [] for k in ('obs', 'priv', 'a', 'r', 'term', 'trunc', 'vnext')}; deltas, stages, terms = [], {}, {}
    for t in range(H):
        obs = od['obs'].detach(); priv = od['priv'].detach()
        with torch.no_grad(): a_pi = actor.mean(obs) + cfg.act_noise * torch.randn(N, env.action_dim, device=dev)
        # closed loop: the policy's feedback on later states stays in the graph (its input Jacobian), params frozen
        fb = actor.mean(od['obs']) - actor.mean(obs)
        delta = torch.zeros_like(a_pi, requires_grad=True); a = a_pi + fb + delta
        od, r, done, info = env.step(a, remat=cfg.remat)
        r = r + term_penalty(info, cfg)
        term = info['fall'].float(); trunc = info['timeout'].float()
        with torch.no_grad(): vT = critic(info['terminal_priv']).squeeze(-1) if info['terminal_priv'] is not None else torch.zeros(N, device=dev)
        J = J + disc * r + disc * cfg.gamma * trunc * vT
        disc = torch.where(done, torch.ones_like(disc), disc * cfg.gamma)
        for k, v in zip(rec, (obs, priv, a_pi, r.detach(), term, trunc, vT)): rec[k].append(v)
        deltas.append(delta)
        for k, x in info['stages'].items(): stages[k] = stages.get(k, 0.0) + x.abs().mean().item() / H
        for k, x in info['terms'].items(): terms[k] = terms.get(k, 0.0) + x.detach().mean().item() / H
    J = J + disc * critic(od['priv']).squeeze(-1)
    rec['last_priv'] = od['priv'].detach()
    return J, deltas, {k: (torch.stack(v) if isinstance(v, list) else v) for k, v in rec.items()}, stages, terms


class Critic(nn.Module):
    def __init__(self, pd, cfg):
        super().__init__(); self.f = mlp(pd, 1, cfg.hidden); self.rms = RMS(pd); self.norm = cfg.obs_norm
    def forward(self, p): return self.f(self.rms(p) if self.norm else p)


def td_lambda(rec, critic, cfg):
    with torch.no_grad():
        H = rec['r'].shape[0]; V = critic(rec['priv'].reshape(-1, rec['priv'].shape[-1])).reshape(H, -1)
        nxt = critic(rec['last_priv']).squeeze(-1); G = nxt; out = []
        for t in reversed(range(H)):
            done = torch.maximum(rec['term'][t], rec['trunc'][t])
            vn = nxt if t == H - 1 else V[t + 1]
            boot = torch.where(done > 0, rec['vnext'][t] * rec['trunc'][t], (1 - cfg.lam) * vn + cfg.lam * G)
            G = rec['r'][t] + cfg.gamma * boot; out.append(G)
        return torch.stack(out[::-1])


def train(env, cfg, expert, run, eval_fn):
    dev, N = env.device, env.num_envs
    actor = Actor(env.obs_dim, env.action_dim, cfg).to(dev); critic = Critic(env.priv_dim, cfg).to(dev)
    if not 0.0 <= cfg.ema_decay < 1.0:
        raise ValueError('ema_decay must be in [0, 1)')
    if not 0.0 <= cfg.budget_lr_floor <= 1.0 or (cfg.budget_lr_floor and cfg.budget_s <= 0):
        raise ValueError('budget_lr_floor must be in [0, 1] and needs a positive budget_s when enabled')
    ema_actor = deepcopy(actor).requires_grad_(False) if cfg.ema_decay else None
    eval_actor = actor if ema_actor is None else ema_actor
    aopt = torch.optim.Adam(actor.parameters(), lr=cfg.lr); copt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    env.cot_kappa = cfg.cot_clip; env.reset(); t0 = time.time(); eval_t = 0.0; last = {}; steps_done = 0
    scale = getattr(env, 'action_scale', 0.25)
    if cfg.replay_rows < 0 or (cfg.replay_rows and cfg.collect_steps < 1):
        raise ValueError('replay_rows must be nonnegative and collect_steps must be positive when replay is enabled')
    if cfg.replay_rows:
        collector = type(env)(env.cfg, dev)
        collect_obs = collector.observe()['obs']
        replay = torch.empty((cfg.replay_rows, *collector.pack_state().shape), device=dev).flatten(0, 1)
        collected = 0
    max_update_s = max_eval_s = 0.0
    decay_start_s = None
    for it in range(cfg.iters):
        update_start = time.time()
        if cfg.replay_rows:
            with torch.no_grad():
                for _ in range(cfg.collect_steps):
                    start = collected % replay.shape[0]
                    replay[start:start + N] = collector.pack_state()
                    action = actor.mean(collect_obs) + cfg.act_noise * torch.randn(N, env.action_dim, device=dev)
                    collect_obs = collector.step(action)[0]['obs']
                    collected += N
                pick = torch.randint(min(collected, replay.shape[0]), (N,), device=dev)
                env.unpack_state(replay[pick])
        for p in actor.parameters(): p.requires_grad_(False)
        J, deltas, rec, stages, terms = window(env, actor, critic, cfg)
        g = torch.autograd.grad(-J.mean(), deltas, allow_unused=True)
        for p in actor.parameters(): p.requires_grad_(True)
        g = torch.stack([torch.zeros_like(d) if x is None else x for x, d in zip(g, deltas)]); asc = -g
        asc = torch.where(torch.isfinite(asc), asc, 0.); nrm = asc.norm(dim=-1); live = nrm > 0
        if cfg.cot_clip > 0 and live.any(): asc = asc * (cfg.cot_clip * nrm[live].median() / (nrm + 1e-30)).clamp(max=1.)[..., None]
        delta = cfg.step_rms * cosine(it, cfg, cfg.step_floor)
        eta = delta / ((asc[live] * scale) ** 2).mean().clamp(min=1e-30).sqrt() if live.any() else 0.
        tgt = rec['a'] + eta * asc; obs = rec['obs'].reshape(-1, env.obs_dim); tgt = tgt.reshape(-1, env.action_dim); w = live.reshape(-1).float()
        actor_lr = cfg.lr * cosine(it, cfg, 1.0)
        if cfg.budget_lr_floor and it + 1 >= cfg.warmup:
            elapsed = update_start - t0 - (0.0 if cfg.budget_include_eval else eval_t)
            if decay_start_s is None: decay_start_s = elapsed
            progress = min(1.0, (elapsed - decay_start_s) / max(cfg.budget_s - decay_start_s, 1e-6))
            actor_lr *= 1.0 - (1.0 - cfg.budget_lr_floor) * progress
        for gp in aopt.param_groups: gp['lr'] = actor_lr
        for _ in range(cfg.tgt_steps):
            i = torch.randint(0, obs.shape[0], (cfg.tgt_batch,), device=dev)
            loss = ((((actor.mean(obs[i]) - tgt[i]) * scale) ** 2).mean(-1) * w[i]).sum() / w[i].sum().clamp(min=1)
            aopt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad); aopt.step()
        if ema_actor is not None:
            with torch.no_grad():
                for averaged, online in zip(ema_actor.parameters(), actor.parameters()):
                    averaged.lerp_(online, 1.0 - cfg.ema_decay)
        R = td_lambda(rec, critic, cfg).reshape(-1); P = rec['priv'].reshape(-1, env.priv_dim)
        for _ in range(cfg.critic_steps):
            i = torch.randint(0, P.shape[0], (cfg.critic_batch,), device=dev)
            closs = (critic(P[i]).squeeze(-1) - R[i]).pow(2).mean()
            copt.zero_grad(); closs.backward(); nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad); copt.step()
        now = time.time(); train_wall_s = now - t0
        steps_done = (it + 1) * cfg.horizon * N; train_s = train_wall_s - eval_t
        out = cfg.budget_s > 0 and train_s > cfg.budget_s
        scheduled_eval = it % cfg.eval_every == 0 or it == cfg.iters - 1
        if cfg.budget_include_eval and cfg.budget_s > 0:
            max_update_s = max(max_update_s, now - update_start)
            reserve = max_update_s + (max_eval_s if scheduled_eval else 0.0)
            out = train_wall_s + reserve >= cfg.budget_s
        if it % 10 == 0 or out:
            run.log(it, train_s=round(train_s, 2), env_steps=steps_done, sps=steps_done / max(train_s, 1e-6), J=J.mean().item(), tgt_loss=loss.item(), critic_loss=closs.item(),
                    eta=float(eta), clip_frac=float(((nrm > cfg.cot_clip * nrm[live].median()) & live).float().sum() / live.sum().clamp(min=1)) if live.any() else 0.,
                    fall_rate=rec['term'].mean().item(), timeout_rate=rec['trunc'].mean().item(), penalty_scale=float(env.scale),
                    train_wall_s=round(train_wall_s, 2), collector_steps=collected if cfg.replay_rows else 0,
                    gpu_mem_peak_gb=torch.cuda.max_memory_allocated() / 1e9, **({'lr': actor_lr} if cfg.budget_lr_floor else {}),
                    **{f'train/rew_{k}': v for k, v in terms.items()}, **{f'train/stage_{k}_mean_abs': v for k, v in stages.items()})
        if scheduled_eval or out:
            if ema_actor is not None: ema_actor.rms.load_state_dict(actor.rms.state_dict())
            te = time.time(); last = eval_fn(controller(eval_actor)); eval_s = time.time() - te; eval_t += eval_s
            max_eval_s = max(max_eval_s, eval_s)
            run.log(it, train_s=round(train_s, 2), train_wall_s=round(train_wall_s, 2), env_steps=steps_done, **last)
            save(run.path('ckpt', f'it_{it:04d}.pt'), eval_actor, critic, cfg, env, it=it, env_steps=steps_done, train_s=train_s)
        if out: break
    save(run.path('ckpt', 'last.pt'), eval_actor, critic, cfg, env, it=it, env_steps=steps_done, train_s=train_s)
    return {'train_s': time.time() - t0 - eval_t, 'env_steps': steps_done, 'final': last, 'ckpt': 'ckpt/last.pt'}
