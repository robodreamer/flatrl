"""ALGORITHM: PPO, one file. Asymmetric actor-critic (actor sees deployable obs, critic sees privileged obs), GAE, adaptive-KL lr.
Optional: residual-over-expert (action = expert + policy), annealed BC regularizer toward the expert, mirror-tied (odd) actor.
Fine-tune from a distilled actor: init_from=<algo_bc ckpt> loads the actor weights; critic_warmup=K fits the critic with the actor frozen for K iters
(prototype "safeguarded" recipe = init_from + critic_warmup + small init_log_std + bc_coef0 annealed to 0 + capped lr).
Checkpoints: ckpt/it_XXXX.pt at every eval and ckpt/last.pt, plus a retained train-DR best when the guard is enabled.
Contract: Cfg, train(env, cfg, expert, run, eval_fn) -> dict, load(path, env, expert, device) -> ctrl(od, env) -> (N,) request.
Timeouts are treated as terminal (toy: 500-step episodes); revisit before long-horizon tasks.
"""
import copy
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from common import StageLog


@dataclass
class Cfg:
    iters: int = 300; steps: int = 16; epochs: int = 4; minibatches: int = 2
    gamma: float = 0.99; lam: float = 0.95; clip: float = 0.2; vf_coef: float = 1.0; ent_coef: float = 0.0
    lr: float = 1e-3; lr_max: float = 1e-3; kl_target: float = 0.01; max_grad: float = 1.0
    init_log_std: float = -1.0; hidden: tuple = (256, 128)
    residual: bool = False; bc_coef0: float = 0.0; bc_anneal: int = 100; mirror: bool = False
    init_from: str = ""; critic_warmup: int = 0          # init_from: path to an algo_bc checkpoint (actor weights)
    init_nablapo: str = ""                              # copy the actor and keep its observation normalization fixed
    eval_every: int = 25; budget_s: float = 0.0
    trunc_bootstrap: bool = False   # bootstrap V(terminal priv obs) on time-limit truncation
    obs_norm: bool = False          # running mean/std normalization of actor and critic inputs       # budget_s > 0: stop training at this wall-clock (eval excluded)
    ema_decay: float = 0.0          # optional EMA actor for evaluation and checkpointing
    residual_scale: float = 1.0
    residual_bound: float = 0.0     # nonzero: cap each scaled residual in normalized action units
    select_best_train: bool = False
    retention_drop: float = 0.0     # nonzero: rollback after two consecutive drops exceeding this train success margin
    retention_lr_factor: float = 0.5
    bc_floor: float = 0.0
    lr_post_anneal: float = 0.0


def mlp(i, o, h):
    L, d = [], i
    for k in h: L += [nn.Linear(d, k), nn.ELU()]; d = k
    return nn.Sequential(*L, nn.Linear(d, o))


class RMS(nn.Module):
    """Running mean/std (parallel Welford update), saved inside the checkpoint state dict."""
    def __init__(self, d):
        super().__init__(); self.register_buffer("mean", torch.zeros(d)); self.register_buffer("var", torch.ones(d)); self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        x = x.float(); bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean; tot = self.count + bc
        self.mean += delta * bc / tot
        self.var.copy_((self.var * self.count + bv * bc + delta.pow(2) * self.count * bc / tot) / tot); self.count.copy_(tot)

    def forward(self, x): return ((x - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)


class AC(nn.Module):
    def __init__(self, od, pd, cfg, action_dim=1):
        super().__init__()
        self.actor, self.critic = mlp(od, action_dim, cfg.hidden), mlp(pd, 1, (256, 256)); self.mirror = cfg.mirror
        self.log_std = nn.Parameter(torch.full((action_dim,), cfg.init_log_std))
        self.obs_rms = RMS(od) if cfg.obs_norm else None; self.priv_rms = RMS(pd) if cfg.obs_norm else None
        if cfg.init_nablapo and cfg.obs_norm:
            from algo_nablapo import RMS as NablaRMS

            self.obs_rms = NablaRMS(od)
        if cfg.residual: nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)   # starts as exactly the expert

    def nobs(self, o): return self.obs_rms(o) if self.obs_rms is not None else o
    def mean_n(self, o): return 0.5 * (self.actor(o) - self.actor(-o)) if self.mirror else self.actor(o)   # o already normalized
    def mean(self, o): return self.mean_n(self.nobs(o))
    def value_n(self, p): return self.critic(p).squeeze(-1)                                                  # p already normalized
    def value(self, p): return self.value_n(self.priv_rms(p) if self.priv_rms is not None else p)


def gae(rew, val, done, boot, last_v, gamma, lam):
    """GAE. done cuts the trace and the next-value bootstrap; boot adds gamma*V(terminal obs) on time-limit truncations."""
    T, N = rew.shape; adv = torch.zeros(T, N, device=rew.device); g = 0
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else val[t + 1]; nd = 1 - done[t]
        g = rew[t] + boot[t] + gamma * nv * nd - val[t] + gamma * lam * nd * g; adv[t] = g
    return adv


def controller(ac, expert, residual, residual_scale=1.0, residual_bound=0.0):
    @torch.no_grad()
    def residual_action(od):
        return residual_scale * ac.mean(od["obs"]).squeeze(-1)

    @torch.no_grad()
    def ctrl(od, env):
        if not residual:
            return ac.mean(od["obs"]).squeeze(-1)
        request = residual_action(od)
        applied = request.clamp(-residual_bound, residual_bound) if residual_bound else request
        if residual_bound:
            ctrl.residual_stages = {"residual_request": request, "residual_applied": applied}
        return applied + expert.act(env.expert_state(measured=True))
    ctrl.ac, ctrl.expert = ac, expert
    ctrl.residual, ctrl.residual_bound, ctrl.residual_scale = residual, residual_bound, residual_scale
    ctrl.residual_action = residual_action
    return ctrl


def save(path, ac, cfg, env, **meta):
    torch.save({"algo": "ppo", "cfg": asdict(cfg), "dims": (env.obs_dim, env.priv_dim), "action_dim": ac.log_std.numel(), "sd": ac.state_dict(), **meta}, path)


def load(path, env, expert, device):
    ck = torch.load(path, map_location=device); cfg = Cfg(**{**ck["cfg"], "hidden": tuple(ck["cfg"]["hidden"])})
    ac = AC(*ck["dims"], cfg, ck.get("action_dim", 1)).to(device); ac.load_state_dict(ck["sd"], strict=not cfg.obs_norm)
    if "ema_actor" in ck: ac.actor.load_state_dict(ck["ema_actor"])
    return controller(ac, expert, cfg.residual, cfg.residual_scale, cfg.residual_bound)


class _Mean(nn.Module):
    def __init__(self, ac, scale, bound):
        super().__init__()
        self.ac, self.scale, self.bound = ac, scale, bound

    def forward(self, o):
        request = self.scale * self.ac.mean(o)
        return request.clamp(-self.bound, self.bound) if self.bound else request


def export_actor(path, device="cpu"):
    """(module obs -> request, residual flag) for ONNX export; residual policies add the expert's action outside the graph."""
    ck = torch.load(path, map_location=device); cfg = Cfg(**{**ck["cfg"], "hidden": tuple(ck["cfg"]["hidden"])})
    ac = AC(*ck["dims"], cfg, ck.get("action_dim", 1)); ac.load_state_dict(ck["sd"], strict=not cfg.obs_norm)
    if "ema_actor" in ck: ac.actor.load_state_dict(ck["ema_actor"])
    return _Mean(ac, cfg.residual_scale if cfg.residual else 1., cfg.residual_bound).eval(), cfg.residual


def train(env, cfg, expert, run, eval_fn):
    dev, N, T = env.device, env.num_envs, cfg.steps
    action_dim = getattr(env, "action_dim", 1)
    if not 0 <= cfg.ema_decay < 1 or cfg.residual_scale <= 0:
        raise ValueError("ema_decay must be in [0, 1) and residual_scale must be positive")
    if not 0 <= cfg.residual_bound <= 1 or (cfg.residual_bound and not cfg.residual):
        raise ValueError("residual_bound must be in [0, 1] and requires residual=true when enabled")
    if not 0 <= cfg.retention_drop < 1 or not 0 < cfg.retention_lr_factor < 1:
        raise ValueError("retention_drop must be in [0, 1) and retention_lr_factor must be in (0, 1)")
    ac = AC(env.obs_dim, env.priv_dim, cfg, action_dim).to(dev)
    if cfg.init_from: ac.actor.load_state_dict(torch.load(cfg.init_from, map_location=dev)["sd"])
    if cfg.init_nablapo:
        ck = torch.load(cfg.init_nablapo, map_location=dev)
        if ck["algo"] != "nablapo" or cfg.init_from or cfg.mirror or cfg.residual:
            raise ValueError("init_nablapo requires an unmodified NablaPO actor")
        if cfg.obs_norm != ck["cfg"]["obs_norm"]:
            raise ValueError("obs_norm must match the init_nablapo checkpoint")
        ac.actor.load_state_dict({k[2:]: v for k, v in ck["sd"].items() if k.startswith("f.")})
        if ac.obs_rms is not None:
            ac.obs_rms.load_state_dict({k[4:]: v for k, v in ck["sd"].items() if k.startswith("rms.")})
    eval_ac = copy.deepcopy(ac) if cfg.ema_decay else ac
    scale = cfg.residual_scale if cfg.residual else 1.
    opt = torch.optim.Adam(ac.parameters(), lr=cfg.lr); lr = cfg.lr
    lr_max = cfg.lr_max
    use_bc = cfg.bc_coef0 > 0 or cfg.bc_floor > 0
    eval_ctrl = controller(eval_ac, expert, cfg.residual, scale, cfg.residual_bound)
    step_env = getattr(env, "step_residual", env.step) if cfg.residual else env.step
    best, streak, rollback_count = None, 0, 0
    od = env.reset(); t0 = time.time(); eval_t = 0.0; steps_done = 0; last = {}; n_boot = 0
    if cfg.select_best_train or cfg.retention_drop:
        te = time.time()
        initial = eval_fn(eval_ctrl)
        if "succ_train_dist" not in initial:
            raise ValueError("select_best_train and retention_drop require periodic train_dist evaluation")
        best = {"step": -1, "score": initial["succ_train_dist"]}
        save(run.path("ckpt", "best.pt"), ac, cfg, env, it=-1, env_steps=0, optimizer=opt.state_dict(),
             **({"ema_actor": eval_ac.actor.state_dict()} if cfg.ema_decay else {}))
        run.log(-1, train_s=0., env_steps=0, retention_best=best["score"], retention_rollback=0, **initial)
        eval_t += time.time() - te
    for it in range(cfg.iters):
        if cfg.lr_post_anneal > 0 and it >= cfg.critic_warmup + cfg.bc_anneal:
            lr_max = min(lr_max, cfg.lr_post_anneal)
            lr = min(lr, lr_max)
            for group in opt.param_groups:
                group["lr"] = lr
        buf = {k: [] for k in ("obs", "priv", "act", "logp", "val", "rew", "done", "y", "nobs", "npriv", "boot")}; terms = {}; kl0 = None
        residual_log = StageLog() if cfg.residual_bound else None
        action_metrics = {}
        with torch.no_grad():
            for _ in range(T):
                if cfg.obs_norm:
                    if not cfg.init_nablapo: ac.obs_rms.update(od["obs"])
                    ac.priv_rms.update(od["priv"])
                mu = ac.mean(od["obs"]); std = ac.log_std.exp(); a = mu + std * torch.randn_like(mu)
                base = expert.act(env.expert_state(True)) if cfg.residual else torch.zeros((N,) if action_dim == 1 else (N, action_dim), device=dev)
                y = (expert.act(env.expert_state(False)) - base) / scale if use_bc else base
                nobs, npriv = ac.nobs(od["obs"]), (ac.priv_rms(od["priv"]) if cfg.obs_norm else od["priv"])
                v = ac.value(od["priv"]); logp = (-0.5 * ((a - mu) / std) ** 2 - torch.log(std) - 0.9189385332046727).sum(-1)
                request = scale * a.squeeze(-1)
                applied = request
                if residual_log is not None:
                    applied = request.clamp(-cfg.residual_bound, cfg.residual_bound)
                    valid = torch.isfinite(request)
                    residual_log.add("residual_request", torch.where(valid, request, 0.), valid, cfg.residual_bound)
                    residual_log.add("residual_applied", torch.where(valid, applied, 0.), valid, cfg.residual_bound)
                od2, r, d, inf = step_env(applied + base)
                for k, x in inf["terms"].items(): terms[k] = terms.get(k, 0.0) + x.mean() / T
                for k, x in inf.get("action_metrics", {}).items():
                    action_metrics[k] = action_metrics.get(k, 0.0) + x.float().mean() / T
                boot = torch.zeros_like(r)
                if cfg.trunc_bootstrap and inf.get("terminal_priv") is not None:
                    to = inf["timeout"] & ~inf["fall"]
                    boot = torch.where(to, cfg.gamma * ac.value(inf["terminal_priv"]), torch.zeros_like(r)); n_boot += int(to.sum())
                for k, x in zip(buf, (od["obs"], od["priv"], a, logp, v, r, d.float(), y, nobs, npriv, boot)): buf[k].append(x)
                od = od2
            last_v = ac.value(od["priv"])
        B = {k: torch.stack(v) for k, v in buf.items()}; adv = gae(B["rew"], B["val"], B["done"], B["boot"], last_v, cfg.gamma, cfg.lam)
        ret = adv + B["val"]; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        F = lambda x: x.reshape(T * N, *x.shape[2:])
        obs, priv, act, logp0, advf, retf, yf = F(B["nobs"]), F(B["npriv"]), F(B["act"]), F(B["logp"]), F(adv), F(ret), F(B["y"])
        warm = it < cfg.critic_warmup
        bc = 0.0
        if not warm and use_bc:
            anneal = max(0.0, 1 - max(0, it - cfg.critic_warmup) / max(cfg.bc_anneal, 1))
            bc = max(cfg.bc_floor, cfg.bc_coef0 * anneal)
        kl = 0.0
        for _ in range(cfg.epochs):
            perm = torch.randperm(T * N, device=dev)
            for idx in perm.chunk(cfg.minibatches):
                mu = ac.mean_n(obs[idx]); std = ac.log_std.exp()
                lp = (-0.5 * ((act[idx] - mu) / std) ** 2 - torch.log(std) - 0.9189385332046727).sum(-1)
                if kl0 is None: kl0 = (logp0[idx] - lp).abs().mean().item()   # before any update this iteration: must be ~0 (same policy, same inputs)
                ratio = (lp - logp0[idx]).exp(); A = advf[idx]
                pl = -torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A).mean()
                vl = 0.5 * (ac.value_n(priv[idx]) - retf[idx]).pow(2).mean()
                loss = cfg.vf_coef * vl
                if not warm:
                    loss = loss + pl - cfg.ent_coef * (ac.log_std + 1.4189385).sum() + bc * (mu.squeeze(-1) - yf[idx]).pow(2).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad); opt.step()
                kl = (logp0[idx] - lp).mean().abs().item()
            lr = min(lr_max, lr * 1.5) if kl < cfg.kl_target / 2 else (lr / 1.5 if kl > cfg.kl_target * 2 else lr)
            for gp in opt.param_groups: gp["lr"] = lr
        if cfg.ema_decay:
            with torch.no_grad():
                for target, source in zip(eval_ac.actor.parameters(), ac.actor.parameters()):
                    target.lerp_(source, 1. - cfg.ema_decay)
                if ac.obs_rms is not None:
                    eval_ac.obs_rms.load_state_dict(ac.obs_rms.state_dict())
        steps_done = (it + 1) * T * N; train_s = time.time() - t0 - eval_t
        out = cfg.budget_s > 0 and train_s > cfg.budget_s
        if it % cfg.eval_every == 0 or it == cfg.iters - 1 or out:
            te = time.time()
            last = eval_fn(eval_ctrl)
            applied_stats = {f"train/{stage}/{key}": value for stage, stats in residual_log.summary().items()
                             for key, value in stats.items()} if residual_log is not None else {}
            guard = {}
            if best is not None:
                score = last["succ_train_dist"]
                if score >= best["score"]:
                    best = {"step": it, "score": score}
                    save(run.path("ckpt", "best.pt"), ac, cfg, env, it=it, env_steps=steps_done, optimizer=opt.state_dict(),
                         **({"ema_actor": eval_ac.actor.state_dict()} if cfg.ema_decay else {}))
                streak = streak + 1 if cfg.retention_drop and score < best["score"] - cfg.retention_drop else 0
                guard = {"retention_best": best["score"], "retention_best_step": best["step"],
                         "retention_streak": streak, "retention_rollback": int(streak == 2)}
            eval_lr, eval_std = lr, ac.log_std.exp().mean().item()
            save(run.path("ckpt", f"it_{it:04d}.pt"), ac, cfg, env, it=it, env_steps=steps_done,
                 **({"ema_actor": eval_ac.actor.state_dict()} if cfg.ema_decay else {}))
            if streak == 2:
                saved = torch.load(run.path("ckpt", "best.pt"), map_location=dev)
                ac.load_state_dict(saved["sd"])
                if cfg.ema_decay:
                    eval_ac.load_state_dict(saved["sd"])
                    eval_ac.actor.load_state_dict(saved["ema_actor"])
                opt.load_state_dict(saved["optimizer"])
                lr_max *= cfg.retention_lr_factor
                lr = min(lr_max, min(lr, opt.param_groups[0]["lr"]) * cfg.retention_lr_factor)
                for gp in opt.param_groups:
                    gp["lr"] = lr
                rollback_count += 1
                guard["retention_lr_after_rollback"] = lr
                print(f"retention rollback {rollback_count} at {it}: success {score:.3f}, restored {best['step']} ({best['score']:.3f}), lr={lr:.3g}", flush=True)
                od = env.reset()
                streak = 0
            run.log(it, train_s=round(train_s, 2), env_steps=steps_done, sps=steps_done / max(train_s, 1e-6), rew=B["rew"].mean().item(),
                    kl=kl, kl0=kl0, trunc_boot_total=n_boot, lr=eval_lr, bc=bc, std=eval_std,
                    **{f"train/rew_{k}": v.item() for k, v in terms.items()},
                    **{f"train/{k}": v.item() for k, v in action_metrics.items()}, **applied_stats, **last, **guard)
            eval_t += time.time() - te
        if out: break
    save(run.path("ckpt", "last.pt"), ac, cfg, env, it=it, env_steps=steps_done,
         **({"ema_actor": eval_ac.actor.state_dict()} if cfg.ema_decay else {}))
    result = {"train_s": time.time() - t0 - eval_t, "env_steps": steps_done, "final": last, "ckpt": "ckpt/last.pt"}
    if best is not None:
        result["retention_rollbacks"] = rollback_count
        result["selection"] = {"rule": "best train_dist success (ties: latest)", "chosen": "ckpt/best.pt",
                               "score": best["score"], "step": best["step"], "last": f"it_{it:04d}"}
    return result
