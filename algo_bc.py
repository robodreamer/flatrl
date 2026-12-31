"""ALGORITHM: distillation of the expert into a deployable policy, one file (ported from the internal prototype): BC with DART noise, then DAgger.
Labels always come from the expert on the TRUE state (privileged labelling); the student sees only noisy, delayed, history observations,
so the result is already deployable. Rounds: dart_rounds of expert rollouts with Gaussian noise on the executed action (DART), then
dagger_rounds where each env runs the expert with prob beta (decaying) else the student. Data is aggregated; the actor is refit each round.
The actor has the same layout as algo_ppo's actor, so 'algo_ppo --set algo.init_from=<run>/ckpt/last.pt' fine-tunes it.
Same contract as algo_ppo.py. Checkpoints: ckpt/it_XXXX.pt after every round + ckpt/last.pt. 'env_steps' counts collected samples.
Expectation from the internal prototype: on the smooth LQR expert, BC / DART / DAgger all copy the expert (within ~0.03 success), no robustness gain.
"""
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as Fn


@dataclass
class Cfg:
    dart_rounds: int = 3; dart_noise: float = 0.2; dagger_rounds: int = 6; beta0: float = 0.5; beta_decay: float = 0.5
    collect_steps: int = 125; fit_steps: int = 600; bs: int = 8192; lr: float = 1e-3; max_samples: int = 6_000_000
    hidden: tuple = (256, 128); eval_every: int = 1; budget_s: float = 0.0
    iters: int = 0                                   # unused (kept so --set algo.iters works across algos); rounds = dart + dagger


def mlp(i, o, h):
    L, d = [], i
    for k in h: L += [nn.Linear(d, k), nn.ELU()]; d = k
    return nn.Sequential(*L, nn.Linear(d, o))


def controller(actor):
    @torch.no_grad()
    def ctrl(od, env): return actor(od["obs"]).squeeze(-1)
    return ctrl


def save(path, actor, cfg, env, **meta):
    torch.save({"algo": "bc", "cfg": asdict(cfg), "dims": (env.obs_dim,), "sd": actor.state_dict(), **meta}, path)


def load(path, env, expert, device):
    ck = torch.load(path, map_location=device); cfg = Cfg(**{**ck["cfg"], "hidden": tuple(ck["cfg"]["hidden"])})
    a = mlp(ck["dims"][0], 1, cfg.hidden).to(device); a.load_state_dict(ck["sd"]); return controller(a)


def export_actor(path, device="cpu"):
    ck = torch.load(path, map_location=device); cfg = Cfg(**{**ck["cfg"], "hidden": tuple(ck["cfg"]["hidden"])})
    a = mlp(ck["dims"][0], 1, cfg.hidden); a.load_state_dict(ck["sd"]); return a.eval(), False


@torch.no_grad()
def collect(env, expert, actor, od, steps, beta, noise):
    """Execute expert (prob beta per env, re-drawn at episode end) or student, plus Gaussian noise; label = expert(true state)."""
    O, Y = [], []; use_exp = torch.rand(env.num_envs, device=env.device) < beta
    for _ in range(steps):
        y = expert.act(env.expert_state(measured=False))
        a = expert.act(env.expert_state(measured=True))
        if beta < 1.0: a = torch.where(use_exp, a, actor(od["obs"]).squeeze(-1))
        if noise > 0: a = a + noise * torch.randn_like(a)
        O.append(od["obs"]); Y.append(y)
        od, _, d, _ = env.step(a)
        use_exp = torch.where(d, torch.rand(env.num_envs, device=env.device) < beta, use_exp)
    return od, torch.cat(O), torch.cat(Y)


def train(env, cfg, expert, run, eval_fn):
    dev = env.device; actor = mlp(env.obs_dim, 1, cfg.hidden).to(dev); opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    od = env.reset(); t0 = time.time(); eval_t = 0.0; last = {}; steps_done = 0; O = Y = None; R = cfg.dart_rounds + cfg.dagger_rounds
    for it in range(R):
        dart = it < cfg.dart_rounds; beta = 1.0 if dart else cfg.beta0 * cfg.beta_decay ** (it - cfg.dart_rounds)
        od, o, y = collect(env, expert, actor, od, cfg.collect_steps, beta, cfg.dart_noise if dart else 0.0)
        O = o if O is None else torch.cat([O, o])[-cfg.max_samples:]; Y = y if Y is None else torch.cat([Y, y])[-cfg.max_samples:]
        steps_done += o.shape[0]
        for _ in range(cfg.fit_steps):
            idx = torch.randint(0, O.shape[0], (cfg.bs,), device=dev)
            loss = Fn.mse_loss(actor(O[idx]).squeeze(-1), Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
        train_s = time.time() - t0 - eval_t; out = cfg.budget_s > 0 and train_s > cfg.budget_s
        if it % cfg.eval_every == 0 or it == R - 1 or out:
            te = time.time(); last = eval_fn(controller(actor)); eval_t += time.time() - te
            run.log(it, train_s=round(train_s, 2), env_steps=steps_done, sps=steps_done / max(train_s, 1e-6), loss=loss.item(), beta=beta,
                    phase=0 if dart else 1, dataset=O.shape[0], **last)
            save(run.path("ckpt", f"it_{it:04d}.pt"), actor, cfg, env, it=it, env_steps=steps_done)
        if out: break
    save(run.path("ckpt", "last.pt"), actor, cfg, env, it=it, env_steps=steps_done)
    return {"train_s": time.time() - t0 - eval_t, "env_steps": steps_done, "final": last, "ckpt": "ckpt/last.pt"}
