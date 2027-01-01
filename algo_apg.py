"""ALGORITHM: analytic policy gradient through the differentiable torch env, one file (ported from the internal prototype).
Short horizon, no critic. Termination exact in the forward pass, sigmoid-smoothed in the backward pass (straight-through).
Same contract as algo_ppo.py. Checkpoints: ckpt/it_XXXX.pt at every eval + ckpt/last.pt. Reached 0.90 train-dist success in ~4 s on the toy but had weaker tails (prototype).
"""
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class Cfg:
    iters: int = 300; horizon: int = 48; lr: float = 1e-3; gamma: float = 0.99; max_grad: float = 1.0
    fall_pen: float = 10.0; hidden: tuple = (256, 128); mirror: bool = True
    eval_every: int = 25; budget_s: float = 0.0


def mlp(i, o, h):
    L, d = [], i
    for k in h: L += [nn.Linear(d, k), nn.ELU()]; d = k
    return nn.Sequential(*L, nn.Linear(d, o))


class Actor(nn.Module):
    def __init__(self, od, cfg):
        super().__init__(); self.f = mlp(od, 1, cfg.hidden); self.mirror = cfg.mirror
    def mean(self, o): return torch.tanh(0.5 * (self.f(o) - self.f(-o)) if self.mirror else self.f(o))


def controller(actor):
    @torch.no_grad()
    def ctrl(od, env): return actor.mean(od["obs"]).squeeze(-1)
    return ctrl


def save(path, actor, cfg, env, **meta):
    torch.save({"algo": "apg", "cfg": asdict(cfg), "dims": (env.obs_dim,), "sd": actor.state_dict(), **meta}, path)


def load(path, env, expert, device):
    ck = torch.load(path, map_location=device); cfg = Cfg(**{**ck["cfg"], "hidden": tuple(ck["cfg"]["hidden"])})
    a = Actor(*ck["dims"], cfg).to(device); a.load_state_dict(ck["sd"]); return controller(a)


class _Mean(nn.Module):
    def __init__(self, a): super().__init__(); self.a = a
    def forward(self, o): return self.a.mean(o)


def export_actor(path, device="cpu"):
    ck = torch.load(path, map_location=device); cfg = Cfg(**{**ck["cfg"], "hidden": tuple(ck["cfg"]["hidden"])})
    a = Actor(*ck["dims"], cfg); a.load_state_dict(ck["sd"]); return _Mean(a).eval(), False


def train(env, cfg, expert, run, eval_fn):
    dev, N = env.device, env.num_envs
    actor = Actor(env.obs_dim, cfg).to(dev); opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iters, eta_min=cfg.lr * 0.1)
    env.reset(); t0 = time.time(); eval_t = 0.0; last = {}; steps_done = 0
    for it in range(cfg.iters):
        env.detach(); od = env.obs(); alive = torch.ones(N, device=dev); J = torch.zeros(N, device=dev); terms = {}
        for t in range(cfg.horizon):
            od, r, d, info = env.step(actor.mean(od["obs"]).squeeze(-1), squash=True)
            for k, x in info["terms"].items(): terms[k] = terms.get(k, 0.0) + x.detach().mean() / cfg.horizon
            fs = info["fall"].float() + info["fall_soft"] - info["fall_soft"].detach()
            J = J + cfg.gamma ** t * alive * (info["rew_dense"] - cfg.fall_pen * fs)
            alive = alive * (1 - fs) * (1 - info["timeout"].float())
        loss = -J.mean() / cfg.horizon
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad); opt.step(); sched.step()
        steps_done = (it + 1) * cfg.horizon * N; train_s = time.time() - t0 - eval_t
        out = cfg.budget_s > 0 and train_s > cfg.budget_s
        if it % cfg.eval_every == 0 or it == cfg.iters - 1 or out:
            te = time.time(); last = eval_fn(controller(actor)); eval_t += time.time() - te
            run.log(it, train_s=round(train_s, 2), env_steps=steps_done, sps=steps_done / max(train_s, 1e-6), loss=loss.item(),
                    **{f"train/rew_{k}": v.item() for k, v in terms.items()}, **last)
            save(run.path("ckpt", f"it_{it:04d}.pt"), actor, cfg, env, it=it, env_steps=steps_done)
        if out: break
    save(run.path("ckpt", "last.pt"), actor, cfg, env, it=it, env_steps=steps_done)
    return {"train_s": time.time() - t0 - eval_t, "env_steps": steps_done, "final": last, "ckpt": "ckpt/last.pt"}
