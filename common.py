"""flatrl shared utilities. Budget: <= 250 lines. Nothing task- or algorithm-specific lives here.

Contents: config overrides, Warp mass updates, tail statistics, action logging, and the Run artifact writer (+ optional W&B mirror).
"""
import copy
import dataclasses
import datetime
import json
import math
import os
import subprocess
import time

import torch


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def git_info(root):
    try:
        g = lambda *a: subprocess.check_output(["git", "-C", root, *a], stderr=subprocess.DEVNULL, text=True).strip()
        return {"sha": g("rev-parse", "--short", "HEAD"), "dirty": bool(g("status", "--porcelain"))}
    except Exception:
        return {"sha": None, "dirty": None}


# ---------------------------------------------------------------- config overrides
def _coerce(old, val):
    if not isinstance(val, str):
        return val
    if isinstance(old, bool): return val.lower() in ("1", "true", "yes", "on")
    if isinstance(old, int): return int(float(val))
    if isinstance(old, float): return float(val)
    if isinstance(old, tuple):
        parts = val.split(",")
        if old and all(type(o) is type(old[0]) for o in old):
            return tuple(type(old[0])(float(v)) for v in parts)
        return tuple(type(o)(float(v)) for o, v in zip(old, parts))
    if old is None:
        for f in (int, float):
            try: return f(val)
            except ValueError: pass
    return val


def apply_overrides(cfg, overrides):
    """Return a deep copy of dataclass tree cfg with {'a.b.c': value} applied. Unknown keys raise with the valid names."""
    cfg = copy.deepcopy(cfg)
    for key, val in dict(overrides).items():
        obj, parts = cfg, key.split(".")
        for p in parts[:-1]:
            if not hasattr(obj, p): raise KeyError(f"{key}: no field '{p}'; valid: {[f.name for f in dataclasses.fields(obj)]}")
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]): raise KeyError(f"{key}: no field '{parts[-1]}'; valid: {[f.name for f in dataclasses.fields(obj)]}")
        setattr(obj, parts[-1], _coerce(getattr(obj, parts[-1]), val))
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out.update(flatten(v, f"{prefix}{k}."))
        else: out[f"{prefix}{k}"] = v
    return out


def refresh_subtree_mass(body_mass, body_subtreemass, body_parentid):
    """Refresh batched Warp-backed Torch tensors using the CPU model's body tree."""
    body_subtreemass.copy_(body_mass)
    # MuJoCo orders parents before their children. Body 0 is the world.
    for body in range(len(body_parentid) - 1, 0, -1):
        body_subtreemass[:, body_parentid[body]].add_(body_subtreemass[:, body])


# ---------------------------------------------------------------- tail metrics
def tail(x, mask=None):
    """Distribution summary of a per-episode metric: the headline is p95 / worst, not the mean."""
    x = x.float()
    if mask is not None: x = x[mask]
    if x.numel() == 0: return {"mean": math.nan, "p50": math.nan, "p95": math.nan, "worst": math.nan}
    q = torch.quantile(x, torch.tensor([0.5, 0.95], device=x.device))
    return {"mean": x.mean().item(), "p50": q[0].item(), "p95": q[1].item(), "worst": x.max().item()}


class StageLog:
    """Playbook: log request / clipped / filtered / delivered separately. Accumulates |x| mean, max and saturation per stage (no host syncs until summary)."""
    def __init__(self):
        self.s = {}

    def add(self, name, x, alive, sat=0.999):
        x, m = x.detach().abs(), alive.float()
        d = self.s.setdefault(name, [torch.zeros((), device=x.device) for _ in range(4)])
        d[0] += (x * m).sum(); d[1] = torch.maximum(d[1], (x * m).max()); d[2] += (m * (x >= sat)).sum(); d[3] += m.sum()

    def summary(self):
        return {k: {"mean_abs": (v[0] / v[3].clamp(min=1)).item(), "max_abs": v[1].item(), "sat_frac": (v[2] / v[3].clamp(min=1)).item()} for k, v in self.s.items()}


def wandb_key_from_file():
    kf = os.path.expanduser(os.environ.get("FLATRL_WANDB_KEY_FILE", ""))
    if kf and not os.environ.get("WANDB_API_KEY"):
        with open(kf) as f:
            os.environ["WANDB_API_KEY"] = f.read().strip()


# ---------------------------------------------------------------- run artifacts
class Run:
    """One folder per run: config.json, prediction.md, metrics.jsonl (append), results.json (final), ckpt/, eval/, render/.
    results.json is written at start (status=running) and rewritten at the end, so a crashed run is still readable."""
    def __init__(self, root, name, config, prediction, repo_root):
        self.dir = os.path.join(root, name)
        os.makedirs(os.path.join(self.dir, "ckpt"), exist_ok=True)
        self.t0 = time.time()
        self.res = {"schema": 1, "name": name, "status": "running", "started": now(), "git": git_info(repo_root),
                    "prediction": prediction, "config_path": "config.json"}
        self.res.update({k: config[k] for k in ("task_name", "algo_name", "seed") if k in config})
        self.wb, self.config = None, config
        json.dump(config, open(self.path("config.json"), "w"), indent=1, default=str)
        if prediction: open(self.path("prediction.md"), "w").write(prediction + "\n")
        self.save()

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def log(self, step, **kv):
        row = {"step": step, "t": round(time.time() - self.t0, 2), **kv}
        with open(self.path("metrics.jsonl"), "a") as f: f.write(json.dumps(row, default=float) + "\n")
        if self.wb: self.wb.log({k: v for k, v in row.items() if isinstance(v, (int, float))})
        return row

    def mirror_wandb(self, group=None, job_type=None, project="flatrl"):
        """Mirror to W&B, resuming the stored run ID. Use WANDB_API_KEY, FLATRL_WANDB_KEY_FILE, or W&B login."""
        import wandb
        wandb_key_from_file()
        old = self.res.get("wandb", {})
        self.wb = wandb.init(project=old.get("project", project), id=old.get("id"), resume="allow", name=self.res["name"], group=old.get("group", group),
                             job_type=job_type, config=self.config, notes=self.res.get("prediction") or None, dir=self.dir)
        self.wb.define_metric("env_steps"); self.wb.define_metric("*", step_metric="env_steps")
        self.res["wandb"] = {"project": self.wb.project, "entity": self.wb.entity, "id": self.wb.id, "group": group or old.get("group"), "url": self.wb.url}
        self.save(); return self.wb

    def save(self):
        json.dump(self.res, open(self.path("results.json"), "w"), indent=1, default=float)

    def finish(self, status="ok", **kv):
        self.res.update(kv, status=status, wall_s=round(time.time() - self.t0, 1), finished=now())
        self.save()
        if self.wb: self.wb.summary.update({"status": status, **{k: v for k, v in kv.items() if isinstance(v, (int, float))}}); self.wb.finish(); self.wb = None


def load_run_obj(d):
    """Reopen an existing run folder (for eval/render/export on a finished run)."""
    r = Run.__new__(Run); r.dir, r.t0, r.res, r.wb = d, time.time(), json.load(open(os.path.join(d, "results.json"))), None
    r.config = json.load(open(os.path.join(d, "config.json"))); return r


def load_run(d):
    return {"results": json.load(open(os.path.join(d, "results.json"))), "config": json.load(open(os.path.join(d, "config.json")))}
