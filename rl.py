#!/usr/bin/env python
"""flatrl CLI: the single entry point for humans and agents.

  python rl.py smoke                                              # ~13-15 s CPU end-to-end check; run after every edit
  python rl.py train --task wheeled_pendulum --algo ppo --tag try1 --predict "what I expect and why" [--set task.rew.vel=2 --set algo.lr=3e-4]
  python rl.py eval  --run RUN | --expert                         # tail ledger over all conditions, same seeds for everyone
  python rl.py diff  RUN_A RUN_B [--json]                         # config diff + metrics on shared axes
  python rl.py ls    [--root DIR] [--json] [--group] [--match S]  # table of runs; --group: mean+-std / min over seeds (names ending -s<seed>)
  python rl.py train ... --seeds 0,1,2,3,4                         # one run per seed, tag suffixed -s<seed>
  python rl.py render --run RUN [--cond nominal]                  # rollout trace PNG (+ trace.json)
  python rl.py render --run RUN --video [--scenario push_latency] [--ckpt last|all|it_0100] [--with RUN2] [--wandb]   # MuJoCo EGL mp4(s)
  python rl.py plot RUN [RUN...] --out curves.png [--x train_s]  # learning curves from metrics.jsonl (expert runs = dashed baselines)
  python rl.py export --web DIR --runs label=RUN[,label=RUN...]   # ONNX policies + MJCF + static browser viewer (export_web/)
  add --wandb to train/eval/render to mirror metrics, ledger and videos to W&B (project flatrl; local files stay canonical)
Every verb prints a short human summary; --json (where offered) prints machine-readable output. Exit code != 0 on failure.
"""
import argparse
import dataclasses
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import torch

import algo_apg
import algo_bc
import algo_nablapo
import algo_ppo
import common
import task_franka_bottle
import task_franka_cable_insertion
import task_franka_cable_insertion_v2
import task_franka_cup_pyramid
import task_franka_lift
import task_franka_reach
import task_g1_velocity
import task_g1_velocity_nabla
import task_swingup
import task_wheeled_pendulum
from common import Run, apply_overrides, flatten, load_run, load_run_obj
from supervisor import supervise_residual
from tools.render_progress import log_media

REPO = os.path.dirname(os.path.abspath(__file__))
TASKS = {"wheeled_pendulum": task_wheeled_pendulum, "swingup": task_swingup, "g1_velocity": task_g1_velocity,
         "g1_velocity_nabla": task_g1_velocity_nabla, "franka_reach": task_franka_reach, "franka_lift": task_franka_lift,
         "franka_bottle": task_franka_bottle, "franka_cup_pyramid": task_franka_cup_pyramid,
         "franka_cable_insertion": task_franka_cable_insertion, "franka_cable_insertion_v2": task_franka_cable_insertion_v2}
TASK_ALIASES = {"wip": "wheeled_pendulum"}                   # task renamed in v0.1.1: runs and configs saved with task_name "wip" still load
ALGOS = {"ppo": algo_ppo, "apg": algo_apg, "bc": algo_bc, "nablapo": algo_nablapo}
DEFAULT_ROOT = os.environ.get("FLATRL_RUNS", os.path.join(os.getcwd(), "runs"))
HEADLINE = ("train_dist", "holdout_dr")


def task_name(name):
    return TASK_ALIASES.get(name, name)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def split_overrides(items):
    out = {"task": {}, "algo": {}}
    for s in items or []:
        k, v = s.split("=", 1); scope, key = k.split(".", 1)
        if scope not in out: sys.exit(f"--set must start with task. or algo. (got {k})")
        out[scope][key] = v
    return out


def summarize(ledger, err="v_rmse"):
    """Per-condition tail summary (results.json / W&B). err = the task's ERR_KEY (v_rmse for balance, t_up for swing-up)."""
    out = {}
    for c, l in ledger.items():
        s = {"success": l["success"], "violation_rate": l["violation_rate"], "err_p50": l[err]["p50"], "err_p95": l[err]["p95"], "err_worst": l[err]["worst"],
             "peak_tau_p95": l["peak_tau"]["p95"], "peak_tau_worst": l["peak_tau"]["worst"], "sat_frac_p95": l["sat_frac"]["p95"], "sat_frac_worst": l["sat_frac"]["worst"],
             "act_step_max_p95": l["act_step_max"]["p95"], "worst_params": l["worst_episode"]["params"]}
        if err == "v_rmse": s["v_rmse_p95"] = s["err_p95"]
        for k in ("tilt_violation_rate", "joint_limit_violation_rate", "torque_saturation_p95", "action_rate_p95"):
            if k in l: s[k] = l[k]
        if "angle_error" in l or "lift_height" in l:
            s.update(l["extra"])
            s["joint_limit_step_rate"] = l["joint_limit_step_rate"]
            s["torque_saturation_rate"] = l["torque_saturation_rate"]
            if l["time_to_success"] is not None:
                s["time_to_success_p50"] = l["time_to_success"]["p50"]
        out[c] = s
    return out


def err_key(task):
    return getattr(task, "ERR_KEY", "v_rmse")


def make_eval_fn(task, base, dev, n=512):
    """In-training eval on the headline conditions: success plus tails (W&B / metrics.jsonl keys eval/<cond>/<metric>)."""
    def fn(ctrl):
        out = {}
        count = getattr(base, "eval_train_n", n)
        if count == 0: return out  # permit a short integration run with only the final evaluation
        conditions = ("train_dist",) if getattr(task, "TRAIN_EVAL_ONLY", False) else HEADLINE
        for c in conditions + tuple(getattr(task, "EVAL_EXTRA", ())):
            actual = getattr(task, "TRAIN_CONDITION", c) if c == "train_dist" else c
            l = task.evaluate(ctrl, base, task.CONDITIONS[actual], count, 123, dev, stages=False); out[f"succ_{c}"] = l["success"]
            out.update({f"eval/{c}/success": l["success"], f"eval/{c}/violation_rate": l["violation_rate"], f"eval/{c}/err_p95": l[err_key(task)]["p95"],
                        f"eval/{c}/err_worst": l[err_key(task)]["worst"], f"eval/{c}/sat_frac_p95": l["sat_frac"]["p95"], f"eval/{c}/peak_tau_p95": l["peak_tau"]["p95"]})
            if c == "train_dist": out.update({f"eval/{c}/rew_{k}": v for k, v in l["reward_terms"].items()})
            out.update({f"eval/{c}/{k}": v for k, v in l.get("extra", {}).items()})   # task-specific scalars (e.g. falls, median error)
        return out
    return fn


def do_eval(run, task, ctrl, base, dev, n, conds=None, tag=""):
    """Full tail ledger on every condition -> eval/ledger{tag}.json, results.json 'eval{tag}', W&B table + summary (tag '' = the selected checkpoint)."""
    led = task.eval_suite(ctrl, base, conds, n=n, device=dev)
    os.makedirs(run.path("eval"), exist_ok=True); json.dump(led, open(run.path("eval", f"ledger{tag}.json"), "w"), indent=1)
    run.res["eval" + tag] = summarize(led, err_key(task)); run.res["eval_n"] = n; run.res["err_key"] = err_key(task); run.save()
    if run.wb:
        import wandb
        cols = ["condition", "success", "violation_rate", "err_p50", "err_p95", "err_worst", "peak_tau_p95", "peak_tau_worst", "sat_frac_p95", "sat_frac_worst", "act_step_max_p95"]
        S = run.res["eval" + tag]
        run.wb.log({f"ledger{tag}": wandb.Table(columns=cols + ["worst_params"], data=[[c] + [s[k] for k in cols[1:]] + [json.dumps(s["worst_params"])] for c, s in S.items()])})
        run.wb.summary.update({f"ledger{tag}/{c}/{k}": v for c, s in S.items() for k, v in s.items() if k != "worst_params"})
        run.wb.summary.update({f"ledger{tag}/{c}/worst_{k}": v for c, s in S.items() for k, v in s["worst_params"].items()})
    return led


def select_ckpt(run, K=5, W=3):
    """Checkpoint selection by late-window minimum: among the last K in-training evals, pick the checkpoint whose train_dist success,
    minimized over itself and the W-1 evals before it, is highest (ties -> later). Uses train_dist only, so holdout_dr stays an untouched test set."""
    rows = [json.loads(x) for x in open(run.path("metrics.jsonl"))]; rows = [r for r in rows if "succ_train_dist" in r and os.path.exists(run.path("ckpt", f"it_{r['step']:04d}.pt"))]
    if not rows: return None
    s = [r["succ_train_dist"] for r in rows]; cand = list(range(max(0, len(rows) - K), len(rows)))
    score = {i: min(s[max(0, i - W + 1):i + 1]) for i in cand}; best = max(cand, key=lambda i: (score[i], i))
    return {"rule": f"late-window minimum (K={K}, W={W}, train_dist)", "chosen": f"ckpt/it_{rows[best]['step']:04d}.pt", "score": score[best],
            "last": f"it_{rows[-1]['step']:04d}", "candidates": {f"it_{rows[i]['step']:04d}": [s[i], score[i]] for i in cand}}


def print_eval(res):
    print(f"{'condition':<16}{'success':>9}{'viol':>8}{'err p95':>10}{'err worst':>10}{'peak_tau p95':>14}{'sat p95':>9}")
    for c, s in res.items():
        e95, ew = s.get("err_p95", s.get("v_rmse_p95")), s.get("err_worst", float("nan"))
        print(f"{c:<16}{s['success']:>9.3f}{s['violation_rate']:>8.3f}{e95:>10.3f}{ew:>10.3f}{s['peak_tau_p95']:>14.2f}{s['sat_frac_p95']:>9.3f}")


def run_name(a, algo):
    return f"{datetime.date.today().isoformat()}_flatrl_{a.task}-{algo}-{a.tag}"


def render_progress(run, disabled):
    if disabled or not run.config.get("render_progress", True):
        return
    algo = run.config.get("algo_name")
    task = TASKS[task_name(run.config.get("task_name", "wheeled_pendulum"))]
    if hasattr(task, "PROGRESS_SCENARIO"):
        try:
            render_task_progress(run, task)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            print(f"WARNING: checkpoint progress media failed ({exc})", file=sys.stderr)
            run.res["progress_error"] = str(exc)
        return
    if run.config.get("task_name") != "g1_velocity_nabla":
        return
    if algo != "nablapo" and not (algo == "ppo" and run.config.get("render_progress")):
        return
    out = run.path("render", "progress")
    try:
        subprocess.run([sys.executable, os.path.join(REPO, "tools", "render_progress.py"), run.dir], check=True)
        if run.wb:
            with open(os.path.join(out, "iterations.json")) as f:
                log_media(run.wb, out, json.load(f))
    except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError) as exc:
        print(f"WARNING: checkpoint progress media failed ({exc})", file=sys.stderr)


def render_task_progress(run, task):
    checkpoints = sorted(os.path.splitext(name)[0] for name in os.listdir(run.path("ckpt")) if name.startswith("it_"))
    if checkpoints:
        selected = os.path.splitext(os.path.basename(run.res["ckpt"]))[0]
        checkpoints = list(dict.fromkeys([checkpoints[0], checkpoints[len(checkpoints) // 2], selected, checkpoints[-1]]))
    else:
        checkpoints = ["expert"]
    out = run.path("render", "progress")
    os.makedirs(out, exist_ok=True)
    videos = {}
    for ckpt in checkpoints:
        ctrl, cfg, meta = controller_for(run.dir, ckpt, device())
        frames, _ = scenario_frames(task, ctrl, cfg, task.PROGRESS_SCENARIO, device(), meta["label"])
        path = os.path.join(out, ckpt + ".mp4")
        write_mp4(path, frames, round(1 / (cfg.sim.dt * cfg.sim.decimation)))
        videos[ckpt] = os.path.relpath(path, run.dir)
    run.res["progress_videos"] = videos
    if run.wb:
        import wandb
        run.wb.log({f"progress/{ckpt}": wandb.Video(run.path(path), format="mp4") for ckpt, path in videos.items()})


def cmd_train(a):
    task, algo, dev = TASKS[a.task], ALGOS[a.algo], device()
    eval_n = a.eval_n if a.eval_n is not None else getattr(task, "DEFAULT_EVAL_N", 2048)
    ov = split_overrides(a.set)
    tcfg = apply_overrides(task.train_cfg(), ov["task"]); tcfg.seed = a.seed; acfg = apply_overrides(algo.Cfg(), ov["algo"])
    if hasattr(task, "prepare_cfg"): tcfg = task.prepare_cfg(tcfg, ov["task"])
    quiet = getattr(a, "quiet", False)
    if not a.predict: print("WARNING: no --predict. Write the expected outcome before the run (playbook rule).", file=sys.stderr)
    config = {"task_name": a.task, "algo_name": a.algo, "seed": a.seed, "device": dev, "task": dataclasses.asdict(tcfg), "algo": dataclasses.asdict(acfg)}
    if task is task_g1_velocity_nabla and (algo is algo_nablapo or (algo is algo_ppo and acfg.init_nablapo)):
        config["render_progress"] = not getattr(a, "no_progress", False)
    run = Run(a.root, a.name or run_name(a, a.algo), config, a.predict, REPO)
    if getattr(a, "wandb", False): run.mirror_wandb(group=a.group, job_type=a.algo)
    if not quiet: print(f"run: {run.dir}")
    try:
        if getattr(tcfg, "preflight", False):
            run.res["preflight"] = task.preflight(tcfg, dev)
            run.save()
            if not quiet: print(f"manipulation preflight PASS: {run.res['preflight']}")
        if (getattr(acfg, "select_best_train", False) or getattr(acfg, "retention_drop", 0.)) and not getattr(task, "TRAIN_EVAL_ONLY", False):
            raise ValueError("select_best_train and retention_drop require a train-only periodic evaluator")
        torch.manual_seed(a.seed); env = task.make_env(tcfg, dev); expert = task.make_expert(tcfg, dev)
        out = algo.train(env, acfg, expert, run, make_eval_fn(task, tcfg, dev))
        sel = out.get("selection") or select_ckpt(run); ck = sel["chosen"] if sel else out["ckpt"]; conds = a.eval_conds.split(",") if a.eval_conds else None
        run.res["select"] = sel; run.res["ckpt"] = ck
        do_eval(run, task, algo.load(run.path(ck), env, expert, dev), tcfg, dev, eval_n, conds)
        last_eval_ck = f"ckpt/{sel['last']}.pt" if sel else None
        if sel and ck != last_eval_ck and sel.get("step") != int(sel["last"].split("_")[-1]):
            last_conds = conds
            if getattr(a, "holdout_selected_only", False) or getattr(task, "TRAIN_EVAL_ONLY", False):
                last_conds = [c for c in (conds or task.CONDITIONS) if c != "holdout_dr"]
            if last_conds != []:
                do_eval(run, task, algo.load(run.path(last_eval_ck), env, expert, dev), tcfg, dev, eval_n, last_conds, tag="_last")
        if run.wb and sel: run.wb.summary.update({"select/chosen": ck, "select/score": sel["score"]})
        render_progress(run, getattr(a, "no_progress", False))
        run.finish("ok", train_s=round(out["train_s"], 2), env_steps=out["env_steps"], final=out["final"], ckpt=ck, ckpt_last=out["ckpt"],
                   **({"retention_rollbacks": out["retention_rollbacks"]} if "retention_rollbacks" in out else {}))
        if not quiet:
            if sel: print(f"selected {ck} ({sel['rule']}: {sel['score']:.3f}; last = {sel['last']})")
            print_eval(run.res["eval"]); print(f"train_s={out['train_s']:.1f}  env_steps={out['env_steps']}  -> {run.path('results.json')}")
    except Exception:
        tb = traceback.format_exc(); run.finish("failed", error=tb.strip().splitlines()[-1], traceback=tb); print(tb, file=sys.stderr); sys.exit(1)


def cmd_eval(a):
    dev = device()
    if a.expert:
        task = TASKS[a.task]
        if task is task_g1_velocity: sys.exit("No fixed expert is available for g1_velocity")
        tcfg = task.train_cfg(); name = a.name or f"{datetime.date.today().isoformat()}_flatrl_{a.task}-expert-baseline"
        run = Run(a.root, name, {"task_name": a.task, "algo_name": "expert", "seed": 0, "task": dataclasses.asdict(tcfg)}, a.predict, REPO)
        if a.wandb: run.mirror_wandb(group=a.group, job_type="expert")
        expert = task.make_expert(tcfg, dev); ctrl = lambda od, env: expert.act(env.expert_state(measured=True))
    else:
        d = a.run; info = load_run(d); cfg = info["config"]; algo = ALGOS[cfg["algo_name"]]; task = TASKS[task_name(cfg.get("task_name", a.task))]
        tcfg = apply_overrides(task.Cfg(), flatten(cfg["task"])); expert = task.make_expert(tcfg, dev)
        run = load_run_obj(d)
        if a.wandb: run.mirror_wandb()
        env = task.make_env(dataclasses.replace(tcfg, num_envs=8), dev); ctrl = algo.load(os.path.join(d, info["results"]["ckpt"]), env, expert, dev)
    n = a.n if a.n is not None else getattr(task, "DEFAULT_EVAL_N", 2048)
    do_eval(run, task, ctrl, tcfg, dev, n, a.conds.split(",") if a.conds else None)
    render_progress(run, getattr(a, "no_progress", False))
    if a.expert: run.finish("ok")
    elif run.wb: run.wb.finish()
    print_eval(run.res["eval"]); print(f"ledger: {run.path('eval', 'ledger.json')}")


def cmd_diff(a):
    A, B = load_run(a.a), load_run(a.b)
    fa, fb = flatten(A["config"]), flatten(B["config"])
    cfg = {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k) and k != "device"}
    ea, eb = A["results"].get("eval", {}), B["results"].get("eval", {})
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    met = {c: {m: [ea[c][m], eb[c][m], eb[c][m] - ea[c][m]] for m in ea[c] if m in eb[c] and num(ea[c][m]) and num(eb[c][m])} for c in ea if c in eb}
    out = {"a": os.path.basename(a.a.rstrip("/")), "b": os.path.basename(a.b.rstrip("/")), "config_diff": cfg, "metrics": met,
           "train_s": [A["results"].get("train_s"), B["results"].get("train_s")], "prediction": [A["results"].get("prediction"), B["results"].get("prediction")]}
    if a.json: print(json.dumps(out, indent=1)); return
    if getattr(a, "quiet", False): return
    print(f"A={out['a']}\nB={out['b']}\nconfig differences ({len(cfg)}):"); [print(f"  {k}: {v[0]} -> {v[1]}") for k, v in cfg.items()]
    print(f"{'condition':<16}{'metric':<14}{'A':>9}{'B':>9}{'B-A':>9}")
    for c, ms in met.items():
        for m, (x, y, d) in ms.items():
            if m in ("success", "violation_rate", "err_p95", "v_rmse_p95"): print(f"{c:<16}{m:<14}{x:>9.3f}{y:>9.3f}{d:>+9.3f}")


def cmd_ls(a):
    rows = []
    for n in sorted(os.listdir(a.root)) if os.path.isdir(a.root) else []:
        p = os.path.join(a.root, n, "results.json")
        if not os.path.exists(p) or "flatrl" not in n: continue
        r = json.load(open(p)); e = r.get("eval", {})
        rows.append({"run": n, "status": r.get("status"), "algo": r.get("algo_name"), "seed": r.get("seed"), "train_s": r.get("train_s"),
                     **{f"succ_{c}": e.get(c, e.get("train_dr", {}) if c == "train_dist" else {}).get("success") for c in HEADLINE}, "prediction": (r.get("prediction") or "")[:60]})
    if a.match: rows = [r for r in rows if all(m in r["run"] for m in a.match.split(","))]
    if a.group: return ls_group(a, rows)
    if a.json: print(json.dumps(rows, indent=1)); return
    for r in rows: print(f"{r['run']:<52}{str(r['status']):<8}{str(r['algo']):<7} succ train/holdout {r['succ_train_dist']} / {r['succ_holdout_dr']}  train_s={r['train_s']}")


def ls_group(a, rows):
    """Seed groups: runs whose names differ only in a trailing -s<seed>. Per condition: mean +- std, min over seeds, mean violation rate and err p95."""
    import re
    import statistics as st
    groups = {}
    for r in rows:
        if r["status"] == "ok": groups.setdefault(re.sub(r"-s\d+$", "", r["run"]), []).append(r["run"])
    out = {}
    for g, names in groups.items():
        ev = [json.load(open(os.path.join(a.root, n, "results.json")))["eval"] for n in names]; conds = list(ev[0])
        f = lambda c, k: [e[c][k] for e in ev if c in e and k in e[c]]
        out[g] = {"n": len(names), "runs": names, **{c: {"success_mean": st.mean(f(c, "success")), "success_std": st.pstdev(f(c, "success")), "success_min": min(f(c, "success")),
                  "viol_mean": st.mean(f(c, "violation_rate")), "err_p95_mean": st.mean(f(c, "err_p95") or f(c, "v_rmse_p95")),
                  "err_worst_max": max(f(c, "err_worst") or [float("nan")]), "sat_p95_mean": st.mean(f(c, "sat_frac_p95"))} for c in conds}}
    if a.json: print(json.dumps(out, indent=1)); return
    for g, d in out.items():
        print(f"{g}  (n={d['n']})")
        for c, s in d.items():
            if isinstance(s, dict): print(f"   {c:<15} succ {s['success_mean']:.3f}+-{s['success_std']:.3f} (min {s['success_min']:.3f})  viol {s['viol_mean']:.3f}  err p95 {s['err_p95_mean']:.3f}  sat p95 {s['sat_p95_mean']:.3f}")


def controller_for(run_dir, ckpt, dev):
    """(ctrl, tcfg, meta) for a run folder: the expert for expert-baseline runs, else the algo's checkpoint."""
    info = load_run(run_dir); cfg = info["config"]; task = TASKS[task_name(cfg.get("task_name", "wheeled_pendulum"))]
    tcfg = apply_overrides(task.Cfg(), flatten(cfg["task"])); expert = task.make_expert(tcfg, dev)
    if cfg["algo_name"] == "expert": return (lambda od, env: expert.act(env.expert_state(True))), tcfg, {"label": "expert (fixed baseline)", "env_steps": 0}
    env0 = task.make_env(dataclasses.replace(tcfg, num_envs=8), dev); path = os.path.join(run_dir, info["results"]["ckpt"]) if ckpt == "selected" else os.path.join(run_dir, "ckpt", ckpt if ckpt.endswith(".pt") else ckpt + ".pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ALGOS[cfg["algo_name"]].load(path, env0, expert, dev), tcfg, {"label": f"{cfg['algo_name']} {os.path.basename(path)[:-3]}", "env_steps": ck.get("env_steps", 0)}


def scenario_frames(task, ctrl, tcfg, scen, dev, title, size=(640, 360), **scenario):
    """Roll out one scripted scenario (same perturbations for every controller) and render it with MuJoCo (EGL on headless machines)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    if hasattr(task, "scenario_frames"):
        return task.scenario_frames(ctrl, tcfg, scen, dev, title, size, **scenario)
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    env = task.scenario_env(tcfg, scen, dev); od = env.reset(); rec = []; fell = None
    ctrl = supervise_residual(ctrl, env, task.make_expert)
    with torch.no_grad():
        for k in range(env.max_steps):
            t = k * env.ctrl_dt; sc = task.script(env, t, scen); q, xr = task.qpos(env)
            rec.append({"t": t, "q": q, "xr": xr, "push": sc["push"], "v_ref": sc["v_ref"], "v": env.s[0, 2].item(), "th": env.s[0, 1].item()})
            od, r, d, inf = env.step(ctrl(od, env)); rec[-1]["applied"] = inf["stages"]["applied"][0].item()
            if inf["fall"][0]: fell = t + env.ctrl_dt; break
    m = mujoco.MjModel.from_xml_string(task.mjcf(tcfg)); dd = mujoco.MjData(m); R = mujoco.Renderer(m, size[1], size[0])
    try: font = ImageFont.load_default(size=17)
    except TypeError: font = ImageFont.load_default()
    frames = []; l = tcfg.sim.l * float(task.condition_cfg(tcfg, task.SCENARIOS[scen]["cond"], 1, 0).fix.com or 1.0)
    for i, f in enumerate(rec + [rec[-1]] * (50 if fell else 0)):
        dd.qpos[:] = f["q"]; dd.mocap_pos[0] = [f["xr"], 0, 0]; mujoco.mj_forward(m, dd); R.update_scene(dd, camera="side")
        if f["push"] and i < len(rec):
            com = np.array([f["q"][0] + l * np.sin(f["q"][2]), 0.0, getattr(task, "axle_z", lambda c: c.sim.r)(tcfg) + l * np.cos(f["q"][2])]); L = 0.25 + 0.4 * abs(f["push"]) / 80
            g = R.scene.geoms[R.scene.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array([.95, .2, .1, 1], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, com - np.array([np.sign(f["push"]) * L, 0, 0]), com); R.scene.ngeom += 1
        img = Image.fromarray(R.render()); dr = ImageDraw.Draw(img)
        dr.text((10, 8), title, fill=(20, 20, 30), font=font)
        dr.text((10, 30), f"t={f['t']:5.2f}s  v_ref={f['v_ref']:+.2f}  v={f['v']:+.2f} m/s  angle={float(np.arctan2(np.sin(f['th']), np.cos(f['th']))):+.2f} rad  torque={f.get('applied', 0):+.2f}", fill=(40, 40, 60), font=font)
        if f["push"] and i < len(rec): dr.text((10, 52), f"PUSH {f['push']:+.0f} N", fill=(220, 40, 20), font=font)
        if fell and i >= len(rec) - 1: dr.text((size[0] // 2 - 60, size[1] // 2 - 20), f"FELL at {fell:.2f}s", fill=(220, 20, 20), font=font)
        frames.append(np.asarray(img))
    R.close(); return frames, {"fell_at": fell, "steps": len(rec), "v_rmse": float(np.sqrt(np.mean([(f["v"] - f["v_ref"]) ** 2 for f in rec])))}


def write_mp4(path, frames, fps):
    import imageio.v2 as iio
    w = iio.get_writer(path, fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=8)
    for f in frames: w.append_data(f)
    w.close()


def cmd_video(a):
    import numpy as np
    dev = device(); info = load_run(a.run); task = TASKS[task_name(info["config"].get("task_name", "wheeled_pendulum"))]; expert_run = info["config"]["algo_name"] == "expert"
    if a.scenario == "push_latency" and hasattr(task, "PROGRESS_SCENARIO"):
        a.scenario = a.cond if hasattr(a, "cond") else task.PROGRESS_SCENARIO
    ck = ["expert"] if expert_run else (sorted(n[:-3] for n in os.listdir(os.path.join(a.run, "ckpt")) if n.startswith("it_")) if a.ckpt == "all" else [a.ckpt])
    run = load_run_obj(a.run); wb = run.mirror_wandb() if a.wandb else None; os.makedirs(run.path("render"), exist_ok=True); vids = run.res.setdefault("videos", {})
    other = None
    scenario = {}
    if hasattr(task, "PROGRESS_SCENARIO"):
        scenario["seed"] = a.seed
        ledger_path = run.path("eval", "ledger.json")
        if os.path.isfile(ledger_path):
            with open(ledger_path) as ledger_file:
                condition = json.load(ledger_file).get(a.scenario, {})
            if condition.get("seed") == a.seed:
                scenario["index"] = condition["worst_episode"]["index"]
    if a.with_run:
        c2, t2, m2 = controller_for(a.with_run, "selected", dev); other = scenario_frames(task, c2, t2, a.scenario, dev, f"{m2['label']} | {a.scenario}", **scenario)
    for c in ck:
        ctrl, tcfg, meta = controller_for(a.run, c, dev); fr, stats = scenario_frames(task, ctrl, tcfg, a.scenario, dev, f"{meta['label']} | {a.scenario}", **scenario)
        out = run.path("render", f"{a.scenario}_{c}.mp4")
        if other:
            n = max(len(fr), len(other[0])); pad = lambda F: F + [F[-1]] * (n - len(F))
            fr = [np.concatenate([x, y], 1) for x, y in zip(pad(other[0]), pad(fr))]; out = run.path("render", f"{a.scenario}_{c}_vs_{os.path.basename(a.with_run.rstrip('/'))}.mp4")
            stats["other"] = other[1]
        write_mp4(out, fr, round(1 / (tcfg.sim.dt * tcfg.sim.decimation))); vids[os.path.basename(out)] = {**stats, "ckpt": c, "env_steps": meta["env_steps"]}
        print(out if hasattr(task, "scenario_frames") else f"{out}  fell_at={stats['fell_at']}  v_rmse={stats['v_rmse']:.3f}")
        if wb:
            import wandb
            wb.log({f"video/{a.scenario}{'_vs' if other else ''}": wandb.Video(out, format="mp4", caption=f"{c} | env_steps={meta['env_steps']}"), "env_steps": meta["env_steps"]})
    run.save()
    if wb: wb.finish()


def cmd_render(a):
    if a.video:
        return cmd_video(a)
    info = load_run(a.run)
    task = TASKS[task_name(info["config"].get("task_name", "wheeled_pendulum"))]
    if hasattr(task, "PROGRESS_SCENARIO"):
        a.scenario = a.cond
        return cmd_video(a)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dev = device(); info = load_run(a.run); cfg = info["config"]; algo = ALGOS[cfg["algo_name"]]; task = TASKS[task_name(cfg.get("task_name", "wheeled_pendulum"))]
    tcfg = apply_overrides(task.Cfg(), flatten(cfg["task"])); expert = task.make_expert(tcfg, dev)
    env0 = task.make_env(dataclasses.replace(tcfg, num_envs=8), dev); ctrl = algo.load(os.path.join(a.run, info["results"]["ckpt"]), env0, expert, dev)
    render_task = task if task is task_swingup and (tcfg.supervisor.enabled or tcfg.realism.enabled) else task_wheeled_pendulum
    env = render_task.make_env(task.condition_cfg(tcfg, task.CONDITIONS[a.cond], 16, a.seed), dev)
    od = env.reset(); tr = {k: [] for k in ("th", "v", "v_ref", "request", "applied")}
    ctrl = supervise_residual(ctrl, env, task.make_expert)
    torque_stage = "delivered" if render_task is task_swingup and env.cfg.realism.enabled else "applied"
    if torque_stage == "delivered":
        tr["delivered"] = []
    with torch.no_grad():
        for _ in range(env.max_steps):
            req = ctrl(od, env); od, r, d, inf = env.step(req)
            s = inf["stages"]; tr["th"].append(env.s[0, 1].item()); tr["v"].append(env.s[0, 2].item()); tr["v_ref"].append(env.v_ref[0].item())
            tr["request"].append(s["request"][0].item()); tr["applied"].append(s["applied"][0].item())
            if torque_stage == "delivered":
                tr["delivered"].append(s["delivered"][0].item())
            if d[0]: break
    t = [i * env.ctrl_dt for i in range(len(tr["th"]))]; fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t, tr["th"]); ax[0].set_ylabel("pitch [rad]"); ax[1].plot(t, tr["v"], label="v"); ax[1].plot(t, tr["v_ref"], "--", label="v_ref"); ax[1].legend(); ax[1].set_ylabel("m/s")
    ax[2].plot(t, tr["request"], label="request"); ax[2].plot(t, tr[torque_stage], label=f"{torque_stage}/tau_max"); ax[2].legend(); ax[2].set_xlabel("s"); fig.suptitle(f"{os.path.basename(a.run)} | {a.cond}")
    os.makedirs(os.path.join(a.run, "render"), exist_ok=True); png = os.path.join(a.run, "render", f"{a.cond}.png"); fig.savefig(png, dpi=110)
    json.dump(tr, open(os.path.join(a.run, "render", f"{a.cond}_trace.json"), "w")); print(png)


def cmd_plot(a):
    """Offline learning curves from metrics.jsonl (no W&B needed): success, err p95 (task ERR_KEY) and violation rate on the headline conditions.
    Runs whose names differ only in -s<seed> are drawn as one seed group: mean line plus min-max band."""
    import re

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    panels = [(c, m) for m in a.metrics.split(",") for c in HEADLINE]
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5)); axs = axs.T.reshape(-1); groups = {}
    for rd in a.runs:
        info = load_run(rd); name = os.path.basename(rd.rstrip("/")).split("_flatrl")[-1].lstrip("_-")
        if info["config"]["algo_name"] == "expert":
            ev = info["results"]["eval"]
            for ax, (c, m) in zip(axs, panels):
                v = ev[c].get(m, ev[c].get("v_rmse_p95")) if m == "err_p95" else ev[c].get(m, float("nan"))
                ax.axhline(v, ls="--", c="k", lw=1.2, label=f"{name} (fixed baseline)")
            continue
        rows = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))]; groups.setdefault(re.sub(r"-s\d+$", "", name), []).append(rows)
    for g, runs in groups.items():
        for ax, (c, m) in zip(axs, panels):
            ks = [f"eval/{c}/{m}", f"eval/{c}/v_rmse_p95"] if m == "err_p95" else [f"eval/{c}/{m}"]
            ser = [[(r[a.x], next(r[k] for k in ks if k in r)) for r in rows if any(k in r for k in ks)] for rows in runs]
            n = min(len(sr) for sr in ser)
            if not n: continue
            arr = np.array([[p for p in sr[:n]] for sr in ser]); x = arr[:, :, 0].mean(0); y = arr[:, :, 1]
            line, = ax.plot(x, y.mean(0), marker="o", ms=3, lw=1.6, label=f"{g} (n={len(runs)})")
            if len(runs) > 1: ax.fill_between(x, y.min(0), y.max(0), color=line.get_color(), alpha=.15)
    for ax, (c, m) in zip(axs, panels): ax.set_title(f"{c}: {m}", fontsize=11); ax.grid(alpha=.3); ax.set_xlabel(a.x)
    axs[0].legend(fontsize=8, loc="best"); fig.suptitle(a.title or "flatrl learning curves (in-training eval, seed 123; seed groups: mean, band = min-max)"); fig.tight_layout()
    fig.savefig(a.out, dpi=110); print(a.out)


def task_consts(task, tcfg, dev):
    """Constants the browser sim (export_web/sim.js) needs for one task, incl. the expert law."""
    ex = task.make_expert(tcfg, dev); E = {"type": "lqr", "K": ex.K_np.reshape(-1).tolist()}
    if hasattr(ex, "k_e"): E.update(type="swingup", J=ex.J, Mgl=ex.Mgl, m11=ex.m11, Mlr=ex.Mlr, k_e=ex.k_e, k_x=ex.k_x, k_v=ex.k_v, catch=ex.catch)
    return {"mode": "swingup" if task is task_swingup else "balance", "sim": dataclasses.asdict(tcfg.sim), "act": dataclasses.asdict(tcfg.act), "hist": tcfg.obs.hist,
            "obs": dataclasses.asdict(tcfg.obs), "obs_scale": task.OBS_SCALE.tolist(), "noise_std": task.NOISE_STD.tolist(), "max_lat": task.MAX_LAT, "expert": E,
            "conditions": dict(task.CONDITIONS), "scenarios": task.SCENARIOS}, ex


def cmd_export(a):
    """Static browser viewer: ONNX actor per run (any task), per-task constants + expert law, the MJCFs, and torch reference traces for the JS parity check."""
    import numpy as np
    import onnxruntime as ort
    dev = "cpu"; web = os.path.abspath(a.web); os.makedirs(os.path.join(web, "policies"), exist_ok=True)
    for f in os.listdir(os.path.join(REPO, "export_web")): shutil.copy(os.path.join(REPO, "export_web", f), web)
    man = {"policies": [], "tasks": {}, "created": common.now(), "git": common.git_info(REPO)}; traces = {}
    for item in a.runs.split(","):
        label, rd = item.split("=", 1); info = load_run(rd); cfg = info["config"]; algo = ALGOS[cfg["algo_name"]]; tn = task_name(cfg.get("task_name", "wheeled_pendulum")); task = TASKS[tn]
        tcfg = apply_overrides(task.Cfg(), flatten(cfg["task"])); env0 = task.make_env(dataclasses.replace(tcfg, num_envs=2), dev)
        if tn not in man["tasks"]:
            man["tasks"][tn], _ = task_consts(task, tcfg, dev); open(os.path.join(web, f"model_{tn}.xml"), "w").write(task.mjcf(tcfg))
        ex = task.make_expert(tcfg, dev)
        mod, residual = algo.export_actor(os.path.join(rd, info["results"]["ckpt"]), dev); x = torch.zeros(1, env0.obs_dim)
        path = os.path.join(web, "policies", f"{label}.onnx")
        torch.onnx.export(mod, (x,), path, input_names=["obs"], output_names=["action"], dynamic_axes={"obs": {0: "n"}, "action": {0: "n"}}, dynamo=False)
        o = torch.randn(64, env0.obs_dim); ref = mod(o).detach().numpy().reshape(-1)
        got = ort.InferenceSession(path).run(None, {"obs": o.numpy()})[0].reshape(-1); err = float(np.abs(got - ref).max())
        ev = info["results"].get("eval", {})
        man["policies"].append({"label": label, "file": f"policies/{label}.onnx", "task": tn, "algo": cfg["algo_name"], "residual": residual, "run": os.path.basename(rd.rstrip("/")),
                                "ckpt": info["results"]["ckpt"], "onnx_max_abs_err": err, "success": {c: ev.get(c, {}).get("success") for c in ev}})
        if getattr(tcfg, "realism", None) and tcfg.realism.enabled:
            man["policies"][-1]["realism"] = dataclasses.asdict(tcfg.realism)
        # Torch reference with noise off and scripted command/push, replayed by check_parity.mjs.
        P = task.PARITY; env = task.make_env(task.condition_cfg(tcfg, P["cond"], 1, 0), dev); od = env.reset(); tr = []
        realism_params = {name: value.item() for name, value in env.realism.params.items()} if "realism" in man["policies"][-1] else None
        with torch.no_grad():
            for k in range(P["steps"]):
                env.v_ref.fill_(P["vref"] if k >= P["vref_k"] else 0.0); env.cmd_timer.fill_(1e9); env.F.fill_(P["F"] if P["F_k"][0] <= k < P["F_k"][1] else 0.0)
                req = mod(od["obs"]).reshape(-1) + (ex.act(env.expert_state(True)) if residual else 0); tr.append({"s": env.s[0].tolist(), "req": req.item()})
                od, *_ = env.step(req)
        traces[label] = {"trace": tr, **{k: P[k] for k in ("vref", "vref_k", "F", "F_k")}}
        if realism_params is not None:
            traces[label]["realism_params"] = realism_params
        print(f"{label} ({tn}): {path}  onnx vs torch max|err|={err:.2e}")
    json.dump({"traces": traces}, open(os.path.join(web, "parity_ref.json"), "w"))
    json.dump(man, open(os.path.join(web, "manifest.json"), "w"), indent=1, default=list); print(f"site: {web}")


def cmd_smoke(a):
    if a.task:
        t0 = time.time()
        task, dev = TASKS[a.task], device()
        print(task.preflight(task.train_cfg(), dev))
        print(f"SMOKE PASS in {time.time() - t0:.1f}s on {dev}")
        return
    t0 = time.time(); dev = device(); tmp = tempfile.mkdtemp(prefix="flatrl_smoke_"); task = task_wheeled_pendulum; ok = True
    def check(name, cond, extra=""):
        nonlocal ok; ok &= bool(cond); print(f"  [{'ok' if cond else 'FAIL'}] {name} {extra}")
    cfg = task.train_cfg(); cfg.num_envs = 256; cfg.sim.episode_s = 2.0; ex = task.make_expert(cfg, dev)
    led = task.evaluate(lambda od, env: ex.act(env.expert_state(True)), cfg, task.CONDITIONS["nominal"], n=256, device=dev)
    check("expert nominal success >= 0.95", led["success"] >= 0.95, f"{led['success']:.3f}")
    st = led["stages"]; check("action chain stages logged", set(st) == {"request", "clipped", "filtered", "delivered", "applied"})
    runs = []
    for algo, extra in (("ppo", ["algo.iters=3", "algo.eval_every=1"]), ("apg", ["algo.iters=3", "algo.horizon=8", "algo.eval_every=1"]),
                        ("bc", ["algo.dart_rounds=1", "algo.dagger_rounds=1", "algo.collect_steps=16", "algo.fit_steps=20"])):
        ns = argparse.Namespace(task="wheeled_pendulum", algo=algo, tag="smoke", seed=0, set=["task.num_envs=256", "task.sim.episode_s=2.0"] + extra, predict="smoke: runs end to end", root=tmp, name=None, eval_n=64, eval_conds="nominal,holdout_dr,train_dist", quiet=True)
        cmd_train(ns); runs.append(os.path.join(tmp, run_name(ns, algo)))
        r = json.load(open(os.path.join(runs[-1], "results.json")))
        check(f"{algo}: results.json ok + eval + ckpt", r["status"] == "ok" and "holdout_dr" in r["eval"] and os.path.exists(os.path.join(runs[-1], "ckpt", "last.pt")))
        check(f"{algo}: metrics.jsonl has rows", sum(1 for _ in open(os.path.join(runs[-1], "metrics.jsonl"))) >= 2)
    cmd_diff(argparse.Namespace(a=runs[0], b=runs[1], json=False, quiet=True))
    su = task_swingup; scfg = su.train_cfg(); scfg.num_envs = 256; sx = su.make_expert(scfg, dev)
    led = su.evaluate(lambda od, env: sx.act(env.expert_state(True)), scfg, su.CONDITIONS["nominal"], n=256, device=dev)
    check("swingup expert nominal success >= 0.9", led["success"] >= 0.9, f"{led['success']:.3f}  t_up p50 {led['t_up']['p50']:.2f}s")
    ns = argparse.Namespace(task="swingup", algo="ppo", tag="smoke", seed=0, set=["task.num_envs=256", "algo.iters=2", "algo.eval_every=1"], predict="smoke: swingup trains",
                            root=tmp, name=None, eval_n=64, eval_conds="nominal,train_dist", quiet=True)
    cmd_train(ns); r = json.load(open(os.path.join(tmp, run_name(ns, "ppo"), "results.json")))
    check("swingup ppo: results.json ok + selection logged", r["status"] == "ok" and "select" in r and r.get("err_key") == "t_up")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"SMOKE {'PASS' if ok else 'FAIL'} in {time.time() - t0:.1f}s on {dev}"); sys.exit(0 if ok else 1)


def build_parser():
    p = argparse.ArgumentParser(prog="rl.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = p.add_subparsers(dest="verb", required=True)
    s = sp.add_parser("smoke"); s.set_defaults(f=cmd_smoke)
    s.add_argument("--task", choices=[name for name, task in TASKS.items() if hasattr(task, "preflight")])
    s = sp.add_parser("train"); s.set_defaults(f=cmd_train); s.add_argument("--task", default="wheeled_pendulum", type=task_name, choices=[*TASKS, *TASK_ALIASES], help="task name; wip is the old name of wheeled_pendulum, kept as an alias"); s.add_argument("--algo", default="ppo", choices=ALGOS)
    s.add_argument("--tag", default="run"); s.add_argument("--seed", type=int, default=0); s.add_argument("--set", action="append"); s.add_argument("--predict", default="")
    s.add_argument("--root", default=DEFAULT_ROOT); s.add_argument("--name"); s.add_argument("--eval-n", type=int, dest="eval_n"); s.add_argument("--eval-conds", dest="eval_conds")
    s.add_argument("--wandb", action="store_true"); s.add_argument("--group"); s.add_argument("--seeds", help="comma list: one run per seed, tag suffixed -s<seed>")
    s.add_argument("--no-progress", action="store_true", help="disable G1 checkpoint progress rendering for this run")
    s.add_argument("--holdout-selected-only", action="store_true", help="omit holdout from the extra last-checkpoint ledger")
    s = sp.add_parser("eval"); s.set_defaults(f=cmd_eval); s.add_argument("--run"); s.add_argument("--expert", action="store_true"); s.add_argument("--task", default="wheeled_pendulum", type=task_name, choices=[*TASKS, *TASK_ALIASES], help="task name; wip is the old name of wheeled_pendulum, kept as an alias")
    s.add_argument("--n", type=int); s.add_argument("--conds"); s.add_argument("--root", default=DEFAULT_ROOT); s.add_argument("--name"); s.add_argument("--predict", default="expert baseline")
    s.add_argument("--wandb", action="store_true"); s.add_argument("--group")
    s.add_argument("--no-progress", action="store_true", help="skip G1 NablaPO checkpoint progress rendering for this evaluation")
    s = sp.add_parser("diff"); s.set_defaults(f=cmd_diff); s.add_argument("a"); s.add_argument("b"); s.add_argument("--json", action="store_true")
    s = sp.add_parser("ls"); s.set_defaults(f=cmd_ls); s.add_argument("--root", default=DEFAULT_ROOT); s.add_argument("--json", action="store_true")
    s.add_argument("--group", action="store_true"); s.add_argument("--match")
    s = sp.add_parser("render"); s.set_defaults(f=cmd_render); s.add_argument("--run", required=True); s.add_argument("--cond", default="nominal"); s.add_argument("--seed", type=int, default=123)
    s.add_argument("--video", action="store_true"); s.add_argument("--scenario", default="push_latency"); s.add_argument("--ckpt", default="selected")
    s.add_argument("--with", dest="with_run"); s.add_argument("--wandb", action="store_true")
    s = sp.add_parser("plot"); s.set_defaults(f=cmd_plot); s.add_argument("runs", nargs="+"); s.add_argument("--out", required=True); s.add_argument("--x", default="train_s"); s.add_argument("--title"); s.add_argument("--metrics", default="success,err_p95,violation_rate", help="3 comma-separated eval metrics")
    s = sp.add_parser("export"); s.set_defaults(f=cmd_export); s.add_argument("--web", required=True); s.add_argument("--runs", required=True)
    return p


def main():
    p = build_parser()
    a = p.parse_args()
    if a.verb == "eval" and not (a.run or a.expert): p.error("eval needs --run RUN or --expert")
    if a.verb == "train" and a.seeds:
        tag = a.tag
        for sd in [int(x) for x in a.seeds.split(",")]:
            a.seed, a.tag = sd, f"{tag}-s{sd}"; a.f(a)
        return
    a.f(a)


if __name__ == "__main__":
    main()
