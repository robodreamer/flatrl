# Roadmap on top of flatrl

Everything below is built **on** flatrl's structure (one task file, one algo file, one CLI, run folders); none of it adds a layer. Each item names the file(s) it touches.

## v0.2: harder toy, 5 seeds, tail ledger, checkpoint selection (done in 0.2.0, see CHANGELOG; open rows move to v0.3)

Done: `task_swingup.py` + `expert_swingup.py` (swing-up with sparse reward; init effect measured over 5 seeds), `train --seeds`, `ls --group`, late-window checkpoint selection, complete tail ledger. Open for v0.3: supervisor (expert fallback with hysteresis, minimum hold, settle window, authority ramp) on the swing-up, where residual and fine-tune seeds lose the nominal swing-up; stale-action eval; stiction/backlash state; DR width sweep; collapse-rate study with >= 6 seeds.

| Item | Where | Done when |
|---|---|---|
| Harder task: nonlinear expert (swing-up / saturating MPC) and a sparse reward where init matters | `task_wheeled_pendulum2.py` (copy of task_wheeled_pendulum.py) + `expert_mpc.py` | Prediction written first; five-way comparison (scratch, naive, safeguarded, residual, BC-init) shows an init effect or shows none, over 5 seeds |
| 5 seeds on the main table | `rl.py train --seeds 0,1,2,3,4` (loop inside the CLI) and `rl.py ls --group` (mean, min, worst seed) | A table with seed spread; single-seed claims banned in docs |
| Port BC/DART/DAgger and PPO critic warm-up | `algo_bc.py`, flags in `algo_ppo.py` | **Ported in 0.1.2** (seed 0: BC within 0.012 of the expert on every condition, as in mbc2rl). Multi-seed table still open |
| Tail ledger extensions: per-episode DR ledger and one-at-a-time width sweep | `task_wheeled_pendulum2.py` `evaluate` | Dominant uncertainty identified per condition |
| Checkpoint selection and a lasting imitation anchor (2 of 6 mbc2rl PPO fine-tunes collapsed late) | `algo_ppo.py`: save `ckpt/it_*.pt` every K iterations, `best.pt` by late-window minimum of holdout success; ablate BC floor vs annealed to 0, lr cap 3e-4 vs 1e-3 | Collapse rate over >= 6 seeds per variant |
| Stale-action eval, supervisor (hysteresis, hold, settle, ramp, state alignment), stiction/backlash state | task file sections | Playbook rows in docs/playbook.md flip to Implemented |
| Time budget for fair comparisons | `algo.budget_s` (exists) | All comparisons quoted at equal train_s |

## Stage 3: mjlab physics, without its managers

Spike first (1-2 days): `task_wheeled_pendulum_mj.py` builds the wheeled pendulum as MJCF and drives it through mjlab's `Simulation`, `Entity`, `Scene` and actuator classes directly (their tests construct these without the manager env). Gate: the LQR expert's ledger on the MJCF matches the torch toy within noise on the shared conditions, and `rl.py smoke` stays under 15 s.

Then the tracking and viewing stack, each as an optional verb or hook so the core stays small.
Status 0.1.2: W&B, per-checkpoint videos and a browser viewer are **done on the torch toy** (videos replay torch states in MuJoCo; the viewer runs a JS port of the toy physics, parity-checked against torch). The mjswan / MuJoCo-WASM variant waits for the MJCF physics spike above.

| Capability | Design | Files |
|---|---|---|
| **W&B** | optional mirror: `--wandb` on train, eval and render makes `Run.mirror_wandb` log to W&B; JSONL stays canonical | `common.py` (<= 10 lines) |
| **Per-checkpoint videos** | `rl.py render --run RUN --ckpt all --video` runs as a separate process after training (MuJoCo EGL offscreen, saved under `render/<ckpt>.mp4`, indexed in results.json), never inside the training loop | `rl.py` + the task file's render hook |
| **mjswan browser viewer** (MuJoCo WASM + ONNX Runtime Web, checkpoint picker, drag-to-push, sliders) | `rl.py export --web DIR --runs label=RUN[,label=RUN...]` writes the MJCF, ONNX policies per checkpoint and a static page; hosting via Grok Build; the push/slider controls map onto the task's `Push` and `Fix` dataclass fields | `rl.py` + `export_web/` assets (static) |
| **Training speed** (XMimic/XSoma lessons) | speed variants as sibling algorithm files (`algo_ppo_graph.py`, `algo_apg.py`); CUDA-graph rollout only if the task's step is graph-safe (mjlab's Simulation captures graphs) | algo files |

## Stage 4+: wheelbase / biped

- `task_wheelbase.py`: wheelbase + torso + arm in mjlab physics, actuator model (harmonic-drive: speed-dependent torque, stiction, backlash, compliance as separately randomized states) between the request chain and the sim; no joint torque in actor obs; wrist F/T model; WBC/QP expert in the loop with residual slots.
- `task_biped.py`: terrain, pushes, gait phase; XSoma-style exact-reward APG as a locomotion option.
- Hardware: shadow mode (policy logged, not applied) first; safety case rests on the WBC, bounds and monitor.
- Decision at stage 4: per-task directory exception if a task file exceeds ~800 lines (design.md 4.9).

## mbc2rl retirement

1. Now: frozen (tag `v0.1-final`, FROZEN.md). Results and experiment folders stay.
2. When flatrl reproduces the mbc2rl toy table and speed benchmark within noise (v0.2 port gate): mark archived in its README. Never delete.
