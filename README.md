# flatrl

[![CI](https://github.com/robodreamer/flatrl/actions/workflows/ci.yml/badge.svg)](https://github.com/robodreamer/flatrl/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU%20or%20CPU-EE4C2C?logo=pytorch&logoColor=white)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**A flat, agent-friendly RL policy training framework.** One file per task, one file per algorithm, plain dataclass configs, one CLI, and machine-readable runs. No managers, no registries, no Hydra.

"Flat" means flat *structure* (files and configs), not flat terrain.

flatrl is built for a closed loop that a coding agent (or a person) can run quickly: **edit -> smoke -> train -> eval ledger -> diff**. It targets the model-based-controller -> robust RL policy workflow for legged and wheeled robots, and reports tails (p95, worst case, violation rate, saturation) instead of mean return.

> Status: v0.2.0 released; `main` adds the tasks below under `[Unreleased]` in the [CHANGELOG](CHANGELOG.md). Ten tasks are registered: two toy tasks, a wheeled inverted pendulum (balance + velocity tracking, `--task wheeled_pendulum`) and its swing-up on a rail with a sparse reward (`--task swingup`); Unitree G1 velocity tracking on MuJoCo Warp (`--task g1_velocity`) and on differentiable NablaEngine physics (`--task g1_velocity_nabla`, extra `flatrl[nabla]`, algorithm `--algo nablapo`); and six Franka Panda manipulation tasks on MuJoCo Warp (`--task franka_reach`, `franka_lift`, `franka_bottle`, `franka_cup_pyramid`, `franka_cable_insertion`, `franka_cable_insertion_v2`). PPO (scratch, fine-tune, residual), APG, BC/DART/DAgger and NablaPO are implemented; 5-seed toy results are in docs/HISTORY.md. The G1 and Panda tasks load their MJCF from `FLATRL_G1_XML` and `FLATRL_PANDA_XML` (or `--set task.xml_path=...`). See [docs/roadmap.md](docs/roadmap.md).

## Why

Manager-based frameworks (Isaac Lab, mjlab) spread one task over about 10 files and 3,000 lines of indirection. For agentic iteration that costs time and causes mistakes. flatrl keeps everything about a task in one greppable file. Details and measured edit counts: [docs/design.md](docs/design.md).

## Quickstart

Requirements: Python 3.10+ (pure Python on top of PyTorch; no compiler needed).

```bash
# 1. clone and create a virtual environment
git clone https://github.com/robodreamer/flatrl.git && cd flatrl     # or git@github.com:robodreamer/flatrl.git
python -m venv .venv && source .venv/bin/activate                     # Windows: .venv\Scripts\activate

# 2. install PyTorch first: pick ONE (see https://pytorch.org/get-started/locally for other CUDA builds)
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU only (fine for smoke, tests and the toy task)
# pip install torch                                                   # default PyPI wheel (CUDA build on Linux)

# 3. install flatrl and the dev tools (numpy, matplotlib, pytest, ruff)
pip install -e ".[dev]"

# 4. check the install (~20 s) and run the tests
python rl.py smoke                          # 10 checks, must print SMOKE PASS
pytest -q                                   # 14 unit tests, ~7 s
```

With [uv](https://docs.astral.sh/uv/): `uv venv && uv pip install torch --index-url https://download.pytorch.org/whl/cpu && uv pip install -e ".[dev]"`, then prefix commands with `uv run`. GPU is picked up automatically when `torch.cuda.is_available()`.

### Baseline, train, eval

```bash
python rl.py eval --expert                  # fixed LQR baseline ledger (same seeds as every run)
python rl.py train --algo ppo --tag first --predict "PPO hits >=0.95 train_dist in <20 s; holdout_dr worse"
python rl.py ls                             # table of runs
python rl.py eval --run runs/<DATE>_flatrl_wheeled_pendulum-ppo-first    # tail ledger for a saved run, all conditions
python rl.py diff RUN_A RUN_B               # config diff + metrics on shared axes (--json for machines)
python rl.py render --run RUN --cond holdout_dr
python rl.py train --algo apg --tag first --set task.rew.vel=2 --set algo.lr=5e-4 --predict "..."
```

Runs are written to `./runs` (git-ignored; override with `FLATRL_RUNS` or `--root`), never into tracked source.

### See it train: W&B, videos, browser viewer (0.1.2)

```bash
pip install -e ".[viewer]"                  # wandb, mujoco, imageio(-ffmpeg), onnx, onnxruntime, pillow
python rl.py train --algo ppo --tag try1 --wandb --group my-sweep --predict "..."              # W&B mirror (project flatrl)
MUJOCO_GL=egl python rl.py render --run RUN --video --ckpt all --scenario push_latency --wandb  # mp4 per checkpoint (+ W&B)
MUJOCO_GL=egl python rl.py render --run RUN --video --scenario push_latency --with EXPERT_RUN   # side by side vs the expert
python rl.py plot RUN_A RUN_B --out curves.png                                                 # learning curves without W&B
python rl.py export --web SITE_DIR --runs ppo=RUN_A,apg=RUN_B                                  # ONNX + static browser viewer
```

W&B is a mirror: `metrics.jsonl` and `results.json` stay the source of truth. The key comes from `WANDB_API_KEY`, `wandb login`, or a file named by `FLATRL_WANDB_KEY_FILE`; keep it out of the repo. The viewer is a static folder: serve it with any static server you control (for example `python -m http.server 8765 --bind <private address> --directory SITE_DIR`). It runs the exported ONNX policies on a JavaScript port of the task physics; `node export_web/check_parity.mjs SITE_DIR` (needs `onnxruntime-node`) replays a torch reference trace and must print PARITY PASS.

G1 NablaPO training and evaluation render up to six saved checkpoints under `RUN/render/progress` using MuJoCo EGL, Pillow, and FFmpeg. Use `--no-progress` to disable rendering. With `--wandb`, the clips, grid video, and still grid are logged under `progress/`. To render and upload a completed run, use `python tools/render_progress.py RUN --wandb RUN_ID`. Pass `--reuse --out DIR --iterations I [I ...]` to upload an existing grid MP4 and PNG from `DIR`, with checkpoint iterations listed in tile order.

## Layout

```
rl.py              CLI: smoke | train | eval | diff | ls | render | plot | export
common.py          config overrides, tail stats, StageLog, Run writer (budget <= 250 lines)
task_<name>.py     TASK (wheeled_pendulum, swingup, g1_velocity, g1_velocity_nabla, franka_*): env + physics + action chain + obs + reward + DR sets + eval conditions + ledger
expert_<name>.py   model-based expert behind a 3-method contract
algo_<name>.py     ALGORITHM (PPO, APG, BC/DART/DAgger, NablaPO), one file each
supervisor.py      opt-in fallback / hand-back for residual-over-expert controllers
actuator_realism.py  opt-in calibrated actuator dynamics and per-world latency
export_web/        static browser viewer: index.html, sim.js (JS port of the task physics), check_parity.mjs
tests/             unit tests
docs/              design, playbook, roadmap, measurements, history, references
docs/results/      small result summaries quoted in the docs
AGENTS.md          conventions and the debug loop (read first if you are an agent)
```

## Notes

- The task was called `wip` in v0.1.0 and is now `wheeled_pendulum`; `rl.py` still loads runs saved with task name `wip` (see [CHANGELOG](CHANGELOG.md)).

## Concepts

- **Action chain:** request -> clip -> rate limit -> latency -> torque-speed envelope -> applied, logged per stage.
- **Domain randomization:** named, separate train and holdout sets; holdout is never trained on.
- **Tail ledger:** per condition, success, violation rate, p50/p95/worst of tracking error and peak torque, saturation, per-term reward.
- **Predict first:** `--predict` is stored with every run and shown by `ls` and `diff`.

## Docs

[design](docs/design.md) | [playbook](docs/playbook.md) | [roadmap](docs/roadmap.md) | [measurements](docs/measurements.md) | [references](docs/references.md) | [history](docs/HISTORY.md) | [CHANGELOG](CHANGELOG.md) | [AGENTS.md](AGENTS.md)

## Contributing

Read [AGENTS.md](AGENTS.md). Changes to defaults need a ledger comparison against the fixed baseline and a CHANGELOG note.

## License

Apache-2.0. See [LICENSE](LICENSE).
