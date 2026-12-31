# flatrl

[![CI](https://github.com/robodreamer/flatrl/actions/workflows/ci.yml/badge.svg)](https://github.com/robodreamer/flatrl/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU%20or%20CPU-EE4C2C?logo=pytorch&logoColor=white)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**A flat, agent-friendly RL policy training framework.** One file per task, one file per algorithm, plain dataclass configs, one CLI, and machine-readable runs.

![Wheeled-pendulum v0.2 learning curves, 5 seeds per variant](docs/results/v0.2/curves_wheeled_5seeds.png)

"Flat" means flat *structure* (files and configs), not flat terrain.

## Features

- One greppable file per task and one per algorithm. No managers, registries, or Hydra.
- Closed loop: **edit -> smoke -> train -> eval ledger -> diff**.
- Deployable actor observations; privileged critic observations.
- Action chain logged per stage: request, clip, rate limit, latency, torque-speed envelope, applied.
- Named train and holdout domain-randomization sets. Holdout is never trained on.
- Tail ledger: success, violation rate, p50/p95/worst error, peak torque, saturation.
- `--predict` stored with every run. Optional W&B mirror; local JSON stays canonical.
- CPU toy tasks for smoke, tests, and short training. GPU tasks for G1 and Franka Panda.

## Tasks

| Task | Device | Robot | Script / CLI |
|---|---|---|---|
| `wheeled_pendulum` | CPU or GPU | planar wheeled inverted pendulum | `python rl.py train --task wheeled_pendulum --algo ppo` |
| `swingup` | CPU or GPU | wheeled pendulum on a rail | `python rl.py train --task swingup --algo ppo --set algo.residual=true` |
| `g1_velocity` | GPU (MuJoCo Warp) | Unitree G1 | `python rl.py train --task g1_velocity --algo ppo` |
| `g1_velocity_nabla` | GPU (NablaEngine) | Unitree G1 | `python rl.py train --task g1_velocity_nabla --algo nablapo` |
| `franka_reach` | GPU (MuJoCo Warp) | Franka Panda | `python rl.py train --task franka_reach --algo ppo` |
| `franka_lift` | GPU (MuJoCo Warp) | Franka Panda | `python rl.py train --task franka_lift --algo ppo` |
| `franka_bottle` | GPU (MuJoCo Warp) | Franka Panda | `python rl.py train --task franka_bottle --algo ppo` |
| `franka_cup_pyramid` | GPU (MuJoCo Warp) | Franka Panda | `python rl.py train --task franka_cup_pyramid --algo ppo` |
| `franka_cable_insertion` | GPU (MuJoCo Warp) | Franka Panda | `python rl.py train --task franka_cable_insertion --algo ppo` |
| `franka_cable_insertion_v2` | GPU (MuJoCo Warp) | Franka Panda | `python rl.py train --task franka_cable_insertion_v2 --algo ppo` |

PPO (scratch, fine-tune, residual), APG, BC/DART/DAgger, and NablaPO are implemented. Opt-in helpers: `supervisor.py` and `actuator_realism.py`. Five-seed toy results are in [docs/HISTORY.md](docs/HISTORY.md).

> Status: **v0.3.0 is prepared as the first public prerelease.** No GitHub release or tag exists yet; the owner will cut v0.3.0 after merge. CPU CI covers lint, smoke, and the toy-task tests. The eight GPU tasks (`g1_velocity`, `g1_velocity_nabla`, and the six Franka tasks) were **not verified in CPU CI**.

## Why

Manager-based frameworks (Isaac Lab, mjlab) spread one task over many files. For agentic iteration that costs time and causes mistakes. flatrl keeps everything about a task in one file. Details: [docs/design.md](docs/design.md).

## Quickstart

Requirements: Python 3.10+ (pure Python on top of PyTorch; no compiler needed).

```bash
# 1. clone and create a virtual environment
git clone https://github.com/robodreamer/flatrl.git && cd flatrl     # or git@github.com:robodreamer/flatrl.git
python -m venv .venv && source .venv/bin/activate                     # Windows: .venv\Scripts\activate

# 2. install PyTorch first: pick ONE (see https://pytorch.org/get-started/locally for other CUDA builds)
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU only (fine for smoke, tests and the toy tasks)
# pip install torch                                                   # default PyPI wheel (CUDA build on Linux)

# 3. install flatrl and the dev tools (numpy, matplotlib, pytest, ruff)
pip install -e ".[dev]"

# 4. check the install and run the tests
python rl.py smoke                          # must print SMOKE PASS (~13-15 s on CPU here)
pytest -q                                   # 49 passed, 42 skipped on CPU (~12 s)
```

If `python -m venv` fails because `ensurepip` is missing, install the matching `python3-venv` package, or create the environment with `uv venv`.

With [uv](https://docs.astral.sh/uv/): `uv venv && uv pip install torch --index-url https://download.pytorch.org/whl/cpu && uv pip install -e ".[dev]"`, then prefix commands with `uv run`. GPU is picked up automatically when `torch.cuda.is_available()`.

### Short CPU training path

This run was verified on CPU: 200 PPO iterations, 2,048 envs, about 2 min train time, selected train_dist success about 0.90, holdout_dr about 0.40.

```bash
python rl.py train --algo ppo --tag cpu --set algo.iters=200 --set task.num_envs=2048 --predict "CPU PPO reaches >=0.85 train_dist in about 2 min"
python rl.py ls
```

Default training uses 300 iterations and 4,096 envs. That is the setting behind the stored toy results and is slower on CPU.

### Baseline, train, eval

```bash
python rl.py eval --expert                  # fixed LQR baseline ledger (same seeds as every run)
python rl.py train --algo ppo --tag first --predict "PPO hits >=0.95 train_dist; holdout_dr worse"
python rl.py ls                             # table of runs
python rl.py eval --run runs/<DATE>_flatrl_wheeled_pendulum-ppo-first    # tail ledger for a saved run, all conditions
python rl.py diff RUN_A RUN_B               # config diff + metrics on shared axes (--json for machines)
python rl.py render --run RUN --cond holdout_dr
python rl.py train --algo apg --tag first --set task.rew.vel=2 --set algo.lr=5e-4 --predict "..."
```

Runs are written to `./runs` (git-ignored; override with `FLATRL_RUNS` or `--root`), never into tracked source.

### G1 and Panda assets, MuJoCo Warp, GPU

The eight GPU tasks need a CUDA GPU, MuJoCo, and MuJoCo Warp. Model files are **not** shipped in this repo.

```bash
# CUDA PyTorch first (see pytorch.org), then:
pip install -e ".[dev]"
pip install -e ".[warp]"                    # mujoco, mujoco-warp, warp-lang

# public MJCF sources: MuJoCo Menagerie
git clone https://github.com/google-deepmind/mujoco_menagerie.git
export FLATRL_G1_XML="$PWD/mujoco_menagerie/unitree_g1/g1.xml"
export FLATRL_PANDA_XML="$PWD/mujoco_menagerie/franka_emika_panda/panda.xml"
# or pass --set task.xml_path=...
```

`g1_velocity_nabla` also needs `pip install -e ".[nabla]"` and a CUDA 12.x `nvcc` for the one-time engine compile. Warp kernel caches default to `FLATRL_WARP_CACHE` or `~/.cache/flatrl/warp`.

CPU CI does not install Warp, does not download Menagerie, and skips the GPU tests.

### See it train: W&B, videos, browser viewer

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
task_<name>.py     TASK: env + physics + action chain + obs + reward + DR sets + eval conditions + ledger
expert_<name>.py   model-based expert behind a 3-method contract
algo_<name>.py     ALGORITHM (PPO, APG, BC/DART/DAgger, NablaPO), one file each
supervisor.py      opt-in fallback / hand-back for residual-over-expert controllers
actuator_realism.py  opt-in calibrated actuator dynamics and per-world latency
tools/             render_progress.py (imported by rl.py)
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

[docs index](docs/README.md) | [CLI](docs/cli.md) | [adding a task](docs/adding_a_task.md) | [design (historical)](docs/design.md) | [playbook](docs/playbook.md) | [roadmap](docs/roadmap.md) | [measurements](docs/measurements.md) | [references](docs/references.md) | [history](docs/HISTORY.md) | [CHANGELOG](CHANGELOG.md) | [AGENTS.md](AGENTS.md)

## Citation

If you use flatrl in research, please cite this repository:

```bibtex
@software{park_flatrl,
  author  = {Andy Park},
  title   = {flatrl: a flat, agent-friendly RL policy training framework},
  url     = {https://github.com/robodreamer/flatrl},
  version = {0.3.0},
  license = {Apache-2.0}
}
```

Machine-readable metadata is in [CITATION.cff](CITATION.cff).

## Acknowledgments

flatrl is influenced by:

- [rsl_rl](https://github.com/leggedrobotics/rsl_rl): a small on-policy RL core used by legged-robot stacks.
- [mjlab](https://github.com/mujocolab/mjlab): MuJoCo Warp robot learning, and the manager layout flatrl deliberately does not copy.
- [CleanRL](https://github.com/vwxyzjn/cleanrl): single-file algorithm implementations.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md). Changes to defaults need a ledger comparison against the fixed baseline and a CHANGELOG note. Community standards: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), [third-party notes](docs/third_party.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
