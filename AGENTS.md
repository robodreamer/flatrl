# AGENTS.md (flatrl)

Read this first. It is written for a coding agent that edits, trains and debugs here. Keep it under ~120 lines; if a rule is not used in the loop below, delete it.

## Ground rules
- Python via a project venv in the repo (`python -m venv .venv`), never system-wide installs. Install torch first (CPU: `pip install torch --index-url https://download.pytorch.org/whl/cpu`, GPU: see pytorch.org), then `pip install -e ".[dev]"` (full steps in README). Ask the owner before any system-wide install or deletion.
- Everything about a task lives in one `task_<name>.py`. Everything about an algorithm lives in one `algo_<name>.py`. Do not create base classes, registries, managers, config files (yaml/json/hydra), or new shared modules. If a thing seems to need a shared module, put it in `common.py` (budget 250 lines, enforced by test) and say why in the commit.
- A new task or a variant is a **copy** of the nearest task file, not a subclass. Duplication is the price of "one file to read".
- Configs are plain dataclasses at the top of the task/algo file. Override from the CLI: `--set task.rew.vel=2 --set algo.lr=3e-4`. Unknown keys raise and list valid names.
- Run outputs go to `./runs` (git-ignored; override with `FLATRL_RUNS` or `--root`), never into tracked files. Run folder = `<date>_flatrl_<task>-<algo>-<tag>/`.
- Do not promote toy results to defaults. Defaults change only with a ledger comparison against the fixed baseline (`rl.py eval --expert`) on all conditions, and a note in CHANGELOG.

## The debug loop (use exactly this order)
1. `python rl.py smoke` (~13-15 s on CPU). Must print SMOKE PASS before and after every edit. `pytest -q` (or `python tests/test_flatrl.py`) for the unit tests (48 passed, 42 skipped on CPU without GPU assets).
2. Write the prediction first: `--predict "what I expect, with numbers, and why"` (it is stored in results.json and shown by `ls`/`diff`).
3. `python rl.py train ... --tag <short>`. Read `results.json` (status, train_s, eval summary) and tail `metrics.jsonl`. A crashed run has `status: failed` with `error` and `traceback` in results.json.
4. Read the **ledger**, not the mean return: `eval/ledger.json` has per condition: success, violation_rate, p50/p95/worst of v_rmse, peak torque, saturation fraction, max command step, per-term reward means, per-stage action stats (request/clipped/filtered/delivered/applied) and the worst episode's sampled parameters.
5. `python rl.py diff <baseline run> <this run>` (or `--json`). Compare on shared conditions and seeds. Single-seed differences under ~0.03 success are noise.
6. Diagnose with `python rl.py render --run RUN --cond <worst condition>` and the worst_episode params. Then edit the one file, go to 1.

## Where things are (grep targets)
- Reward terms: `WheeledPendulum._reward` + `Rew` weights in `task_wheeled_pendulum.py`. Add a term = one field + one line.
- DR: `DR` dataclass, `DRS` dict (train/holdout/none), `PAR_NAMES`, used as `self.par[name]` in physics. Add a parameter = DR field, DRS ranges, PAR_NAMES, use in `_accel` (and optional `Fix` field for eval pins).
- Action chain: `WheeledPendulum.step` (request -> clip -> rate limit -> latency -> torque-speed envelope -> applied); stages are returned in `info["stages"]`.
- Eval conditions: `CONDITIONS` dict (dotted overrides) + `evaluate` in the task file. Eval seed is fixed (123) so every controller sees identical episodes.
- W&B / videos / viewer: `Run.mirror_wandb` (common.py), `cmd_video` + `scenario_frames` (rl.py), `mjcf`, `SCENARIOS`, `script` (VIEW section of the task file), `cmd_export` + `export_web/`. Changing the task physics, obs or action chain means updating `export_web/sim.js` too; `rl.py export` + `node export_web/check_parity.mjs` must print PARITY PASS.
- Tasks: `task_wheeled_pendulum.py` (dense reward, LQR expert) and `task_swingup.py` (sparse, terminal-heavy reward, `expert_swingup.py`). Each task sets `ERR_KEY` (the ledger metric reported as err p50/p95/worst) and `PARITY` (browser-sim parity trace). Results quote the **selected** checkpoint (late-window minimum on train_dist; holdout never used for selection) next to the last one; compare seed groups with `rl.py ls --group`, never single seeds.
- Expert contract: `act(z)` -> normalized action, optional `cost`, `value`; `task.expert_state(measured)` supplies z.

## Secrets
- The W&B key comes from env `WANDB_API_KEY`, `wandb login`, or a mode-600 file named by `FLATRL_WANDB_KEY_FILE` outside the repo. Never print, log or commit it; pass it to another machine only over stdin.

## Conventions
- Observations are deployable (noisy, delayed) for the actor; privileged for the critic only. `priv_dim` is computed, never hard-coded.
- Policy output is a request: bound, rate-limit, project, and log the stages separately. Judge by tails (p95, worst, violation rate, saturation), not mean return.
- DR ranges are hypotheses. Train and holdout sets are named and separate; the holdout set is never trained on.
- Compare against the fixed expert baseline run; never against last week's numbers from a different seed or condition list.
- Time budgets: `algo.budget_s` stops training at a wall-clock limit (eval excluded) for fair comparisons.
- Keep functions short; prefer inlining a helper that is used once. No defensive wrappers; fail loudly with the key name.

## Overnight loop (autoresearch style, optional)
One scalar to optimize (e.g. holdout_dr success at fixed `algo.budget_s`), guard metrics that must not regress (violation_rate, sat_frac p95 on train_dist), one file to edit (the task or algo file), `rl.py ls` is the results table, each experiment = one commit on a branch `auto/<tag>`. Never edit `evaluate`/`CONDITIONS` in the same branch as a policy change.

## Known sharp edges
- `rl.py eval --run` rebuilds the task config from `config.json`; if you change field names, old runs stop loading (bump schema in results.json).
- Torch default RNG is used for policy sampling; env RNG is a private generator seeded by `task.seed`, so evaluation never perturbs training.
- Timeouts are terminal in PPO (toy). Revisit for long horizons.
