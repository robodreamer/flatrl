# flatrl design note (v0.1, 14 Dec 2026)

Status: foundation for all following RL work. Builds on mbc2rl v0.1 (frozen, see section 9) and the author's playbook rules.

## 0. Summary

- **Name: flatrl.** Flat files, flat configs, no indirection. Free on PyPI, npm and GitHub as of 14 Dec 2026 (nearest: flatland-rl, plainRL; neither clashes).
- **Structure:** one file per task (env + physics + action chain + obs + reward + DR + eval conditions + ledger), one file per algorithm, one CLI (`rl.py` with smoke/train/eval/diff/ls/render/plot/export), one small shared module (`common.py`, hard budget 250 lines, currently 143), plain dataclass configs, run folders with config.json / prediction.md / metrics.jsonl / results.json / eval/ledger.json.
- **Why:** the design rationale (below), the pattern in the best agent-oriented references (autoresearch, cleanrl, PufferLib, mujoco_playground's task/robot file), and measured: the same edits touch fewer places (section 10).
- **Not claimed:** that wall-clock time per experiment drops (it does not; it is GPU-bound), or that this beats mjlab's managers for a team of humans.

## 1. Design rationale

Manager-based frameworks (Isaac Lab, mjlab) suit hand-written code but spread one task across many files, which slows agentic iteration; flatrl keeps tasks and algorithms in few flat files. Speed and fast iteration are first-class: even when a policy trains in minutes, that only helps if the overhead around each iteration (finding, reading and editing the code, launching, evaluating) is small.

flatrl is **our** design built on this rationale, informed by public agent-oriented references (autoresearch, cleanrl, PufferLib, mujoco_playground) and measured on our own edits (section 10).

## 2. Principles

1. **One closed loop for an agent:** edit -> `smoke` (6 s) -> `train` (with a written prediction) -> `eval` ledger -> `diff` against the fixed baseline. Every step is a CLI verb with machine-readable output.
2. **One file to read per concern.** An agent should never need to open more than the task file, the algorithm file and AGENTS.md to make a change.
3. **Duplication over indirection.** Copy a task to make a variant; do not subclass.
4. **Measure tails, predict first, compare to a fixed baseline** (playbook).
5. **Reuse physics, not frameworks.** MuJoCo Warp / mjlab's `Simulation`/`Entity` later, without its managers.

## 3. Tree (v0.1, as committed)

```
flatrl/
  AGENTS.md  README.md  CHANGELOG.md  pyproject.toml  .gitignore
  rl.py              CLI (180 lines)
  common.py          overrides, tail stats, StageLog, Run writer (113 / 250 budget)
  task_wheeled_pendulum.py        toy task, one file (266 lines): CONFIG | DR | ENV | EVAL | EXPERT
  expert_lqr.py      expert (58)
  algo_ppo.py        PPO (100)      algo_apg.py   APG (65)
  tests/test_flatrl.py  8 unit tests (64)
  docs/              design.md references.md playbook.md roadmap.md measurements.md HISTORY.md
  docs/results/      small result summaries quoted in docs
```

Planned additions (each is a new file, never a new layer): `task_wheeled_pendulum2.py` (v0.2), `algo_bc.py` (BC/DART/DAgger port), `task_wheeled_pendulum_mj.py` (MuJoCo-Warp pendulum, stage 3), `task_wheelbase.py`, `task_biped.py`, later `supervisor.py` (only when a second task needs it).

## 4. Architectural design choices

Each entry: **Decision**, **Why** (few flat files = F, references = R, agent iteration speed = S), **Rejected**, **Cost / risk**.

### 4.1 Single-file tasks, not managers
- **Decision:** a task is one `task_<name>.py` holding config dataclasses, DR sets, physics, action chain, observations, reward terms, eval conditions and the eval ledger. Sections are marked `# ===` so `grep -n "# ==="` is the table of contents.
- **Why:** F: manager configs suit hand-written code but are too spread out for agentic coding; they can be kept in very few files. R: in mjlab the G1 velocity task spans 11 files / 2,001 lines on top of 3.6k lines of managers and env; the same stack in Isaac Lab is bigger; mujoco_playground makes "a task/robot pair = one task.py"; Isaac Lab's own direct workflow is one class per task. S: measured here: adding a reward term or DR parameter is one file (section 10); the agent reads 266 lines instead of ~400 lines over 3 files (mbc2rl) or 2,000+ (mjlab).
- **Rejected:** keeping the manager pattern with better docs (the cost is structural: a term's definition, weight, observation use and logging live in different files); a shared base-class hierarchy (inheritance hides which line runs).
- **Cost / risk:** duplication across tasks (a physics fix must be applied to each copy; mitigated by tests that run on every task file and by keeping tasks few); manager features (curriculum, command, event scheduling, recorders) are re-implemented as plain code in each task; a task file will grow (rule: split only when it passes ~800 lines, into task_<name>_<part>.py siblings, never a subpackage).

### 4.2 Plain dataclass config, no registry, no Hydra
- **Decision:** configs are dataclasses at the top of the task/algo file; one override syntax (`--set task.rew.vel=2`, dotted, typed from the existing field, unknown key raises and lists valid names); `TASKS` and `ALGOS` in `rl.py` are plain dicts that gain a line when a file is added. The whole resolved config is written to `config.json`.
- **Why:** F: fewer files. R: cleanrl (tyro `Args` dataclass) and ProtoMotions/holosoma (typed dataclasses) show the pattern works; HumanoidVerse's Hydra tree is 33 config files next to 50 py files, and mujoco_playground uses a string env registry that couples a broken task to import of all tasks (`AGENTS.md` in mujoco_playground warns about it). S: an agent can grep any field name and land on the one definition and every use.
- **Rejected:** Hydra/OmegaConf (config lives away from code, composition order is invisible to grep); registries and decorators (import-time side effects); yaml per task.
- **Cost / risk:** no config composition or sweeps from the CLI beyond `--set` (v0.2 adds `--seeds` and a sweep verb); tuple/None overrides need the coercion code in `common.py` (about 15 lines); dataclasses give no runtime schema validation beyond type coercion.

### 4.3 One file per algorithm
- **Decision:** `algo_ppo.py`, `algo_apg.py` each contain model, loss, loop, checkpoint save/load, and a `Cfg`; contract is `Cfg`, `train(env, cfg, expert, run, eval_fn)`, `load(path, env, expert, device)`. Variants are flags (`residual`, `bc_coef0`, `mirror`) until they change the loop structure, then sibling files.
- **Why:** R: cleanrl/LeanRL single-file algorithms; LeanRL ships speed variants as sibling files. S: PPO changes (clip, GAE, KL schedule) stay in 100 lines; an agent can diff two algorithm files.
- **Rejected:** an rsl_rl-style runner/alg/storage split (3+ files per change); a trainer base class.
- **Cost / risk:** the small `mlp` helper is duplicated in each algo file on purpose (4 lines); later algorithms that share a rollout buffer will tempt a shared module (rule: wait for the third user).

### 4.4 `common.py` has a hard budget
- **Decision:** shared code is capped at 250 lines, enforced by `test_common_py_stays_under_budget`. Allowed content: override parsing, tail statistics, per-stage action logging, the Run artifact writer. Nothing task- or algorithm-specific.
- **Why:** the usual failure mode is "just one more helper" until `utils/` is the real framework (legged_gym `helpers.py`, mjlab `utils/`). A budget turns that decision into a visible test failure. PufferLib's style guide ("inline every function used once", "do not split up code into more files") is the same instinct.
- **Rejected:** no limit; a package of small utility modules.
- **Cost / risk:** arbitrary threshold (the cap, not the content, is the point; raise it only with an entry in CHANGELOG); the budget pressures code into task files, so task files grow.

### 4.5 Physics-backend boundary
- **Decision:** the only contract between task and algorithm is the VecEnv surface documented at the top of `task_wheeled_pendulum.py` (`num_envs, obs_dim, priv_dim, act_dim, device, reset, step, expert_state, obs, detach`, info keys `fall, timeout, stages, terms, rew_dense, fall_soft`). A task file chooses its own physics: torch equations now; later MuJoCo Warp through mjlab's `Simulation`, `Entity`, `Scene`, actuator classes (`mjlab.sim`, `mjlab.entity`, `mjlab.scene`, `mjlab.actuator`), constructed directly as mjlab's own tests do, **without** `ManagerBasedRlEnv` and `managers/`.
- **Why:** R: mjlab is Apache-2.0, MuJoCo Warp, GPU-batched, with real DC/PD/learned actuator classes and DR hooks that we want for harmonic-drive actuator models; its manager layer (3.0k lines + 0.6k env) is what we do not want. S: algorithms never change when the backend does; the toy stays as the regression oracle (stage-3 gate: the MuJoCo pendulum reproduces the toy ledger within noise).
- **Rejected:** adopting mjlab wholesale (managers return); building our own physics (no); Genesis/ManiSkill3 (contact fidelity / whole-body fit, per earlier review).
- **Cost / risk:** **unverified**: that `Simulation` + `Entity` + `Scene` compose cleanly outside the manager env for a wheeled base with our reset/DR logic (their tests suggest yes). mjlab needs NVIDIA driver 580+ (the RTX laptop has 595.112.07) and its API may change between releases (pin a commit). Writing reset, DR application and graph-capture-safe in-place updates by hand is our job; mjlab's `Simulation` docstring warns that replaced arrays need `create_graph()`.

### 4.6 Run artifact schema and CLI verbs
- **Decision:** every run folder has `config.json` (resolved, nested task/algo), `prediction.md`, `metrics.jsonl` (append-only; one row per eval step: step, wall t, train_s, env_steps, success per headline condition, algo stats), `results.json` (schema 1: name, status running/ok/failed, git sha + dirty, seed, device, prediction, train_s, env_steps, final, eval summary per condition, ckpt path, error + traceback if failed), `eval/ledger.json` (full tail ledger), `ckpt/`, `render/`. Verbs: `smoke`, `train`, `eval` (`--run` or `--expert`), `diff` (`--json`), `ls` (`--json`), `render`. Planned: `export`, seed groups, `watch`.
- **Why:** S: results.json written at start and rewritten at end means a crashed or killed run is still readable; every verb returns exit code != 0 on failure; JSON out means an agent never parses prose. R: autoresearch's results table and fixed budget; Agent-Driven RL paper: agents need scale-independent metrics and job monitoring. F: fast training only helps if iteration overhead is small.
- **Rejected:** W&B as the source of truth (needs network/account, not greppable); TensorBoard event files (binary); pickled results.
- **Cost / risk:** home-grown schema (needs the `schema` field and migration if it changes); metrics.jsonl has no plotting UI (W&B mirror is planned as an optional hook, JSONL stays canonical); `render` is a PNG trace, not video, until stage 3.

### 4.7 AGENTS.md and the debug loop
- **Decision:** a ~45-line AGENTS.md written for the **training-iteration loop**, not for contributing to the framework: venv rule, ground rules (no new layers), the 6-step debug loop, where each concern lives (grep targets), conventions from the playbook, an optional autoresearch-style overnight loop, known sharp edges.
- **Why:** R: the AGENTS.md files in mjlab (59 lines), mujoco_playground (131), rsl_rl (9) and Isaac Lab (42) all target contributors (uv run, formatting, commit style); none documents how to iterate on a policy. S: the first thing an agent does on this repo is read one file and then run `smoke`.
- **Rejected:** many skill files / per-tool rule files (spread-out context is what we are removing); documenting everything (length decay).
- **Cost / risk:** AGENTS.md rots unless a change that breaks it also edits it (rule in the file: if a rule is not used in the loop, delete it); it encodes our conventions, so a second human might disagree.

### 4.8 Playbook hooks live in the task file, mechanics in common
- **Decision:** staged action chain (request -> clip -> rate limit -> latency -> torque-speed envelope -> applied) is code in `WheeledPendulum.step` and returned as `info["stages"]`; `StageLog` (common) accumulates mean/max/saturation per stage; DR is **named sets** (`DRS["none"|"train"|"holdout"]`, calibration set planned) with each parameter a named per-episode field in `self.par`; the eval ledger reports p50/p95/worst, violation rate, saturation and the worst episode's sampled parameters; `--predict` is stored with the run (warning if absent); a fixed expert baseline run is produced by the same code and seeds.
- **Why:** the playbook's rules ("policy output is a request", "judge by tails", "DR as hypothesis", "identify, freeze, validate, randomize") are only followed if they are cheaper than skipping them. Here they are default outputs of `eval`.
- **Rejected:** a separate "safety/robustness" package (a shared layer again); logging only in W&B.
- **Cost / risk:** the chain parameters and thresholds are toy values (`V_RMSE_LIMIT` = 0.6 m/s was set from the expert's nominal p95, so "violation" means worse than the expert's tail, not a spec); the torque-speed envelope is a linear stand-in, not a calibrated whole-body robot actuator model (needs identification first); the supervisor, stale-action eval, stiction/backlash state and calibration set are **not built yet** (docs/playbook.md lists status).

### 4.9 Scaling to wheelbase and biped robots without becoming a manager framework again
- **Decision:** growth rules, enforced by review and tests: (1) new robot or task = new copy of a task file (`task_wheelbase.py`, `task_biped.py`) with its own sections; (2) shared code only after three tasks need it, capped by the common.py budget; (3) a robot's actuator/chain definition lives in the task file as a dataclass, mirrored for hardware by a `real` block (mujoco_playground's lesson: the real robot is the source of truth for joint order; sim depends on real); (4) the expert (WBC/MPC) sits behind the 3-method contract in its own `expert_*.py`; (5) no new directories for layers; subfolders only for assets (MJCF, meshes) and docs; (6) a task file passing ~800 lines splits into siblings, not packages; (7) robot-specific sensing limits (for example no joint torque sensing, wrist F/T only) are encoded in what the task exposes: the obs list contains no joint torque, the critic-only privileged block may hold sim torques, and the ledger tracks wrist-force terms.
- **Why:** this is where manager frameworks came from (each new robot adds a cfg subclass, then a registry, then a manager). The rules make the same temptation visible.
- **Rejected:** a "robot zoo" package with inheritance; a plugin system.
- **Cost / risk:** whole-body tasks (30+ DoF, terrain, contacts, curriculum) may not fit in 800 lines per file; if so we split by concern *inside one directory per task* (`tasks/wheelbase/{env,reward,dr}.py`) as the explicit, documented exception, still without managers. Decision point at stage 4 (open decision 3).

## 5. Playbook rules: where they live

See docs/playbook.md for the full mapping with status.

## 6. Run artifacts and CLI

See `AGENTS.md` and `rl.py` docstring. Example of the summary row an agent reads (from docs/results/2026-12-14_flatrl_wip-ppo-first/results.json): status ok, train_s 18.15, eval per condition {success, violation_rate, v_rmse_p95, peak_tau_p95, sat_frac_p95}.

## 7. Toy -> mjlab physics -> wheelbase / biped path

| Stage | Task file | Physics | Expert | Gate to advance |
|---|---|---|---|---|
| 1 (done) | task_wheeled_pendulum.py | torch equations | LQR | Parity with mbc2rl on shared conditions; tests green |
| 2 (v0.2) | task_wheeled_pendulum2.py (copy) | torch, harder (swing-up, sparse reward), stale-action, backlash/stiction state | MPC / swing-up + LQR | Init and DAgger effects measurable over 5 seeds |
| 3 | task_wheeled_pendulum_mj.py | MuJoCo Warp via mjlab Simulation/Entity/Scene (no managers); same MJCF pendulum | LQR on the MJCF linearization | Expert ledger within noise of the torch toy; spike answers "do Simulation/Entity compose without managers?" |
| 4 | task_wheelbase.py | mjlab physics, wheeled base + torso + arm, actuator model between request chain and sim | WBC/QP in the loop (residual slots) | Beats tuned admittance in the contact slot; ledger on holdout DR |
| 5 | task_wheelbase_loco_manip.py (copy) | + wrist F/T model, contact-rich tasks | WBC + task layer | Shadow-mode logs match on hardware |
| 6 | task_biped.py | terrain, pushes | MPC/WBC walking | Sim robustness, then hardware |

Tradeoffs of this path vs "just use mjlab managers now": slower to first whole-body task (we write reset/DR/observation code ourselves), faster to every iteration afterwards; if stage 3's spike fails, fall back to a thin adapter over mjlab's env that exposes the same VecEnv surface (still no manager configs in our task file).

## 8. Failure modes of this design (honest list)

1. Single-file tasks drift apart; mitigation: tests per task file, parity gates.
2. An agent "improves" `evaluate` together with a policy change and fools itself; mitigation: AGENTS.md rule, read-only conditions per branch, fixed eval seed.
3. Rate/envelope/threshold constants become folklore; mitigation: they are config fields, written into config.json per run, and the baseline is re-run when they change.
4. 250-line cap pushes helpers into task files; accepted.

## 9. mbc2rl: frozen, not deleted

mbc2rl v0.1 is **frozen** as the reference implementation and result source (tag `v0.1-final`, FROZEN.md pointing here, no new features). flatrl ports what is still needed (BC/DART/DAgger -> `algo_bc.py`, critic warm-up, sweeps, eval seed/reporting) and re-validates against mbc2rl's numbers (HISTORY.md) before mbc2rl is marked archived. Old mbc2rl experiment folders stay where they are (outside this repo). Nothing is deleted.

## 10. Does it make agent work faster? Measured (details in docs/measurements.md)

All timings are single runs on the author's RTX laptop (GPU idle at start), one editing agent's scripted edits, so read them as indicative, n = 1.

| Measure | mbc2rl (old layout) | flatrl (new) |
|---|---|---|
| Files edited to add a reward term | 2 (`wip.py` and `wip_fast.py` duplicate the reward) | 1 |
| Edit hunks / lines (`git diff`) for the reward term | 2 hunks, +2/-2 | 2 hunks, +2/-2 |
| Files edited to add a DR parameter (scale on wheel inertia) | 2 | 1 |
| Hunks / lines for the DR parameter | 9 hunks, +9/-9 | 5 hunks, +5/-5 |
| Lines in the files containing the env, reward, DR and eval | 402 lines in 3 files (`wip.py` 187, `wip_fast.py` 161, `evaluate.py` 54) | 266 lines in 1 file |
| Python files / lines that make up a train+eval run | 20 files / 1,185 lines (rlpipe + scripts) | 7 files / 888 lines (incl. CLI and tests; 842 when measured) |
| Smoke check | 8.2 s (`smoke.py`, expert only, no training); 5.0 s (`speed_bench --iters 3 --quick`, trains, no assertions) | 6.0-6.8 s, 6 assertions: expert, stage log, PPO and APG train+eval+ckpt+metrics, diff |
| Change -> comparable result (APG, 100 its, 4096 envs) | 51.4 s (train_dist only) / 82.3 s (with 6 conditions + 4 sweeps) | 52.5 s (6 conditions) / 57.0 s (8 conditions + tails + stage logs + ledger) |

Reading: structural counts improve (1 file instead of 2, about 45% fewer edit hunks for a DR parameter (9 to 5), no duplicated reward, one place to read). **Wall-clock per experiment does not improve**: it is GPU/eval-bound and flatrl is within noise of the old path. The new loop gives more per run (tails, stages, worst-episode parameters, a diff verb, a crash record) for the same time, and a 6 s correctness gate that the old layout lacked. We did not measure agent token use or error rate; that needs controlled agent trials, not scripted edits.

Dogfooding found one real bug: adding a DR parameter broke `priv_dim` (hard-coded `+10`) in the new layout at first; fixed (computed from `PAR_NAMES`) and covered by a test. The old layout's DR edit never touched the privileged observation at all, so it silently leaves the critic blind to the new parameter.

## 11. Open decisions

1. **Name:** flatrl (recommended) vs keeping a descriptive internal name. "flat" can read as "flat terrain" in locomotion.
2. **Repo location:** `robodreamer/flatrl` vs moving it into an organization later.
3. **Whole-body task file size:** accept the documented exception (a per-task directory with env/reward/dr files, no managers) if the stage-4 wheelbase task exceeds ~800 lines?
4. **mjlab dependency policy:** pin a commit and use `Simulation`/`Entity` directly (recommended), or wrap mjlab's env once behind the VecEnv surface?
5. **W&B:** optional mirror only (recommended) vs primary tracker; needs a W&B account and API key decision.
6. **Agent trials:** do we invest a day in a controlled comparison (same 5 tasks, agent on mbc2rl layout vs flatrl layout, count edits/tokens/failures)? It is the only way to substantiate the "agents are faster" claim beyond structure counts.
