# Adding a task

A task is one file, `task_<name>.py`. Copy the nearest existing task. Do not subclass a shared env base, and do not add a registry beyond the `TASKS` dict in `rl.py`.

## 1. Copy the nearest task

| If the new task is... | Copy |
|---|---|
| another toy / CPU env | `task_wheeled_pendulum.py` or `task_swingup.py` |
| another G1 GPU env | `task_g1_velocity.py` |
| another Franka GPU env | `task_franka_reach.py` or the closest manipulation task |

Keep config dataclasses at the top of the file. Override from the CLI with `--set task.field=value`.

## 2. Keep the VecEnv contract

Algorithms expect:

- `num_envs`, `obs_dim`, `priv_dim`, `act_dim`, `device`
- `reset()`, `step(action)`, `obs()`, `expert_state(...)`, `detach()`
- `info` keys used by the ledger: at least `fall` / `timeout` / `stages` / `terms` as the copied task uses them

Actor observations stay deployable (noisy, delayed). Privileged observations are critic-only. Compute `priv_dim`; do not hard-code it.

## 3. Reward, DR, eval

- Add a reward term as one `Rew` field plus one line in `_reward`.
- Add a DR parameter as a `DR` field, train/holdout ranges, `PAR_NAMES`, and a use in the physics.
- Keep train and holdout sets separate. Holdout is never trained on.
- Set `ERR_KEY` and `CONDITIONS`. Eval seed stays 123 so every controller sees the same episodes.
- Provide `train_cfg()`, `make_env()`, `make_expert()`, and `evaluate()`.

## 4. Register and smoke

1. Import the module in `rl.py` and add one line to `TASKS`.
2. If the task has a GPU preflight, `python rl.py smoke --task <name>` can call it.
3. Add a focused test file under `tests/`.
4. Run `python rl.py smoke` and `pytest -q`.

## 5. Optional pieces

- Expert: `expert_<name>.py` with `act(z)` and optional `cost` / `value`.
- Viewer / video: only if the task implements the VIEW section (`mjcf`, `SCENARIOS`, `script`). Changing toy-task physics also means updating `export_web/sim.js` and checking parity.
- GPU assets: document any new env var the same way `FLATRL_G1_XML` and `FLATRL_PANDA_XML` are documented.

Defaults change only with a ledger comparison against the fixed expert baseline and a CHANGELOG note.
