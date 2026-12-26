# Measurements: old layout (mbc2rl) vs flatrl

Date 14 Dec 2026, RTX laptop (RTX PRO 5000 Blackwell Laptop, GPU 0% utilization at start), project venv (torch cu128). Scratch copies of the old and new layouts with a baseline git commit each, so `git diff --numstat` and `git diff -U0 | grep -c '^@@'` count real edits. Timings are wall clock of one run each (n = 1). Scripted edits, not an agent trial.

## Edit effort

**Task 1: add a reward term** `spd = -0.02 * xd^2` (penalize speed).
- old: `rlpipe/envs/wip.py` and `rlpipe/envs/wip_fast.py` each define the reward (the slow env and the differentiable env). 2 files, 2 hunks, +2/-2 lines.
- new: `task_wheeled_pendulum.py`: weight field in `Rew` + one term in `WheeledPendulum._reward`. 1 file, 2 hunks, +2/-2 lines. The term automatically appears in the ledger's per-term means and the total reward.

**Task 2: add a DR parameter** `iw` (wheel inertia scale 0.5-2.0 in training), with an eval pin.
- old: `wip.py` (config range, fix field, state tensor, sampling, `_accel`) and `wip_fast.py` (`par` width 4 to 5, pick list, unbind, `_accel`). 2 files, 9 hunks, +9/-9 lines. Smoke after edit: `speed_bench --iters 3 --quick` passes (5.1 s). Not done in old: adding it to the privileged observation (more edits, and old checkpoints would no longer load).
- new: `task_wheeled_pendulum.py`: `DR` field, `DRS["train"]` range, `PAR_NAMES`, `Fix` field, use in `_accel`. 1 file, 5 hunks, +5/-5 lines. The parameter is sampled per episode, pinned by `fix.iw`, in the critic's privileged observation, and in the worst-episode params of the ledger automatically.
- **Bug found by this exercise:** the first version of flatrl hard-coded `priv_dim = obs_dim + 10`, so adding a DR parameter broke smoke. Fixed (computed from `PAR_NAMES`) and a test added (`test_priv_dim_matches_obs_for_any_par_names`). After the fix: smoke PASS 6.8 s (8.1 s wall including interpreter start and imports), tests ok.

## Reading load
- Env + reward + DR + eval: old 402 lines over 3 files (`wip.py` 187, `wip_fast.py` 161, `evaluate.py` 54), plus `envs/base.py` (19) for the contract. New: `task_wheeled_pendulum.py` 266 lines, 1 file (contains the ledger and conditions as well).
- Everything for a train+eval run: old 20 python files / 1,185 lines (`rlpipe/` + `scripts/`); new 7 files / 888 lines (CLI 180, common 113, task 266, expert 58, PPO 100, APG 65, tests 64, plus 42-line AGENTS.md).
- For scale (counted, not edited): in mjlab the G1 velocity task is 11 files / 2,001 lines (`tasks/velocity/*`) over 3,595 lines of `managers/` + `envs/manager_based_rl_env.py`.

## Smoke / checks
| Check | Time | What it covers |
|---|---|---|
| old `scripts/smoke.py` | 8.2 s | expert only, 7 conditions at 2,048 envs, prints numbers, no assertions |
| old `speed_bench.py --cfg apg_scratch --iters 3 --quick` | 5.0 s | trains APG 3 iterations, scores train_dist only, writes json; no assertions |
| new `rl.py smoke` (3 runs) | 6.0 s, 6.8 s, 6.0 s in-process (about 8 s wall) | expert success >= 0.95 on nominal, 5 action-chain stages logged, PPO and APG each: train 3 its, results.json status ok, holdout_dr in eval, ckpt exists, metrics rows; diff of the two runs |
| new `pytest -q` | about 2-6 s | 8 unit tests incl. action-chain bounds and rate limit, envelope, DR sets, priv_dim, reward-sum, expert parity, common.py budget |
First version of the new smoke took 24-36 s (full 500-step episodes and 8 conditions per eval); shortened episodes in smoke to 2 s and reduced conditions. The edit time to get there is not included above.

## Change -> comparable result (APG from scratch, 100 iterations, 4,096 envs, after the reward edit)
- old: `speed_bench.py --cfg apg_scratch --iters 100`: 51.4 s (curve on train_dist only). With `--suite` (6 conditions at 2,048 + 4 sweeps at 1,024): 82.3 s.
- new: `rl.py train --algo apg --set algo.iters=100`: 57.0 s with 8 conditions at 2,048, tail ledger, stage logs, ckpt, results.json; 52.5 s with the 6 conditions shared with the old suite.
- Conclusion: **no wall-clock gain**; the run is GPU- and eval-bound. The gain is in what comes out (tails, stages, worst episode params, `diff`) and in the 1-file edit.

## Parity of the port (so numbers are comparable)
- LQR expert, 2,048 episodes, seed differs between codebases (new eval seed 123 uses a private generator): success nominal 1.000 / 1.000, param_shift 0.320 / 0.318, latency_40ms 0.619 / 0.625, pushes_40_80N 0.952 / 0.958, ood_init 0.950 / 0.950, train_dist 0.685 / 0.708 (new / old). Largest gap 0.023 on train_dist (about 2 standard errors; the latency sampling and RNG stream differ).
- APG scratch, first eval at or above 0.90 on train_dist: 4.25 s (3.15 M steps) seed 0, 4.45 s (3.15 M) seed 1 vs mbc2rl 4.2 +- 0.1 s (3.1 M); throughput 0.73 / 0.72 M steps/s vs 0.77 M. Evaluated every 5 iterations on 1,024 episodes.
- PPO (new, from scratch, 4,096 x 16 steps, 300 its): first eval >= 0.90 at 9.3 s (eval every 25 its, so coarse), final 0.987, 1.08 M steps/s. Not a like-for-like of mbc2rl's PPO baseline (12.7 +- 2.5 s to 0.90).

## What was not measured
Agent token use, number of tool calls, error rate, time-to-first-correct-edit for an LLM agent in each layout. Those need a controlled agent trial (open decision 6 in design.md).
