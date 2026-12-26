# History: mbc2rl v0.1 lineage and results (14 Dec 2026)

flatrl descends from **mbc2rl** (model-based controller -> RL policy), the first end-to-end toy pipeline. mbc2rl is frozen (tag `v0.1-final`); this file preserves its results so flatrl ports can be checked against them.

## Lineage
- `rl_pipeline` (first scratch location) -> moved into the workspace as `projects/mbc2rl` (commits `31ae346` "mbc2rl v0.1: expert interface, BC/DART/DAgger, PPO variants, fast PPO, APG, eval harness", `572aaee` "speed bench, summaries, plots" on the author's RTX laptop).
- Pipeline: LQR expert -> BC (naive / DART noise) -> DAgger (6 rounds) -> PPO fine-tune (safeguarded: critic warm-up, small initial std, BC term annealed to 0, adaptive KL; naive; residual-over-expert; from scratch). Asymmetric actor-critic, DR (mass, CoM, motor, friction, 0-2 steps latency, noise, pushes), 6 eval conditions + 4 sweeps.
- Task: planar wheeled inverted pendulum, 50 Hz control, velocity tracking. Eval success = no fall in 10 s, 2,048 episodes per condition.

## Toy results (seed 0 only; seeds 1 and 2 were stopped early; differences under ~0.03 are not evidence)

| Method | Nominal | Param shift | Latency 40 ms | Pushes 40-80 N | OOD init | Train dist | Cost, train dist |
|---|---|---|---|---|---|---|---|
| Expert (LQR) | 1.000 | 0.318 | 0.625 | 0.958 | 0.950 | 0.708 | 1.75 |
| BC naive | 1.000 | 0.271 | 0.587 | 0.947 | 0.947 | 0.683 | 1.68 |
| BC + DART noise | 1.000 | 0.284 | 0.568 | 0.959 | 0.944 | 0.680 | 1.65 |
| DAgger (6 rounds) | 1.000 | 0.289 | 0.590 | 0.958 | 0.943 | 0.695 | 1.67 |
| RL finetune, safeguards | 1.000 | 0.396 | 0.998 | 0.995 | 0.929 | 0.916 | 1.17 |
| RL finetune, naive | 1.000 | 0.520 | 1.000 | 0.999 | 0.915 | 0.978 | 1.25 |
| RL residual over LQR | 1.000 | 0.785 | 1.000 | 0.937 | 0.826 | 0.971 | 1.24 |
| RL from scratch | 1.000 | 0.588 | 1.000 | 1.000 | 0.774 | 0.971 | 1.35 |

Findings: distillation only copies the expert (DART/DAgger do not separate from naive BC on a smooth linear expert); RL buys robustness the expert lacks (latency, pushes) at the cost of OOD-init coverage; **the toy is too easy to show whether expert initialization matters** (scratch matched the fine-tunes); every policy and the expert are at 0.00 at 4 steps of latency (outside the 0-2 step training range).

## Speed benchmark (3 seeds per config, RTX laptop, training clock only, score = train distribution, 1,024 episodes)

| Config | s to 0.90 | s to 0.95 | Env steps to 0.90 (M) | M steps/s | Final success |
|---|---|---|---|---|---|
| PPO baseline (4,096 envs) | 12.7 +- 2.5 | 16.2 +- 4.3 | 7.8 | 0.63 | 0.932 +- 0.028 |
| Fast PPO (16,384 envs, CUDA graph, odd actor) | 29.3 +- 2.6 | 36.9 +- 6.8 | 18.2 | 0.63 | 0.958 +- 0.032 |
| APG, 1 s horizon, no critic | 4.2 +- 0.1 | 4.2 +- 0.1 | 3.1 | 0.77 | 0.948 +- 0.003 |
| APG + alive bonus | 5.0 +- 0.4 | 5.0 +- 0.4 | 3.5 | 0.74 | 0.967 +- 0.003 |
| PPO baseline from DAgger | 109.8 +- 31.8 | 188.0 +- 19.4 (2 of 3 seeds) | 55.8 | 0.55 | 0.879 +- 0.116 |
| Fast PPO from DAgger | 51.7 +- 3.3 | 64.3 +- 9.4 | 24.3 | 0.56 | 0.863 +- 0.185 |
| APG from DAgger | 0.55 +- 0.03 (first eval) | 0.55 +- 0.03 | 0.2 | 0.76 | 0.944 +- 0.012 |

- Targets are the **first** eval at or above the level, not sustained.
- CUDA-graph rollout and sync-free env gave **no throughput gain** (0.63 M steps/s with and without, same as the plain PPO baseline): on the toy the update step, not the rollout, dominates.
- Analytic policy gradients reach 0.90 about 3x faster than plain PPO and 7x faster than the fast PPO.

## Tail-risk findings carried into flatrl
- APG policies are **weaker in the tails**: parameter-shift success 0.36 vs 0.81 for fine-tuned PPO (mbc2rl speed-suite).
- **2 of 6 PPO fine-tunes collapsed late** (e.g. one fast-PPO fine-tune that had reached 0.99 ended at 0.60) -> v0.2: checkpoint selection and a lasting imitation anchor.
- Generalization beyond the DR latency range is uneven (0.00 to 1.00 at 3 steps of latency) and unexplained.

## flatrl first runs (single seed each; predictions written before the runs; outcomes below)

| Run (folder under the runs dir) | Prediction | Outcome |
|---|---|---|
| `2026-12-14_flatrl_wip-expert-baseline` | fixed LQR baseline | train_dist 0.685, holdout_dr 0.220, param_shift 0.320, latency_40ms 0.619 |
| `2026-12-14_flatrl_wip-apg-first` (300 its) | >= 0.85 train_dist in < 10 s as in mbc2rl; holdout worse than train; tails (p95 v_rmse) worse than PPO | **Right:** 0.938 at the first eval (6.8 s); holdout 0.417 vs train 0.951. **Wrong:** p95 v_rmse on train_dist was slightly *better* than PPO (0.691 vs 0.701) though success under shift was worse (param_shift 0.401 vs 0.710; holdout_dr 0.417 vs 0.599) |
| `2026-12-14_flatrl_wip-ppo-first` (300 its) | >= 0.85 within 300 its but needs > 30 s train time; holdout tails comparable to or better than APG | **Wrong on time:** train_s 18.2, 0.987 train_dist, first >= 0.90 at 9.3 s. **Right:** holdout_dr success 0.599 > 0.417 (single seed) |
| `2026-12-14_flatrl_wip-apg-cadence5-s0/s1` | parity with mbc2rl: first >= 0.90 near 4 s | 4.25 s and 4.45 s |

Small result files for these runs are in `docs/results/`; checkpoints are not stored in this repo.

## 0.1.2 pipeline runs with W&B (seed 0 only; predictions in each run's prediction.md; eval n=2,048, seed 123)

| Run | train_dist | holdout_dr | param_shift | latency_40ms | ood_init | first >= 0.90 train_dist (train_s) | train_s |
|---|---|---|---|---|---|---|---|
| expert (LQR) | 0.685 | 0.220 | 0.320 | 0.619 | 0.950 | - | - |
| bc-dart-dagger (3 DART + 6 DAgger rounds) | 0.689 | 0.208 | 0.316 | 0.624 | 0.947 | never | 5.6 |
| ppo scratch | 0.987 | 0.599 | 0.710 | 1.000 | 0.992 | 9.1 | 18.3 |
| ppo fine-tune from bc (warm-up 20, BC anchor, lr 3e-4) | 0.895 | 0.401 | 0.512 | 0.965 | 0.961 | 6.8 (peak 0.922, ended 0.896) | 18.9 |
| ppo residual over LQR | 0.912 | 0.511 | 0.656 | 0.988 | 0.719 | 1.9 (peak 0.949) | 18.9 |
| apg | 0.951 | 0.417 | 0.401 | 1.000 | 0.987 | 8.0 | 85.0 |

Prediction check: BC copies the expert (right). PPO scratch reproduced the first flatrl run exactly (same seed). Fine-tune: right that it is not better than scratch; it ended below its own peak (0.922 to 0.896), the late-drift pattern that motivates best-checkpoint selection. Residual: wrong on param_shift (0.656, not the best; scratch 0.710) and on train_dist (0.912, not 0.95-0.98); right that ood_init drops (0.719). APG: right on final success and weak holdout; first >= 0.90 came at 8 s, not 5-7 s. Single seed: none of these differences is evidence yet (v0.2 runs 5 seeds).

Scripted videos (same command and push sequence for every controller): push_latency (40 ms latency, 2x sensor noise): the expert falls at 4.5 s during the -0.6 m/s command reversal; ppo scratch, fine-tune and residual survive all 12 s. push_shift (param_shift values): the expert falls at 1.7 s after the first command step; all three PPO policies also fall, at 4.6-5.0 s.

## v0.2: 5 seeds on both tasks (W&B groups wp-v0.2, swingup-v0.2; eval n=2,048 per condition, seed 123, selected checkpoints)

All policies: 300 iterations (PPO, APG) or 3 DART + 6 DAgger rounds (BC), same budget on both tasks. Expert rows are a single deterministic eval (fixed baseline, same seeds). mean +- std over 5 seeds, (min) = worst seed. Full tables with violation rate, err p95 and saturation: `docs/results/v0.2/ls_*.txt`; per-seed selection: `docs/results/v0.2/collected.json`.

### Wheeled pendulum (balance + velocity tracking, dense reward)

| Variant | train_dist | holdout_dr | param_shift | latency_40ms | ood_init | pushes 40-80 N |
|---|---|---|---|---|---|---|
| expert (LQR) | 0.685 | 0.220 | 0.320 | 0.619 | 0.950 | 0.952 |
| BC + DART + DAgger | 0.685 +- 0.008 (0.670) | 0.207 +- 0.004 (0.201) | 0.318 +- 0.008 | 0.615 +- 0.017 | 0.947 +- 0.003 | 0.955 +- 0.002 |
| PPO scratch | 0.979 +- 0.016 (0.951) | 0.584 +- 0.102 (0.446) | 0.683 +- 0.122 (0.545) | 0.999 +- 0.001 | 0.987 +- 0.010 | 1.000 +- 0.000 |
| PPO fine-tune from BC | 0.942 +- 0.035 (0.895) | 0.512 +- 0.095 (0.401) | 0.629 +- 0.091 (0.512) | 0.991 +- 0.014 | 0.909 +- 0.054 | 0.978 +- 0.036 |
| PPO residual over LQR | 0.917 +- 0.044 (0.832) | 0.526 +- 0.043 (0.475) | 0.641 +- 0.090 (0.472) | 0.984 +- 0.021 | 0.738 +- 0.039 | 0.912 +- 0.147 (0.619) |
| APG | 0.951 +- 0.002 (0.949) | 0.426 +- 0.012 (0.413) | 0.415 +- 0.015 | 1.000 +- 0.000 | 0.987 +- 0.001 | 1.000 +- 0.000 |

Tails (mean over seeds, train_dist): v_rmse p95 0.69-0.72 m/s for every RL variant vs 1.06 for the expert and BC; saturation p95 0.000-0.021 vs 0.67 (expert) and 0.50 (BC). Violation rate on holdout_dr: expert 0.82, scratch 0.47, residual 0.50, fine-tune 0.52, APG 0.61.

### Swing-up (sparse, terminal-heavy reward; the harder task)

| Variant | train_dist | holdout_dr | nominal | param_shift | latency_40ms | ood_init | pushes 2-5 N |
|---|---|---|---|---|---|---|---|
| expert (pumping + LQR catch) | 0.498 | 0.343 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| BC + DART + DAgger | 0.515 +- 0.006 (0.503) | 0.345 +- 0.013 (0.329) | 0.994 +- 0.009 | 0.987 +- 0.011 | 0.000 | 0.993 +- 0.009 | 0.986 +- 0.013 |
| PPO scratch | 0.000 (all seeds) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| PPO fine-tune from BC | 0.591 +- 0.168 (0.328) | 0.317 +- 0.248 (0.010) | 0.730 +- 0.341 (0.086) | 0.439 +- 0.454 (0.000) | 0.868 +- 0.143 (0.594) | 0.872 +- 0.116 | 0.725 +- 0.201 |
| PPO residual over expert | 0.598 +- 0.190 (0.228) | 0.493 +- 0.225 (0.080) | 0.800 +- 0.400 (0.000) | 0.765 +- 0.384 (0.000) | 0.784 +- 0.331 (0.124) | 0.895 +- 0.209 | 0.807 +- 0.260 |
| APG (dense surrogate) | 0.000 (all seeds) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Reading: on this task **initialization decides everything**. From scratch, PPO never sees the upright reward (0.0 in 5 of 5 seeds, and 0.0 in a pilot with 5x the budget, 98 M steps); APG on the smooth surrogate also stays at 0.0. Starting from the expert (residual) or its distillation (fine-tune), RL fixes the expert's blind spot (latency_40ms 0.00 -> 0.78-0.87 mean) and lifts train_dist from 0.50 to about 0.60, but the seed spread is large: residual seed 0 lost the nominal swing-up entirely (0.00) while seeds 1-4 hold 1.00 nominal and 0.63-0.76 train_dist; fine-tune seeds 0 and 3 lose nominal and param_shift. Median-seed results beat the expert on train_dist, holdout (residual) and latency; worst-seed results are below it on almost everything. The robust choice on this toy is still "expert + RL residual with a supervisor", which is the v0.3 item.

### Checkpoint selection (late-window minimum on train_dist, holdout unseen)

| Group | holdout_dr, selected | holdout_dr, last | train_dist, selected | train_dist, last | seeds where selected != last |
|---|---|---|---|---|---|
| wp PPO scratch | 0.584 | 0.442 | 0.979 | 0.916 | 3 of 5 |
| wp PPO fine-tune | 0.512 | 0.477 | 0.942 | 0.941 | 1 of 5 |
| wp PPO residual | 0.526 | 0.478 | 0.917 | 0.904 | 5 of 5 |
| swing-up PPO fine-tune | 0.317 | 0.255 | 0.591 | 0.390 | 4 of 5 |
| swing-up PPO residual | 0.493 | 0.512 | 0.598 | 0.578 | 2 of 5 |

The holdout column is the honest test (selection never sees it): selection helped in 4 of 5 groups, most where late drift happens (wp scratch seed 2: last 0.168 -> selected 0.446; swing-up fine-tune seed 0: last train_dist 0.063 -> selected 0.473). The train_dist column is partly in-sample (the in-training eval uses the same eval seed) and overstates the gain. Swing-up residual seed 2 is the counter-example (selected 0.575 vs last 0.654 on holdout).

### Predictions (written before the runs in each prediction.md)

| Prediction | Outcome |
|---|---|
| wp expert reproduces phase 1 exactly | **Held** (deterministic) |
| wp BC within +-0.04 of the expert, seed std < 0.02 | **Held** (std 0.008 on train_dist) |
| wp PPO scratch >= 0.95 every seed; holdout 0.45-0.70 | **Held** on train_dist (min 0.951); **partly missed** on holdout (seeds at 0.446 and 0.751) |
| wp fine-tune 0.85-0.95, below scratch on holdout | **Held** (0.942; 0.512 vs 0.584), two seeds above 0.95 |
| wp residual 0.90-0.97, near-best param_shift, ood_init below the expert | **Mostly held** (0.641 vs best 0.683; ood 0.738 vs 0.950); seed 4 at 0.832 missed the range |
| wp APG 0.92-0.96, holdout 0.35-0.45, largest seed std on holdout | **Held** on levels; **missed** on spread: APG has the *smallest* seed std (0.012) |
| swing-up expert: nominal/shift/pushes/ood 1.0, train ~0.49, holdout ~0.31, latency 0 | **Held** (holdout 0.343) |
| swing-up BC within +-0.05 of the expert, latency 0 | **Held** |
| swing-up PPO scratch 0.0 in >= 4 of 5 seeds | **Held** (5 of 5) |
| swing-up fine-tune train 0.40-0.55, only variant with latency > 0.3, loses param_shift | **Missed** on level (0.591, range 0.33-0.79) and on "only" (residual also 0.784); **held** on param_shift loss (0.439 vs 1.0) |
| swing-up residual below the expert on train_dist and nominal | **Missed**: 4 of 5 seeds beat the expert on train_dist (mean 0.598); only seed 0 matched the pilot's collapse |
| swing-up APG 0.0 every seed | **Held** |

Videos (same scripted start, latency and push sequence for both lanes): `swingup_latency` and `swingup_shift` for residual seed 3 and fine-tune seed 1 side by side with the expert. In these single scripted episodes every controller swings up and holds, so they do not show the eval failure rate; the visible difference is effort: under latency the expert holds by chattering at the torque limit (applied +-1.00) while the policies hold with small torques (|a| < 0.2), matching the saturation tails (train_dist sat p95: expert 0.54, residual 0.57, fine-tune 0.25). Curves: `docs/results/v0.2/curves_*_5seeds.png` (the fine-tune mean falls after its peak, which is what checkpoint selection catches).

## Where things are
- Code: mbc2rl (frozen at tag `v0.1-final`, separate repository) and this repo (flatrl).
- Experiments (on the author's RTX laptop, not in this repo): `2026-12-14_mbc2rl_toy-v0.1-seed0` (results.json 488 KB, DAgger and RL checkpoints), `..._toy-v0.1-seed1-partial`, `..._seed2-partial`, `2026-12-14_mbc2rl_speed-bench` (per-run json with curves, driver.log, speed_summary.json, time_to_target.png), `2026-12-14_mbc2rl_speed-smoketest`. Only `speed_summary.json` is copied into this repo (`docs/results/mbc2rl-v0.1/`).
- Playbook lessons: see `docs/playbook.md`.
