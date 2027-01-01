# Playbook rules applied in flatrl

These are the robustness and evaluation rules encoded in the task files, CLI, and ledger. Status as of v0.1.0, 14 Dec 2026; later tasks reuse the same hooks.

| Rule | Where in flatrl | Status |
|---|---|---|
| **Policy output is a request**: bound, rate-limit, project, log request/filtered/applied/delivered separately | `WheeledPendulum.step` chain: request -> clipped -> filtered (rate limit `act.rate_limit`) -> delivered (latency buffer) -> applied (torque-speed envelope `act.w_free`); `info["stages"]`; `StageLog` in common; per-stage mean_abs, max_abs, sat_frac in the ledger | **Implemented**; rate limit and envelope default **off** for parity with the internal prototype; envelope is a linear stand-in (condition `torque_speed`), not a calibrated whole-body robot actuator model |
| **Judge by component metrics and tails** (p95, worst, violation rate, saturation) | ledger per condition: success, violation_rate, p50/p95/worst of v_rmse, peak_tau, sat_frac, act_step_max, cost, tau_abs; per-term reward means; worst episode's sampled params | **Implemented**; `V_RMSE_LIMIT` = 0.6 m/s is a hypothesis taken from the expert's nominal p95 |
| **DR is a hypothesis; named, separately randomized state** | `DR` dataclass, `DRS` (none/train/holdout), `self.par[name]` per episode, latency separate; worst-episode params in ledger | **Implemented** for mass, CoM, motor, friction, latency; **not yet**: stiction, backlash, compliance, speed-dependent torque as separate states; width-sweep ledger (one-at-a-time) |
| **Identify on calibration data, freeze, validate on holdout, then randomize** | `holdout` DR set exists and is never trained on (`holdout_dr` condition, headline in `metrics.jsonl`) | **Partial**: holdout yes; calibration set + identification step not built (needs real robot data) |
| **Predict before running** | `train --predict` stored in prediction.md and results.json, warning if missing, shown by `ls`/`diff` | **Implemented**; not enforced (warning only); outcomes are compared by hand in docs |
| **Compare against a fixed baseline on shared axes** | `rl.py eval --expert` writes the baseline run with the same conditions and fixed seed 123 for every controller; `diff` prints B-A per condition | **Implemented** |
| **Never promote toy results to hyperparameter defaults** | AGENTS.md rule + CHANGELOG requirement; defaults here come from the internal prototype and are not tuned | **Convention** |
| **Fallback and hand-back hysteresis, minimum hold, settle window, authority ramp, state alignment** | opt-in `supervisor.py` (off by default) | **Partial**: the helper exists; swing-up residual seeds still need a measured comparison |
| **Stale-action watchdog eval** (hold-last vs watchdog+ramp vs fresh) | planned condition set + metrics (max action age, fallback fraction, wrong-way-stale) in the task file | **Not built** |
| **Action age is state; Kp*Ka sets exploration torque scale** | latency buffer is state (`abuf`); exploration scale via `init_log_std` and tau_max, not yet reported as saturation-at-init | **Partial**: saturation is reported at eval, not at init |
| Signal path documented (noise vs lag) | `_frame` comment + `NOISE_STD`; no filters yet | **Partial** |
| Don't judge by return alone | PPO/APG log success per condition; reward terms reported separately | **Implemented** |
| Gate on named constraints | violation_rate and sat_frac are the gates; checkpoint selection uses a late-window minimum on train_dist | **Implemented** for selection; no automated promote/reject yet |
| Some whole-body robots have no joint torque sensing (wrist F/T only) | obs list contains no joint torque; sim torque may appear only in critic-privileged obs | **Convention** |
