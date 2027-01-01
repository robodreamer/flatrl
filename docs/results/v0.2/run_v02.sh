#!/usr/bin/env bash
# v0.2 driver: 5 seeds x {bc, ppo scratch, ppo fine-tune, ppo residual, apg} on both tasks + fixed-expert baselines, W&B groups wp-v0.2 / swingup-v0.2.
# Every run writes prediction.md first (--predict). Two task streams run in parallel on the one GPU.
set -uo pipefail
cd "${FLATRL_REPO:-.}"   # run from the repo root
export FLATRL_RUNS=${FLATRL_RUNS:-./runs} MUJOCO_GL=egl WANDB_SILENT=true
# W&B key: WANDB_API_KEY, wandb login, or FLATRL_WANDB_KEY_FILE pointing to a file outside the repo
E=$FLATRL_RUNS; D=2026-12-14_flatrl
FT="--set algo.critic_warmup=20 --set algo.bc_coef0=1.0 --set algo.bc_anneal=100 --set algo.lr=3e-4 --set algo.lr_max=3e-4 --set algo.init_log_std=-2.0"
stream_wp() {
  T=wheeled_pendulum; G=wp-v0.2; P=$D-wp02
  python rl.py eval --expert --task $T --name $P-expert --wandb --group $G --predict "Fixed LQR baseline, eval seed 123: train_dist 0.685, holdout_dr 0.220, param_shift 0.320, latency_40ms 0.619 (identical to phase 1: deterministic)."
  for s in 0 1 2 3 4; do
    python rl.py train --task $T --algo bc --seed $s --name $P-bc-s$s --wandb --group $G --predict "BC+DART+DAgger: within +-0.04 of the expert on every condition (train_dist 0.65-0.73, holdout 0.18-0.26); seed std < 0.02."
    python rl.py train --task $T --algo ppo --seed $s --name $P-ppo-scratch-s$s --wandb --group $G --predict "PPO scratch: train_dist >= 0.95 every seed, holdout_dr 0.45-0.7 (seed 0 phase 1: 0.599), seed std on holdout 0.03-0.1; beats the expert on every condition except ood_init (tie)."
    python rl.py train --task $T --algo ppo --seed $s --name $P-ppo-ft-s$s --wandb --group $G --set algo.init_from=$E/$P-bc-s$s/ckpt/last.pt $FT --predict "PPO fine-tune from same-seed BC: train_dist 0.85-0.95; below scratch on holdout (phase 1: 0.40 vs 0.60); late-window selection picks a checkpoint within 0.02 of the last unless it collapses late."
    python rl.py train --task $T --algo ppo --seed $s --name $P-ppo-residual-s$s --wandb --group $G --set algo.residual=true --predict "Residual over LQR: train_dist 0.9-0.97, best or near-best param_shift (~0.65), ood_init below the expert (phase 1: 0.72 vs 0.95) in most seeds."
    python rl.py train --task $T --algo apg --seed $s --name $P-apg-s$s --wandb --group $G --predict "APG: train_dist 0.92-0.96, holdout_dr 0.35-0.45, param_shift ~0.4, the largest seed std of the RL variants on holdout."
  done
}
stream_su() {
  T=swingup; G=swingup-v0.2; P=$D-su02
  python rl.py eval --expert --task $T --name $P-expert --wandb --group $G --predict "Fixed energy-pumping + LQR-catch expert: nominal 1.0, param_shift 1.0, pushes 1.0, ood_init 1.0, train_dist ~0.49, holdout_dr ~0.31, latency_40ms 0.0 (calibration runs)."
  for s in 0 1 2 3 4; do
    python rl.py train --task $T --algo bc --seed $s --name $P-bc-s$s --wandb --group $G --predict "BC+DART+DAgger: within +-0.05 of the expert on train_dist (pilot 0.52) and holdout (pilot 0.34), latency_40ms 0.0 like the expert."
    python rl.py train --task $T --algo ppo --seed $s --name $P-ppo-scratch-s$s --wandb --group $G --predict "PPO scratch at the shared 300-iteration budget: 0.0 success on every condition in >= 4 of 5 seeds (pilot: 0.0, and 0 with 5x budget); sparse upright reward is not found without pumping."
    python rl.py train --task $T --algo ppo --seed $s --name $P-ppo-ft-s$s --wandb --group $G --set algo.init_from=$E/$P-bc-s$s/ckpt/last.pt $FT --predict "PPO fine-tune from BC: train_dist 0.4-0.55 (pilot 0.47), the only variant with latency_40ms > 0.3 (pilot 0.59 vs expert 0.0), but loses param_shift (pilot 0.0 vs expert 1.0); seed std on train_dist > 0.05."
    python rl.py train --task $T --algo ppo --seed $s --name $P-ppo-residual-s$s --wandb --group $G --set algo.residual=true --predict "Residual over the swing-up expert: below the expert on train_dist (pilot 0.23 vs 0.49) and nominal (pilot 0.0); exploration noise on top of pumping breaks the swing-up timing."
    python rl.py train --task $T --algo apg --seed $s --name $P-apg-s$s --wandb --group $G --predict "APG on the dense surrogate: 0.0 success every seed (pilot 0.0); gradients through a 48-step horizon do not see the upright reward."
  done
}
echo "=== start $(date)"
stream_wp > $(dirname $0)/wp.log 2>&1 &
stream_su > $(dirname $0)/su.log 2>&1 &
wait
python rl.py ls --group --match wp02 > $(dirname $0)/ls_wp.txt 2>&1
python rl.py ls --group --match su02 > $(dirname $0)/ls_su.txt 2>&1
echo "=== done $(date)"
