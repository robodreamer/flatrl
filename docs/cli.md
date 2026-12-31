# CLI reference

Generated from `rl.build_parser()` / argparse. Re-generate or re-check this page after changing CLI flags.

## `python rl.py -h`

```
usage: rl.py [-h] {smoke,train,eval,diff,ls,render,plot,export} ...

flatrl CLI: the single entry point for humans and agents.

  python rl.py smoke                                              # ~13-15 s CPU end-to-end check; run after every edit
  python rl.py train --task wheeled_pendulum --algo ppo --tag try1 --predict "what I expect and why" [--set task.rew.vel=2 --set algo.lr=3e-4]
  python rl.py eval  --run RUN | --expert                         # tail ledger over all conditions, same seeds for everyone
  python rl.py diff  RUN_A RUN_B [--json]                         # config diff + metrics on shared axes
  python rl.py ls    [--root DIR] [--json] [--group] [--match S]  # table of runs; --group: mean+-std / min over seeds (names ending -s<seed>)
  python rl.py train ... --seeds 0,1,2,3,4                         # one run per seed, tag suffixed -s<seed>
  python rl.py render --run RUN [--cond nominal]                  # rollout trace PNG (+ trace.json)
  python rl.py render --run RUN --video [--scenario push_latency] [--ckpt last|all|it_0100] [--with RUN2] [--wandb]   # MuJoCo EGL mp4(s)
  python rl.py plot RUN [RUN...] --out curves.png [--x train_s]  # learning curves from metrics.jsonl (expert runs = dashed baselines)
  python rl.py export --web DIR --runs label=RUN[,label=RUN...]   # ONNX policies + MJCF + static browser viewer (export_web/)
  add --wandb to train/eval/render to mirror metrics, ledger and videos to W&B (project flatrl; local files stay canonical)
Every verb prints a short human summary; --json (where offered) prints machine-readable output. Exit code != 0 on failure.

positional arguments:
  {smoke,train,eval,diff,ls,render,plot,export}

options:
  -h, --help            show this help message and exit
```

## `python rl.py smoke -h`

```
usage: rl.py smoke [-h]
                   [--task {franka_lift,franka_bottle,franka_cup_pyramid,franka_cable_insertion,franka_cable_insertion_v2}]

options:
  -h, --help            show this help message and exit
  --task {franka_lift,franka_bottle,franka_cup_pyramid,franka_cable_insertion,franka_cable_insertion_v2}
```

## `python rl.py train -h`

```
usage: rl.py train [-h]
                   [--task {wheeled_pendulum,swingup,g1_velocity,g1_velocity_nabla,franka_reach,franka_lift,franka_bottle,franka_cup_pyramid,franka_cable_insertion,franka_cable_insertion_v2,wip}]
                   [--algo {ppo,apg,bc,nablapo}] [--tag TAG] [--seed SEED]
                   [--set SET] [--predict PREDICT] [--root ROOT] [--name NAME]
                   [--eval-n EVAL_N] [--eval-conds EVAL_CONDS] [--wandb]
                   [--group GROUP] [--seeds SEEDS] [--no-progress]
                   [--holdout-selected-only]

options:
  -h, --help            show this help message and exit
  --task {wheeled_pendulum,swingup,g1_velocity,g1_velocity_nabla,franka_reach,franka_lift,franka_bottle,franka_cup_pyramid,franka_cable_insertion,franka_cable_insertion_v2,wip}
                        task name; wip is the old name of wheeled_pendulum,
                        kept as an alias
  --algo {ppo,apg,bc,nablapo}
  --tag TAG
  --seed SEED
  --set SET
  --predict PREDICT
  --root ROOT
  --name NAME
  --eval-n EVAL_N
  --eval-conds EVAL_CONDS
  --wandb
  --group GROUP
  --seeds SEEDS         comma list: one run per seed, tag suffixed -s<seed>
  --no-progress         disable G1 checkpoint progress rendering for this run
  --holdout-selected-only
                        omit holdout from the extra last-checkpoint ledger
```

## `python rl.py eval -h`

```
usage: rl.py eval [-h] [--run RUN] [--expert]
                  [--task {wheeled_pendulum,swingup,g1_velocity,g1_velocity_nabla,franka_reach,franka_lift,franka_bottle,franka_cup_pyramid,franka_cable_insertion,franka_cable_insertion_v2,wip}]
                  [--n N] [--conds CONDS] [--root ROOT] [--name NAME]
                  [--predict PREDICT] [--wandb] [--group GROUP]
                  [--no-progress]

options:
  -h, --help            show this help message and exit
  --run RUN
  --expert
  --task {wheeled_pendulum,swingup,g1_velocity,g1_velocity_nabla,franka_reach,franka_lift,franka_bottle,franka_cup_pyramid,franka_cable_insertion,franka_cable_insertion_v2,wip}
                        task name; wip is the old name of wheeled_pendulum,
                        kept as an alias
  --n N
  --conds CONDS
  --root ROOT
  --name NAME
  --predict PREDICT
  --wandb
  --group GROUP
  --no-progress         skip G1 NablaPO checkpoint progress rendering for this
                        evaluation
```

## `python rl.py diff -h`

```
usage: rl.py diff [-h] [--json] a b

positional arguments:
  a
  b

options:
  -h, --help  show this help message and exit
  --json
```

## `python rl.py ls -h`

```
usage: rl.py ls [-h] [--root ROOT] [--json] [--group] [--match MATCH]

options:
  -h, --help     show this help message and exit
  --root ROOT
  --json
  --group
  --match MATCH
```

## `python rl.py render -h`

```
usage: rl.py render [-h] --run RUN [--cond COND] [--seed SEED] [--video]
                    [--scenario SCENARIO] [--ckpt CKPT] [--with WITH_RUN]
                    [--wandb]

options:
  -h, --help           show this help message and exit
  --run RUN
  --cond COND
  --seed SEED
  --video
  --scenario SCENARIO
  --ckpt CKPT
  --with WITH_RUN
  --wandb
```

## `python rl.py plot -h`

```
usage: rl.py plot [-h] --out OUT [--x X] [--title TITLE] [--metrics METRICS]
                  runs [runs ...]

positional arguments:
  runs

options:
  -h, --help         show this help message and exit
  --out OUT
  --x X
  --title TITLE
  --metrics METRICS  3 comma-separated eval metrics
```

## `python rl.py export -h`

```
usage: rl.py export [-h] --web WEB --runs RUNS

options:
  -h, --help   show this help message and exit
  --web WEB
  --runs RUNS
```

