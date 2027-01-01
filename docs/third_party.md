# Third-party notes

flatrl is Apache-2.0. Some task files adapt or compare against public third-party work. This page records those notes; it is not a full dependency license inventory.

## Adapted or referenced code

| Source | Where | License / note |
|---|---|---|
| XSoMa terrain and scene construction | `task_g1_velocity.py` | MIT. The copyright notice is reproduced at the top of that file. The G1 task math is implemented independently for comparison. |
| Holosoma / XSoMa task math references | `task_g1_velocity.py` header | Cited as the public reference commits used when the task was written. |
| [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | G1 and Franka MJCF assets, not vendored | Download separately and point `FLATRL_G1_XML` / `FLATRL_PANDA_XML` at the files. Follow Menagerie's per-model licenses. |

## Influences, not vendored

- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [mjlab](https://github.com/mujocolab/mjlab)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)

Python package dependencies keep their own licenses. See `pyproject.toml` for the install extras.
