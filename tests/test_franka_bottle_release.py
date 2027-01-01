from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import task_franka_bottle as bottle


def test_ddeb69c_bottle_eval_constants():
    assert bottle.DR == {
        "mass": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
        "damping": ((.75, 1.25), ((.50, .72), (1.28, 1.65))),
        "friction": ((.75, 1.25), ((.45, .72), (1.28, 1.75))),
        "gain": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
        "object_mass": ((.75, 1.30), ((.45, .70), (1.35, 1.90))),
        "object_friction": ((.78, 1.22), ((.45, .72), (1.28, 1.65))),
        "object_size": ((.92, 1.08), ((.83, .90), (1.10, 1.17))),
    }
    assert bottle.NOISE == {"none": (0., 0.), "train": (.001, .004), "holdout": (.006, .012)}
    assert bottle.DELAYS == {"none": (0, 1), "train": (0, 2), "holdout": (2, 4)}
    assert bottle.CONDITIONS == {"nominal": "none", "train_dr": "train", "holdout_dr": "holdout"}
    assert bottle.TRAIN_EVAL_ONLY and bottle.TRAIN_CONDITION == "train_dr"
    assert bottle.Cfg().strong_push
    assert (bottle.Cfg().eval_train_n, bottle.DEFAULT_EVAL_N) == (240, 240)
    for evaluator in (bottle.evaluate, bottle.eval_suite):
        defaults = signature(evaluator).parameters
        assert (defaults["n"].default, defaults["seed"].default) == (240, 123)
    assert (bottle.Sim().dt, bottle.Sim().decimation, bottle.Sim().steps) == (.0025, 10, 300)
    assert (bottle.SETTLE_S, bottle.TILT_LIMIT) == (.50, np.deg2rad(10.))
    assert (bottle.SETTLE_LINEAR_SPEED, bottle.SETTLE_ANGULAR_SPEED) == (.025, .25)
    assert (bottle.OBJECT_PUSH_START_S, bottle.OBJECT_PUSH_STEPS, bottle.RELEASE_S) == (2.45, 4, 5.70)
    assert bottle.OBJECT_PUSH_FORCE == (1.5, 3.)
    assert bottle.OBJECT_PUSH_DIRECTION == (-np.pi, np.pi)
    assert (bottle.JOINT_PUSH_PROBABILITY, bottle.JOINT_PUSH_AMPLITUDE) == (.04, (4., 1.5))


def test_release_guard_latches_and_requires_consecutive_clear_steps():
    axis = torch.tensor([[0., 0., .95], [0., 0., 1.], [0., 0., 1.], [0., 0., 1.]])
    env = SimpleNamespace(
        cfg=bottle.Cfg(), bottle_axis=lambda: axis,
        qvel=torch.zeros((4, 15)), qpos=torch.full((4, 16), .03),
        holding=torch.tensor([True, True, True, False]), grip_contact=torch.ones(4, dtype=torch.bool),
        grip_latched=torch.zeros(4, dtype=torch.bool), grip_clear=torch.zeros(4, dtype=torch.long), grip_clear_steps=3,
    )
    env.qvel[2, 12] = 1.60
    env.qvel[3, 9] = .30
    torch.testing.assert_close(bottle.PandaBottle.release_limit(env), torch.tensor([.5, 1., .5, 1.]))
    env.holding[0] = False  # one remaining finger contact
    axis[0, 2] = 1.
    env.qvel[2, 12] = 0.
    assert bottle.PandaBottle.release_limit(env)[0] < 1.
    axis[0, 2] = np.cos(np.deg2rad(12.))  # below the engage threshold, above the clear threshold
    assert bottle.PandaBottle.release_limit(env)[0] < 1.
    axis[0, 2] = 1.
    env.grip_contact[2] = False
    for _ in range(2):
        limit = bottle.PandaBottle.release_limit(env)
        assert limit[0] < 1. and limit[2] == 1.
    torch.testing.assert_close(bottle.PandaBottle.release_limit(env), torch.ones(4))


def test_guard_and_shaping_are_opt_in():
    cfg = bottle.Cfg()
    assert not cfg.release_guard.enabled
    assert not cfg.release_guard.expert_ablation
    assert cfg.settle_bonus_per_s == 0.


@pytest.fixture
def env():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("mujoco_warp")
    cfg = bottle.Cfg(num_envs=2, dr="none")
    if not Path(cfg.xml_path).is_file():
        pytest.skip("requires FLATRL_PANDA_XML")
    cfg.release_guard.enabled = True
    return bottle.make_env(cfg, "cuda")


def test_guard_projects_new_and_queued_opening_and_logs_commands(env):
    env.holding.fill_(True)
    env.grip_contact.fill_(True)
    env.qpos[:, 7:9] = .03
    env.t.fill_(round(bottle.RELEASE_S / env.ctrl_dt) + 1)
    env.params["delay"][0] = 1
    env.actions[0, 0, 7] = .9  # an opening already in the delay line
    env.actions[1, 0, 7] = -.9  # maintain the squeeze on a newly vetoed request
    action = torch.zeros((2, 8), device=env.device)
    action[:, 7] = 1.
    _, _, _, info = env.step_residual(action)
    grip = info["action_metrics"]
    torch.testing.assert_close(grip["gripper_requested"], torch.ones_like(action[:, 7]))
    torch.testing.assert_close(grip["gripper_filtered"], env.tensor([.5, -.9]))
    torch.testing.assert_close(grip["gripper_applied"], env.tensor([.5, -.9]))
    torch.testing.assert_close(grip["gripper_applied"], env.ctrl[:, 7] / 127.5 - 1.)
    assert grip["gripper_guard_active_rate"].all()
    assert (env.grip_release_delay == 1).all()
    assert not env.grip_release_started.any()


def test_settle_shaping_runs_only_in_residual_training(env, monkeypatch):
    bottle_height = bottle.TABLE_Z + bottle.HALF_LENGTH
    env.qpos[:, 9:16] = env.tensor([.45, 0., bottle_height, 1., 0., 0., 0.])
    env.qvel.zero_()
    env.t.fill_(round(bottle.RELEASE_S / env.ctrl_dt) + 1)
    contact = torch.zeros_like(env.holding)
    monkeypatch.setattr(env, "physics", env.row_samples.zero_)
    monkeypatch.setattr(env, "contacts", lambda: (contact, contact, ~contact))
    action = torch.zeros((2, 8), device=env.device)
    _, reward, _, info = env.step_residual(action)
    assert set(info["terms"]) == {"success"}
    assert (reward == 0.).all()
    env.cfg.settle_bonus_per_s = .05
    _, reward, _, info = env.step_residual(action)
    torch.testing.assert_close(reward, torch.full_like(reward, .05 * env.ctrl_dt))
    assert "settle_progress" in info["terms"]
    _, _, _, info = env.step(action)
    assert set(info["terms"]) == {"success"}
    assert "action_metrics" not in info
    env.evaluation = True
    _, _, _, info = env.step_residual(action)
    assert set(info["terms"]) == {"success"}
