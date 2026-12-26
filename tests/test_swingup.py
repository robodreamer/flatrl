import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import task_swingup as S


def test_hanging_start_and_wrapped_frame():
    cfg = S.condition_cfg(S.train_cfg(), {"obs.noise_scale": 0.0, "init.theta": 0.0, "init.thetadot": 0.0, "init.x": 0.0}, 4, 0)
    env = S.make_env(cfg, "cpu"); od = env.reset()
    assert torch.allclose(env.s[:, 1], torch.full((4,), math.pi))
    e = env.true_err(); assert torch.allclose(e[:, 1].abs(), torch.full((4,), math.pi), atol=1e-5)
    assert od["obs"].shape[1] == 6 * cfg.obs.hist


def test_reward_is_sparse_and_terms_sum():
    cfg = S.condition_cfg(S.train_cfg(), {"obs.noise_scale": 0.0}, 8, 0); env = S.make_env(cfg, "cpu"); env.reset()
    _, r, _, info = env.step(torch.zeros(8))
    total = sum(getattr(cfg.rew, k) * v for k, v in info["terms"].items())
    assert torch.allclose(total, r, atol=1e-5) and set(info["terms"]) >= {"up", "final", "act", "crash"}
    assert (info["up"] == 0).all()                       # hanging: no upright reward, the dense surrogate is only for APG


def test_crash_off_the_rail_is_a_violation():
    cfg = S.condition_cfg(S.train_cfg(), {"obs.noise_scale": 0.0}, 2, 0); env = S.make_env(cfg, "cpu"); env.reset()
    env.s[0, 0] = cfg.sim.track + 0.1
    _, _, done, info = env.step(torch.zeros(2))
    assert bool(info["fall"][0]) and bool(done[0]) and not bool(info["fall"][1])


def test_expert_swings_up_nominal():
    cfg = S.train_cfg(); cfg.num_envs = 64; ex = S.make_expert(cfg, "cpu")
    led = S.evaluate(lambda od, env: ex.act(env.expert_state(True)), cfg, S.CONDITIONS["nominal"], n=64, device="cpu")
    assert led["success"] >= 0.9 and "t_up" in led and "worst_episode" in led
