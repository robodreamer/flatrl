"""Scene, batched manipulation, and expert regression tests for the cup pyramid."""

from pathlib import Path

import numpy as np
import pytest
import torch

import task_franka_cup_pyramid as pyramid


@pytest.fixture
def scene():
    mj = pytest.importorskip("mujoco")
    cfg = pyramid.Cfg(num_envs=8, seed=123)
    if not Path(cfg.xml_path).is_file():
        pytest.skip("requires FLATRL_PANDA_XML pointing to Menagerie panda.xml")
    return mj, cfg


@pytest.fixture
def gpu_cfg(scene):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA for MuJoCo Warp")
    pytest.importorskip("mujoco_warp")
    return scene[1]


def test_make_spec(scene):
    mj, cfg = scene
    spec = pyramid.make_spec(cfg)
    assert spec.site("tcp") is not None
    assert spec.site("pyramid_target") is not None
    np.testing.assert_allclose(spec.geom("table").size, [.28, .28, .035])
    np.testing.assert_allclose(spec.geom("table").pos, [.50, 0., pyramid.TABLE_Z - .035])
    for i, color in enumerate(pyramid.CUP_COLORS):
        name = f"cup{i}"
        assert spec.joint(f"{name}_joint").type == mj.mjtJoint.mjJNT_FREE
        geom = spec.geom(name)
        assert geom.type == mj.mjtGeom.mjGEOM_CYLINDER
        assert geom.condim == 4
        np.testing.assert_allclose(geom.size[:2], [pyramid.RADIUS, pyramid.HALF_LENGTH])
        np.testing.assert_allclose(geom.rgba, color)
        np.testing.assert_allclose(geom.friction, [.90, .012, .0001])
        assert spec.site(f"{name}_rim").pos[2] > pyramid.HALF_LENGTH


def test_make_model(scene):
    mj, cfg = scene
    model = pyramid.make_model(cfg)
    assert model.nu == 8
    assert model.opt.timestep == cfg.sim.dt
    assert model.opt.iterations == 24
    assert model.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert (model.body_gravcomp[1:-3] == 1.).all()
    assert (model.body_gravcomp[-3:] == 0.).all()
    np.testing.assert_allclose(model.body_mass[-3:], pyramid.NOMINAL_MASS)
    np.testing.assert_allclose(model.actuator_gainprm[:7, 0], pyramid.KP)
    np.testing.assert_allclose(model.actuator_biasprm[:7, 2], -np.asarray(pyramid.KD))
    np.testing.assert_allclose(model.dof_frictionloss[:7], .08)
    for name in ("left_finger", "right_finger"):
        np.testing.assert_allclose(model.geom_friction[model.geom_bodyid == model.body(name).id, 0], .95)


def test_reset_step_and_observations(gpu_cfg):
    gpu_cfg.dr = "none"
    env = pyramid.make_env(gpu_cfg, "cuda")
    od = env.reset()
    start = env.cup_pose.clone()
    pose = env.cup_pose[..., :3]
    assert ((pose[..., 0] >= .37) & (pose[..., 0] <= .57)).all()
    assert (pose[..., 1].abs() <= .20).all()
    torch.testing.assert_close(pose[..., 2], torch.full_like(pose[..., 2], pyramid.TABLE_Z + pyramid.HALF_LENGTH))
    assert ((pose[:, [0, 0, 1], :2] - pose[:, [1, 2, 2], :2]).norm(dim=-1) >= .105).all()
    assert env.obs_dim == 2 * pyramid.FRAME_DIM == 100
    assert env.priv_dim == 18 + 3 * (7 + 6) + 5 + sum(p.shape[-1] for p in env.params.values())
    assert od["priv"].shape == (env.num_envs, env.priv_dim)
    assert od["obs"].shape == (env.num_envs, env.obs_dim)
    torch.testing.assert_close(od["obs"][:, :50], od["obs"][:, 50:])
    frame = od["obs"][:, :50]
    relative = frame[:, 18:45].reshape(-1, 3, 9)
    torch.testing.assert_close(relative[..., :3], pose - env.pos[:, None])
    torch.testing.assert_close(relative[..., 3:6], pose - env.slots)
    torch.testing.assert_close(od["priv"][:, 18:39], env.cup_pose.flatten(1))
    assert (frame[:, 45] == 1.).all()
    expert = pyramid.make_expert(gpu_cfg, "cuda")
    action = expert.act(env.expert_state(measured=True))
    assert action.shape == (env.num_envs, env.action_dim) and action.abs().amax() <= 1.
    next_od, reward, done, info = env.step(action)
    assert torch.isfinite(next_od["obs"]).all() and torch.isfinite(next_od["priv"]).all()
    assert torch.isfinite(reward).all()
    assert not done.any() and not info["diverged"].any()
    assert set(info["stages"]) == {"request", "clipped", "filtered", "delivered", "applied"}
    torch.testing.assert_close(next_od["obs"][:, 50:], frame)
    env.reset()
    assert not torch.equal(start, env.cup_pose)


@pytest.mark.parametrize("dr", ["train", "holdout"])
def test_refresh_subtree_mass(gpu_cfg, dr):
    import mujoco as mj

    gpu_cfg.dr = dr
    env = pyramid.make_env(gpu_cfg, "cuda")
    masses = env.wp.to_torch(env.wm.body_mass).cpu().numpy()
    actual = env.wp.to_torch(env.wm.body_subtreemass).cpu().numpy()
    assert np.ptp(masses[:, env.cup_bodies[0]]) > 0
    data = mj.MjData(env.m)
    for world in (0, 3, 7):
        env.m.body_mass[:] = masses[world]
        mj.mj_setConst(env.m, data)
        np.testing.assert_allclose(actual[world], env.m.body_subtreemass, rtol=2e-6, atol=1e-7)
    with env.scope():
        env.mw.forward(env.wm, env.wd)
    subtree_com = env.wp.to_torch(env.wd.subtree_com)[:, env.cup_bodies]
    body_com = env.wp.to_torch(env.wd.xipos)[:, env.cup_bodies]
    torch.testing.assert_close(subtree_com, body_com, rtol=0, atol=2e-7)


def test_pyramid_is_permutation_invariant(gpu_cfg):
    gpu_cfg.dr = "none"
    env = pyramid.make_env(gpu_cfg, "cuda")
    env.cup_pose[..., :3] = env.slots[[2, 0, 1]]
    env.cup_vel.zero_()
    assert env.pyramid()[0].all()
    assert env.pyramid()[1].max() < 1e-7
    env.cup_vel[:, 0, 5] = pyramid.SETTLE_ANGULAR_SPEED + .01
    assert not env.pyramid()[0].any()


def test_expert_reapproaches_after_grasp_loss(gpu_cfg):
    gpu_cfg.dr = "none"
    env = pyramid.make_env(gpu_cfg, "cuda")
    env.phase.fill_(pyramid.Phase.TRANSIT)
    env.phase_ticks.fill_(5)
    # The open jaw reading and unlifted cup indicate a dropped grasp.
    env.advance_expert(env.measured, torch.zeros_like(env.t, dtype=torch.bool))
    assert (env.phase == pyramid.Phase.APPROACH_ABOVE).all()
    assert (env.phase_ticks == 0).all()
    assert (env.expert_state(True)[-1] == 1.).all()


def test_expert_rollout(gpu_cfg):
    expert = pyramid.make_expert(gpu_cfg, "cuda")
    result = pyramid.evaluate(lambda od, env: expert.act(env.expert_state(True)), gpu_cfg, "none", n=32)
    assert result["divergences"] == 0
    assert result["success"] >= .80
    assert result["pyramid_error"]["p50"] < .020
