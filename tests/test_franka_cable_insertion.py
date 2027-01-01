"""CPU scene and GPU rollout regressions for the tethered Franka connector."""

from pathlib import Path

import numpy as np
import pytest
import torch

import task_franka_cable_insertion as cable


@pytest.fixture
def scene():
    mj = pytest.importorskip("mujoco")
    cfg = cable.Cfg(num_envs=8, seed=123)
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
    spec = cable.make_spec(cfg)
    for name in ("tcp", "plug_grasp", "plug_tip", "socket_target", "socket_entry"):
        assert spec.site(name) is not None
    assert spec.body("socket_fixture").mocap
    np.testing.assert_allclose(spec.geom("table").size, [.28, .28, .035])
    np.testing.assert_allclose(spec.geom("table").pos, [.50, 0, cable.TABLE_Z - .035])
    parent = spec.worldbody
    for i in range(5):
        link = spec.body(f"cable_seg{i}")
        assert link.parent.name == parent.name
        parent = link
        geom = spec.geom(link.name)
        assert geom.type == mj.mjtGeom.mjGEOM_CAPSULE
        assert geom.mass == cable.SEGMENT_MASS
        for joint in link.joints:
            assert joint.type == mj.mjtJoint.mjJNT_HINGE
            assert joint.armature == .0025
            np.testing.assert_allclose(joint.damping, [.08, 0., 0.])
            np.testing.assert_allclose(joint.stiffness, [.025, 0., 0.])
            np.testing.assert_allclose(joint.range, np.deg2rad([-75., 75.]))
        np.testing.assert_allclose([joint.axis for joint in link.joints], [[0, 0, 1], [0, 1, 0]])
    plug = spec.body("plug")
    assert plug.parent.name == parent.name
    np.testing.assert_allclose([joint.axis for joint in plug.joints], [[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    for joint in plug.joints:
        assert joint.type == mj.mjtJoint.mjJNT_HINGE
        np.testing.assert_allclose(joint.range, np.deg2rad([-100., 100.]))


def test_make_model(scene):
    mj, cfg = scene
    model = cable.make_model(cfg)
    assert model.nu == 8 and model.nmocap == 1 and model.nq == model.nv == 22
    assert model.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert model.opt.timestep == cfg.sim.dt and model.opt.iterations == 24
    first = model.body("cable_seg0").id
    assert (model.body_gravcomp[1:first] == 1.).all()
    assert not model.body_gravcomp[first:].any()
    # The only equality is Menagerie's finger synchronizer.
    assert model.neq == 1 and model.eq_type[0] == mj.mjtEq.mjEQ_JOINT
    assert model.eq_obj1id[0] == model.joint("finger_joint1").id
    np.testing.assert_allclose(model.actuator_gainprm[:7, 0], cable.KP)
    np.testing.assert_allclose(model.actuator_biasprm[:7, 2], -np.asarray(cable.KD))
    np.testing.assert_allclose(model.dof_frictionloss[:7], .08)
    link, table, pin = (model.geom(name) for name in ("cable_seg0", "table", "plug_pin"))
    assert link.contype[0] & table.conaffinity[0]
    assert not (link.contype[0] & (link.conaffinity[0] | pin.conaffinity[0]))
    for name in ("left_finger", "right_finger"):
        finger = model.geom_bodyid == model.body(name).id
        np.testing.assert_allclose(model.geom_friction[finger, 0], .95)
        assert (model.geom_conaffinity[finger] & pin.contype[0]).any()
        assert not (model.geom_conaffinity[finger] & link.contype[0]).any()

    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    mj.mj_forward(model, data)
    np.testing.assert_allclose(data.site("plug_grasp").xpos[:2], [.42, -.09], atol=.012)
    assert data.site("plug_tip").xpos[2] > cable.TABLE_Z
    for i in range(4):
        outward = [np.cos(i * np.pi / 2), np.sin(i * np.pi / 2)]
        geom = data.geom(f"socket_chamfer{i}")
        np.testing.assert_allclose(geom.xmat.reshape(3, 3)[:2, 2], np.sin(cable.CHAMFER_ANGLE) * np.asarray(outward), atol=1e-10)
    for _ in range(cfg.sim.decimation):
        mj.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()


def test_reset_step_and_observations(gpu_cfg):
    gpu_cfg.dr = "none"
    env = cable.make_env(gpu_cfg, "cuda")
    od = env.reset()
    start = env.plug_pos.clone()
    assert (env.tip[:, 2] > cable.TABLE_Z).all()
    assert env.obs_dim == 2 * cable.FRAME_DIM
    assert env.priv_dim == 18 + 6 * (7 + 6) + 7 + 2 + sum(p.shape[-1] for p in env.params.values())
    assert od["obs"].shape == (env.num_envs, env.obs_dim)
    assert od["priv"].shape == (env.num_envs, env.priv_dim)
    frame = od["obs"][:, :cable.FRAME_DIM]
    torch.testing.assert_close(frame, od["obs"][:, cable.FRAME_DIM:])
    torch.testing.assert_close(frame[:, 18:21], env.plug_pos - env.pos)
    torch.testing.assert_close(frame[:, 21:24], env.tip - env.entry)
    torch.testing.assert_close(frame[:, 24:27], env.tip - env.target)
    torch.testing.assert_close(od["priv"][:, 18:60].reshape(-1, 6, 7)[..., :3], env.body_pos[:, env.cable_bodies])

    expert = cable.make_expert(gpu_cfg, "cuda")
    action = expert.act(env.expert_state(True))
    assert action.shape == (env.num_envs, env.action_dim) and action.abs().amax() <= 1.
    next_od, reward, done, info = env.step(action)
    assert all(torch.isfinite(x).all() for x in (*next_od.values(), reward))
    assert not done.any() and not info["diverged"].any()
    assert set(info["stages"]) == {"request", "clipped", "filtered", "delivered", "applied"}
    torch.testing.assert_close(next_od["obs"][:, cable.FRAME_DIM:], frame)
    torch.testing.assert_close(env.sim_time, torch.full_like(env.sim_time, env.ctrl_dt))

    env.phase.fill_(cable.Phase.LIFT_PLUG)
    env.phase_ticks.fill_(4)
    env.advance_expert(env.measured, torch.zeros_like(done))
    assert (env.phase == cable.Phase.APPROACH_PLUG).all()
    assert (env.phase_ticks == 0).all()

    env.reset()
    assert not torch.equal(start, env.plug_pos)


@pytest.mark.parametrize("dr", ["train", "holdout"])
def test_refresh_subtree_mass_and_socket_mocap(gpu_cfg, dr):
    import mujoco as mj

    gpu_cfg.dr = dr
    env = cable.make_env(gpu_cfg, "cuda")
    masses = env.wp.to_torch(env.wm.body_mass).cpu().numpy()
    subtrees = env.wp.to_torch(env.wm.body_subtreemass).cpu().numpy()
    assert np.ptp(masses[:, env.plug_body]) > 0
    assert env.mocap_pos[:, :2].std() > .01
    data = mj.MjData(env.m)
    for world in (0, 3, 7):
        env.m.body_mass[:] = masses[world]
        mj.mj_setConst(env.m, data)
        np.testing.assert_allclose(subtrees[world], env.m.body_subtreemass, rtol=2e-6, atol=1e-7)
        data.mocap_pos[0] = env.mocap_pos[world].cpu().numpy()
        data.mocap_quat[0] = env.mocap_quat[world].cpu().numpy()
        mj.mj_kinematics(env.m, data)
        np.testing.assert_allclose(env.target[world].cpu(), data.site("socket_target").xpos, atol=1e-7)
        np.testing.assert_allclose(env.entry[world].cpu(), data.site("socket_entry").xpos, atol=1e-7)
        np.testing.assert_allclose(env.socket_axis[world].cpu(), data.xmat[env.fixture].reshape(3, 3)[:, 2], atol=2e-7)
    plug_com = env.wp.to_torch(env.wd.xipos)[:, env.plug_body]
    torch.testing.assert_close(env.subtree_com[:, env.plug_body], plug_com, rtol=0, atol=2e-7)


def test_expert_rollout(gpu_cfg):
    expert = cable.make_expert(gpu_cfg, "cuda")
    result = cable.evaluate(lambda od, env: expert.act(env.expert_state(True)), gpu_cfg, "none", n=32)
    assert result["divergences"] == 0
    assert result["success"] >= .75
    assert result[cable.ERR_KEY]["p50"] < .010
