"""Check the Warp mass refresh against MuJoCo C for Panda manipulation."""
from copy import copy
from pathlib import Path

import numpy as np
import pytest
import torch

import task_franka_bottle as bottle
import task_franka_lift as lift

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for MuJoCo Warp")


@pytest.fixture
def randomized_model(task, object_name, dr):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("mujoco_warp")
    cfg = task.Cfg(num_envs=8, dr=dr, seed=123)
    if not Path(cfg.xml_path).is_file():
        pytest.skip("requires FLATRL_PANDA_XML pointing to Menagerie panda.xml")
    env = task.make_env(cfg, "cuda")
    return mj, env, env.m.body(object_name).id


@pytest.mark.parametrize("task,object_name", [(lift, "cube"), (bottle, "bottle")], ids=["lift", "bottle"])
@pytest.mark.parametrize("dr", ["train", "holdout"])
def test_subtree_mass_and_com(randomized_model):
    mj, env, obj = randomized_model
    model = copy(env.m)
    masses = env.wp.to_torch(env.wm.body_mass).cpu().numpy()
    actual = env.wp.to_torch(env.wm.body_subtreemass).cpu().numpy()
    belongs_to_subtree = np.eye(model.nbody, dtype=bool)
    for body in range(1, model.nbody):
        belongs_to_subtree[body] |= belongs_to_subtree[model.body_parentid[body]]
    np.testing.assert_allclose(actual, masses @ belongs_to_subtree, rtol=2e-6, atol=1e-7)

    data = mj.MjData(model)
    for world in (0, 3, 7):
        model.body_mass[:] = masses[world]
        mj.mj_setConst(model, data)
        np.testing.assert_allclose(actual[world], model.body_subtreemass, rtol=2e-6, atol=1e-7)

    with env.scope():
        env.mw.forward(env.wm, env.wd)
    subtree_com = env.wp.to_torch(env.wd.subtree_com)[:, obj]
    body_com = env.wp.to_torch(env.wd.xipos)[:, obj]
    torch.testing.assert_close(subtree_com, body_com, rtol=0, atol=2e-7)


@pytest.mark.parametrize("task,object_name", [(lift, "cube"), (bottle, "bottle")], ids=["lift", "bottle"])
@pytest.mark.parametrize("dr", ["holdout"])
def test_contact_free_torque_matches_mujoco_c(randomized_model):
    mj, env, obj = randomized_model
    model = copy(env.m)

    # Start near the recorded diagnostic state with nonzero angular velocity
    # so implicitfast exercises the gyroscopic derivative.
    joint = model.body_jntadr[obj]
    qadr, vadr = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    free = slice(vadr, vadr + 6)
    if model.body(obj).name == "cube":
        pose = [.49, -.06, .216, .99875, -.003, -.0015, .05]
        velocity = [-.05, .17, 0., -1.12, .02, 2.30]
    else:
        pose = [.414, -.093, .282, .99075, -.002, .0253, -.1333]
        velocity = [-.185, .012, .107, .454, -2.779, .489]
    pose = env.tensor(pose)
    pose[3:] /= pose[3:].norm()
    env.qpos[:, qadr:qadr + 7] = pose
    env.qvel.zero_()
    env.qvel[:, free] = env.tensor(velocity)
    env.warm.zero_()
    env.push.zero_()
    env.push[:, vadr + 5] = .01

    fields = ("body_mass", "body_inertia", "dof_damping", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm")
    scaled = {field: env.wp.to_torch(getattr(env.wm, field)).cpu().numpy() for field in fields}
    masses = scaled["body_mass"][:, obj]
    worlds = [masses.argmin(), masses.argmax()]
    assert masses.min() < model.body_mass[obj] < masses.max()

    qpos, qvel, ctrl, force = (tensor.cpu().numpy() for tensor in (env.qpos, env.qvel, env.ctrl, env.push))
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    assert model.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    expected = []
    for world in worlds:
        for field, values in scaled.items():
            getattr(model, field)[:] = values[world]
        data = mj.MjData(model)
        mj.mj_setConst(model, data)
        data.qpos[:], data.qvel[:], data.ctrl[:], data.qfrc_applied[:] = qpos[world], qvel[world], ctrl[world], force[world]
        mj.mj_step(model, data)
        assert data.ncon == 0
        assert all(warning.number == 0 for warning in data.warning)
        expected.append(data.qvel[free] - qvel[world, free])

    saved_flags = env.wm.opt.disableflags
    env.wm.opt.disableflags = model.opt.disableflags
    try:
        with env.scope():
            env.mw.step(env.wm, env.wd)
    finally:
        env.wm.opt.disableflags = saved_flags
    assert env.wp.to_torch(env.wd.nacon).item() == 0
    actual = env.qvel.cpu().numpy()[worlds, free] - qvel[worlds, free]
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
