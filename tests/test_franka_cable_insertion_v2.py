"""Scene, sensor isolation, actuator realism, and PPO schedule regressions."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import algo_ppo
import task_franka_cable_insertion_v2 as cable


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


def test_scene_xml_round_trip(scene):
    mj, cfg = scene
    spec = cable.make_spec(cfg)
    model = spec.compile()
    root = Path(cfg.xml_path).parent
    assets = {p.relative_to(root).as_posix(): p.read_bytes() for p in (root / "assets").iterdir() if p.is_file()}
    reloaded = mj.MjModel.from_xml_string(spec.to_xml(), assets)
    assert spec.modelname == "franka_cable_insertion_v2"
    assert (model.nq, model.nv, model.nu, model.nmocap) == (22, 22, 8, 1)
    assert (reloaded.nq, reloaded.nv, reloaded.nu, reloaded.nmocap) == (22, 22, 8, 1)
    np.testing.assert_allclose(reloaded.key_qpos, model.key_qpos, atol=5e-6)
    pin, bore = (reloaded.geom(name) for name in ("plug_pin", "socket_bore0"))
    assert pin.size[0] == pytest.approx(.010)
    assert bore.size[0] == pytest.approx(.012)
    assert bore.pos[0] - bore.size[0] == pytest.approx(.012)
    assert cable.PIN_RADIUS * max(cable.DR["plug_size"][1][1]) < cable.BORE_HALF_WIDTH
    data = mj.MjData(reloaded)
    mj.mj_resetDataKeyframe(reloaded, data, reloaded.key("home").id)
    mj.mj_forward(reloaded, data)
    chamfer = data.geom("socket_chamfer0")
    rotation = chamfer.xmat.reshape(3, 3)
    np.testing.assert_allclose(rotation[:, 2], [.5, 0., np.sqrt(.75)], atol=5e-6)
    for _ in range(cfg.sim.decimation):
        mj.mj_step(reloaded, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()


def test_observation_and_expert_hide_true_pose(gpu_cfg):
    env = cable.make_env(replace(gpu_cfg, num_envs=2, dr="none", oracle_pose=False), "cuda")
    reset = torch.ones_like(env.t, dtype=torch.bool)
    env.reset_state(reset)
    env.qpos[1].copy_(env.qpos[0])
    env.last_cmd_q.copy_(env.qpos[:, :7])
    # Mirror the physical socket poses, then give the camera opposite errors
    # so it reports the same upright socket in both worlds.
    sign = env.tensor([[1.], [-1.]])
    tilt = np.deg2rad(1.)
    env.mocap_quat.copy_(torch.cat((env.tensor([[np.cos(tilt / 2)]]).expand(2, 1),
                                  torch.zeros_like(sign), sign * np.sin(tilt / 2), torch.zeros_like(sign)), -1))
    env.mocap_pos.copy_(env.tensor(cable.SOCKET))
    env.mocap_pos[:, :1] += sign * (.007 - (cable.BORE_BOTTOM + cable.BORE_DEPTH) * np.sin(tilt))
    env.socket_bias_xy.zero_()
    env.socket_bias_xy[:, :1] = sign * .007
    env.params["bias_x"].copy_(sign * .007)
    env.params["bias_y"].zero_()
    env.params["bias_r"].fill_(.007)
    env.params["bias_tilt_deg"].fill_(1.)
    env.params["bias_yaw_deg"].zero_()
    env.params["bias_tilt_dir"].copy_(env.tensor([[np.pi], [0.]]))
    with env.scope():
        env.kin()

    od = env.observe(reset)
    frame = od["obs"][:, :cable.FRAME_DIM]
    assert (env.tip[:, 2] > cable.TABLE_Z).all()
    assert not torch.allclose(env.entry[0], env.entry[1])
    assert not torch.allclose(env.socket_axis[0], env.socket_axis[1])
    torch.testing.assert_close(env.est_entry[0], env.est_entry[1])
    torch.testing.assert_close(env.est_socket_axis, env.up.expand(2, 3), atol=1e-6, rtol=0.)
    torch.testing.assert_close(frame[:, 21:24], env.tip - env.est_entry)
    torch.testing.assert_close(frame[:, 24:27], env.tip - (env.est_entry - cable.BORE_DEPTH * env.est_socket_axis))
    torch.testing.assert_close(frame[:, 30:33], env.est_socket_axis)
    torch.testing.assert_close(frame[:, 41:55], torch.zeros_like(frame[:, 41:55]))
    torch.testing.assert_close(od["obs"][0], od["obs"][1], atol=1e-6, rtol=0.)
    assert not torch.allclose(od["priv"][0], od["priv"][1])
    pose_start = 18 + 6 * (7 + 6) + 7 + 2
    torch.testing.assert_close(od["priv"][:, pose_start:pose_start + 9],
                               torch.cat((env.entry, env.socket_axis, env.socket_bias_xy), -1))
    # Carrying makes both axial orientation and estimated entry affect the expert.
    env.phase.fill_(cable.Phase.ALIGN_SOCKET)
    for measured in (False, True):
        for value in env.expert_state(measured):
            torch.testing.assert_close(value[0], value[1], atol=1e-6, rtol=0.)


@pytest.mark.parametrize("dr,latency,radius,tilt", [
    ("none", (1, 1), (.004, .0085), (0., 1.5)),
    ("train", (0, 1), (.004, .010), (0., 2.5)),
    ("holdout", (1, 2), (.009, .013), (2.5, 4.)),
])
def test_actuator_realism_and_reset_bias(gpu_cfg, dr, latency, radius, tilt):
    env = cable.make_env(replace(gpu_cfg, dr=dr), "cuda")
    assert env.realism.cfg.enabled
    assert env.realism.cfg.randomize == (dr != "none")
    assert env.obs_dim == 4 * 63
    for kind in ("action", "sensor"):
        delay = env.realism.params[f"{kind}_latency_steps"]
        assert ((delay >= latency[0]) & (delay <= latency[1])).all()
    for name, bounds in (("bias_r", radius), ("bias_tilt_deg", tilt)):
        value = env.params[name]
        assert ((value >= bounds[0]) & (value <= bounds[1])).all()
    yaw = env.params["bias_yaw_deg"].abs()
    if dr == "holdout":
        assert ((yaw >= 5.) & (yaw <= 8.)).all()
    else:
        assert (yaw <= (3. if dr == "none" else 5.)).all()
    angle = torch.linalg.cross(env.socket_axis, env.est_socket_axis).norm(dim=-1).asin().rad2deg()
    torch.testing.assert_close(angle, env.params["bias_tilt_deg"][:, 0], atol=1e-5, rtol=0.)

    prior_bias = env.socket_bias_xy.clone()
    mask = env.world == 0
    env.reset_state(mask)
    assert not torch.equal(env.socket_bias_xy[0], prior_bias[0])
    torch.testing.assert_close(env.socket_bias_xy[1:], prior_bias[1:])

    od = env.reset()
    action = torch.ones_like(env.actions[:, 0])
    next_od, reward, done, info = env.step(action)
    assert not done.any() and not info["diverged"].any()
    assert torch.isfinite(reward).all()
    frame = next_od["obs"][:, :cable.FRAME_DIM]
    torch.testing.assert_close(next_od["obs"][:, cable.FRAME_DIM:], od["obs"][:, :-cable.FRAME_DIM])
    torch.testing.assert_close(frame[:, 41:48], (env.last_cmd_q - frame[:, :7]).clamp(-.5, .5))
    torch.testing.assert_close(frame[:, 48:55], (env.force[:, :7] / env.limit[:7]).clamp(-1.5, 1.5))
    torch.testing.assert_close(frame[:, 55:], info["stages"]["filtered"])
    action_latency = env.realism.params["action_latency_steps"]
    expected_arm_action = torch.where(action_latency[:, None] == 0, info["stages"]["filtered"][:, :7], 0.)
    torch.testing.assert_close(info["stages"]["delivered"][:, :7], expected_arm_action)


def test_calibration_oracle(gpu_cfg):
    env = cable.make_env(replace(gpu_cfg, oracle_pose=True, dr="holdout"), "cuda")
    assert torch.count_nonzero(env.socket_bias_xy) == 0
    for name in ("bias_x", "bias_y", "bias_r", "bias_yaw_deg", "bias_tilt_deg", "bias_tilt_dir"):
        assert torch.count_nonzero(env.params[name]) == 0
    torch.testing.assert_close(env.est_entry, env.entry)
    torch.testing.assert_close(env.est_socket_axis, env.socket_axis)


def test_expert_allows_search_and_hold_away_from_estimated_center(gpu_cfg):
    env = cable.make_env(replace(gpu_cfg, num_envs=6, dr="none"), "cuda")
    sensors = env.sensors()
    sensors[:, 14] = .04
    sensors[:, 18:21] = sensors[:, 15:18]
    sensors[:, 24:27] = sensors[:, 33:36] = env.up
    target = sensors[:, 30:33] - cable.BORE_DEPTH * env.up
    sensors[:, 21:24] = target + env.tensor([
        [.020, 0., .044], [.026, 0., .060], [.017, 0., .004],
        [.017, 0., .020], [.017, 0., .033], [.017, 0., .009],
    ])
    phase = cable.Phase
    env.phase.copy_(env.phase.new_tensor([
        phase.PRE_INSERT, phase.PRE_INSERT, phase.PUSH_SEAT, phase.PUSH_SEAT, phase.PUSH_SEAT, phase.HOLD,
    ]))
    env.phase_ticks.copy_(env.phase_ticks.new_tensor([0, 10, 1, 51, 51, 20]))
    env.advance_expert(sensors, torch.zeros_like(env.t, dtype=torch.bool))
    assert env.phase.tolist() == [
        phase.PUSH_SEAT, phase.PUSH_SEAT, phase.HOLD, phase.PUSH_SEAT, phase.ALIGN_SOCKET, phase.RELEASE,
    ]

    env.tip.copy_(env.target + env.tensor([[.005, 0., 0.], [.007, 0., 0.], [0., 0., .008],
                                          [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]]))
    env.plug_axis.copy_(env.up)
    _, _, _, depth, seated = env.insertion()
    assert seated.tolist() == [True, False, False, True, True, True]
    assert depth[1] > 0.


def test_preflight(gpu_cfg):
    results = cable.preflight(gpu_cfg, "cuda")
    assert results["divergences"] == 0
    assert 0 < results["constraint_rows_max"] < gpu_cfg.sim.constraint_rows
    assert 0 < results["contacts_max_total"] < gpu_cfg.sim.contacts_per_world * 8


@pytest.mark.parametrize("coef,floor,cap,expected_bc,expected_lr", [
    (.9, .4, .0008, [0., .9, .6, .4, .4, .4], [.001, .0015, .00225, .003375, .0008, .0008]),
    (0., .4, 0., [0., .4, .4, .4, .4, .4], [.001, .0015, .00225, .003375, .004, .004]),
    (0., 0., 0., [0.] * 6, [.001, .0015, .00225, .003375, .004, .004]),
])
def test_ppo_schedules(monkeypatch, coef, floor, cap, expected_bc, expected_lr):
    assert algo_ppo.Cfg().bc_floor == algo_ppo.Cfg().lr_post_anneal == 0.

    class Env:
        device = "cpu"
        num_envs = 2
        obs_dim = priv_dim = 1
        targets = 0

        def reset(self):
            return {"obs": torch.ones(2, 1), "priv": torch.ones(2, 1)}

        def expert_state(self, measured):
            assert not measured
            self.targets += 1
            return torch.ones(2)

        def step(self, action):
            return self.reset(), -action.square(), torch.zeros(2, dtype=torch.bool), {"terms": {}}

    class Run:
        def __init__(self):
            self.bc = []
            self.lr = []

        def log(self, it, *, bc, lr, **kwargs):
            self.bc.append(bc)
            self.lr.append(lr)

        def path(self, *parts):
            return parts

    class Expert:
        def act(self, state):
            return state

    step_lrs = []
    adam_step = torch.optim.Adam.step

    def track_step(opt, *args, **kwargs):
        step_lrs.append(opt.param_groups[0]["lr"])
        return adam_step(opt, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", track_step)
    monkeypatch.setattr(algo_ppo, "save", lambda *args, **kwargs: None)
    cfg = algo_ppo.Cfg(iters=6, steps=1, epochs=1, minibatches=1, hidden=(8,), eval_every=1, lr_max=.004,
                       critic_warmup=1, bc_anneal=3, bc_coef0=coef, bc_floor=floor, lr_post_anneal=cap)
    env, run = Env(), Run()
    algo_ppo.train(env, cfg, Expert(), run, lambda ctrl: {})
    assert env.targets == (6 if coef or floor else 0)
    assert run.bc == pytest.approx(expected_bc)
    assert step_lrs == pytest.approx(expected_lr)
    if cap:
        assert run.lr[4:] == pytest.approx([cap, cap])
