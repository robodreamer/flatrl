import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

import algo_ppo
import task_franka_bottle as bottle
import task_swingup as swing
from actuator_realism import ActuatorCalibration, ActuatorDRCfg, ActuatorRealism, ActuatorRealismCfg
from common import apply_overrides, flatten
from supervisor import FALLBACK_HOLD, HAND_BACK_RAMP, RL_ACTIVE, SETTLE_CHECK, FallbackSupervisor, SupervisedController, SupervisorCfg


def make_supervisor(n=1, align_fn=None, **overrides):
    cfg = {"min_hold_s": .2, "settle_s": .2, "ramp_s": .4, **overrides}
    return FallbackSupervisor(SupervisorCfg(enabled=True, **cfg), n, 1, .1, "cpu", align_fn)


def supervise(fsm, risk, residual=.4, expert=.2, **kwargs):
    n = fsm.state.numel()
    request = torch.as_tensor(residual).expand(n)
    base = torch.as_tensor(expert).expand(n)
    return fsm.step(request, base, torch.as_tensor(risk).expand(n), **kwargs)


@pytest.mark.parametrize("mode", ("cosine", "linear"))
def test_supervisor_full_cycle_and_hysteresis(mode):
    fsm = make_supervisor(ramp_mode=mode)
    command, _ = supervise(fsm, .9)
    assert command.item() == pytest.approx(.6)
    assert fsm.state.item() == RL_ACTIVE
    command, stages = supervise(fsm, 1.)
    assert command.item() == pytest.approx(.2)
    assert stages["fallback_active"].item() and stages["supervisor_authority"].item() == 0.
    supervise(fsm, .1)
    assert fsm.state.item() == FALLBACK_HOLD
    supervise(fsm, .1)
    assert fsm.state.item() == SETTLE_CHECK

    supervise(fsm, .6)
    assert fsm.settle_steps.item() == 1
    supervise(fsm, .61)
    assert fsm.settle_steps.item() == 0
    supervise(fsm, .6)
    assert fsm.state.item() == SETTLE_CHECK
    supervise(fsm, .6)
    assert fsm.state.item() == HAND_BACK_RAMP and fsm.authority.item() == 0.
    alphas = []
    for k in range(1, 5):
        u = k / 4
        alpha = u if mode == "linear" else .5 * (1 - math.cos(math.pi * u))
        command, _ = supervise(fsm, .9)
        assert command.item() == pytest.approx(.2 + .4 * alpha)
        alphas.append(alpha)
    assert fsm.state.item() == RL_ACTIVE
    assert fsm.summary() == {
        "authority_mean": pytest.approx((1 + sum(alphas)) / 12), "fallback_active_rate": pytest.approx(10 / 12),
        "trip_count": 1, "handover_count": 1,
        "trip_reasons": {"non_finite": 0, "stale_action": 0, "residual_saturation": 0, "safety_risk": 1},
    }


def test_supervisor_settle_retrip_and_hold_timer_reset():
    fsm = make_supervisor()
    supervise(fsm, 1.)
    supervise(fsm, 0.)
    assert fsm.hold_steps.item() == 1
    supervise(fsm, 1.)
    assert fsm.hold_steps.item() == 0 and fsm.trip_count.item() == 1
    for _ in range(3):
        supervise(fsm, 0.)
    assert fsm.state.item() == SETTLE_CHECK and fsm.settle_steps.item() == 1
    supervise(fsm, 1.)
    assert fsm.state.item() == FALLBACK_HOLD and fsm.trip_count.item() == 2
    assert fsm.settle_steps.item() == 0


def test_supervisor_ramp_down_and_immediate_retrip_during_handback():
    fsm = make_supervisor(trip_ramp_s=.3, ramp_mode="linear")
    supervise(fsm, 1.)
    assert fsm.authority.item() == pytest.approx(2 / 3)
    supervise(fsm, 0.)
    assert fsm.authority.item() == pytest.approx(1 / 3)
    for _ in range(5):
        supervise(fsm, 0.)
    assert fsm.state.item() == HAND_BACK_RAMP and fsm.authority.item() == pytest.approx(.25)
    command, _ = supervise(fsm, 1.)
    assert command.item() == pytest.approx(.2)
    assert fsm.state.item() == FALLBACK_HOLD and fsm.trip_count.item() == 2


def test_supervisor_alignment_ema_and_masked_reset():
    masks = []
    fsm = make_supervisor(2, masks.append, residual_filter_alpha=.5, min_hold_s=0., settle_s=0.)
    _, stages = supervise(fsm, torch.tensor([1., 0.]), residual=1., bound=.5)
    torch.testing.assert_close(stages["residual_filtered"], torch.tensor([.25, .25]))
    supervise(fsm, 0., residual=1., bound=.5)
    _, stages = supervise(fsm, 0., residual=1., bound=.5)
    assert len(masks) == 1 and masks[0].tolist() == [True, False]
    torch.testing.assert_close(stages["residual_filtered"], torch.tensor([0., .4375]))
    torch.testing.assert_close(fsm.prev_filtered[:, 0], torch.tensor([0., .4375]))
    supervise(fsm, 0., residual=1., bound=.5)
    assert fsm.prev_filtered[0].item() == .25
    fsm.reset(torch.tensor([True, False]))
    assert fsm.state.tolist() == [RL_ACTIVE, RL_ACTIVE]
    assert fsm.authority.tolist() == [1., 1.]
    assert fsm.samples.tolist() == [0, 4]
    assert fsm.prev_filtered[:, 0].tolist() == [0., .46875]
    assert fsm.summary()["trip_count"] == 0
    fsm.reset()
    assert fsm.samples.sum() == 0 and fsm.prev_filtered.count_nonzero() == 0


def test_supervisor_stale_saturation_and_inactive_worlds():
    fsm = make_supervisor(3, max_stale_steps=2, max_residual_sat_steps=2, trip_ramp_s=.3)
    alive = torch.tensor([True, True, False])
    for _ in range(2):
        supervise(fsm, torch.tensor([0., 0., 5.]), residual=torch.tensor([.498, .2, 1.]), bound=.5,
                  stale_steps=torch.tensor([2, 3, 9]), alive=alive)
    assert fsm.trip_reasons["residual_saturation"].tolist() == [1, 0, 0]
    assert fsm.trip_reasons["stale_action"].tolist() == [0, 1, 0]
    assert fsm.authority.tolist() == pytest.approx([2 / 3, 0., 1.])
    assert fsm.samples.tolist() == [2, 2, 0]
    assert fsm.sat_steps.tolist() == [2, 0, 0]
    supervise(fsm, 0., residual=.1, stale_steps=torch.zeros(3), alive=alive)
    assert fsm.sat_steps.tolist() == [0, 0, 0]


def test_supervisor_nonfinite_residual_expert_and_risk():
    fsm = make_supervisor(3, residual_filter_alpha=.5, trip_ramp_s=.3)
    supervise(fsm, 0.)
    command, stages = supervise(fsm, torch.tensor([0., 0., -torch.inf]),
                                residual=torch.tensor([torch.nan, .1, .1]), expert=torch.tensor([.2, torch.inf, .2]))
    torch.testing.assert_close(command, torch.tensor([.2, 0., .2]))
    assert stages["residual_request"].tolist() == pytest.approx([0., .1, .1])
    assert stages["residual_filtered"][0] == 0
    assert fsm.authority.count_nonzero() == 0
    assert fsm.summary()["trip_reasons"]["non_finite"] == 3


def test_supervised_ppo_uses_one_actor_call_and_no_double_expert():
    calls = {"actor": 0, "expert": 0}

    def actor(obs):
        calls["actor"] += 1
        return obs

    def expert_act(obs):
        calls["expert"] += 1
        return obs

    ac = SimpleNamespace(mean=actor)
    expert = SimpleNamespace(act=expert_act)
    env = SimpleNamespace(num_envs=2, expert_state=lambda measured: torch.tensor([.1, .2]))
    ctrl = algo_ppo.controller(ac, expert, True, residual_scale=.5, residual_bound=.25)
    assert ctrl.ac is ac and ctrl.expert is expert and ctrl.residual_scale == .5
    wrapped = SupervisedController(ctrl, expert, SupervisorCfg(enabled=True), lambda env: torch.zeros(env.num_envs), .02)
    out = wrapped({"obs": torch.tensor([[.4], [1.]])}, env)
    torch.testing.assert_close(out, torch.tensor([.3, .45]))
    torch.testing.assert_close(wrapped.residual_stages["residual_request"], torch.tensor([.2, .5]))
    assert calls == {"actor": 1, "expert": 1}


def actuator(n=1, dof=1, dt=.1, dr=None, gen=None, **cal):
    cfg = ActuatorRealismCfg(enabled=True, randomize=dr is not None, cal=ActuatorCalibration(**cal), dr=dr or ActuatorDRCfg())
    return ActuatorRealism(cfg, n, dof, dt, "cpu", gen, base_tau_max=10.)


def test_actuator_disabled_noop_including_random_generator():
    gen = torch.Generator().manual_seed(21)
    seed_state = gen.get_state()
    cfg = ActuatorRealismCfg(randomize=True, cal=ActuatorCalibration(action_latency_steps=5, tau_coulomb=5.))
    model = ActuatorRealism(cfg, 2, 1, .1, "cpu", gen)
    x = torch.tensor([[1.], [-2.]])
    model.reset()
    model.reset(torch.tensor([True, False]))
    assert model.delay_action(x) is x and model.delay_sensor(x) is x
    tau, diag = model.apply_torque(x, x, x)
    assert tau is x and diag == {}
    target, correction, diag = model.apply_position_target(x, x, x, x)
    assert target is x and correction.count_nonzero() == 0 and diag == {}
    assert torch.equal(gen.get_state(), seed_state)


def test_actuator_dr_determinism_and_masked_resampling():
    dr = ActuatorDRCfg(tau_coulomb=(.5, 1.5), tau_0=(.8, 1.2), action_latency_steps=(0, 3), sensor_latency_steps=(1, 4))
    models = [actuator(8, 2, dr=dr, gen=torch.Generator().manual_seed(81), tau_coulomb=2., sensor_latency_steps=1)
              for _ in range(2)]
    before = {name: value.clone() for name, value in models[0].params.items()}
    mask = torch.arange(8) % 2 == 0
    for model in models:
        model.backlash_pos.fill_(1.)
        model.deflection.fill_(2.)
        model.deflection_vel.fill_(3.)
        model.reset(mask)
        assert model.backlash_pos[:, 0].tolist() == [0., 1.] * 4
        assert model.deflection[:, 0].tolist() == [0., 2.] * 4
        assert model.deflection_vel[:, 0].tolist() == [0., 3.] * 4
    for name, value in models[0].params.items():
        assert torch.equal(value, models[1].params[name])
        assert torch.equal(value[~mask], before[name][~mask])
    assert not torch.equal(models[0].params["tau_coulomb"][mask], before["tau_coulomb"][mask])
    assert models[0].params["sensor_latency_steps"].min() >= 2
    assert models[0].params["sensor_latency_steps"].max() <= 5


def test_actuator_torque_speed_quadrants_and_position_compensation():
    model = actuator(1, 6, w_no_load=10., regen_limit_scale=.75)
    cmd = torch.tensor([[9., -9., -9., 9., 9., 9.]])
    qd = torch.tensor([[5., 5., -5., -5., 12., 0.]])
    q = torch.zeros_like(cmd)
    expected = torch.tensor([[5., -7.5, -5., 7.5, 0., 9.]])
    tau, diag = model.apply_torque(cmd, q, qd)
    torch.testing.assert_close(tau, expected)
    torch.testing.assert_close(diag["torque_limit"], torch.tensor([[5., 7.5, 5., 7.5, 0., 10.]]))
    target, oppose, _ = model.apply_position_target(cmd, q, qd, tau_est=cmd)
    assert torch.equal(target, cmd)
    torch.testing.assert_close(cmd + oppose, expected)


def test_actuator_stribeck_coulomb_and_viscous_friction():
    model = actuator(1, 5, tau_coulomb=.4, tau_stiction=.8, v_stribeck=.2, v_smooth=.01, b_viscous=.1)
    qd = torch.tensor([[-1., -.1, 0., .1, 1.]])
    zero = torch.zeros_like(qd)
    expected = (.4 + .8 * (-(qd / .2).square()).exp()) * (qd / .01).tanh() + .1 * qd
    tau, diag = model.apply_torque(zero, zero, qd)
    torch.testing.assert_close(diag["friction"], expected)
    torch.testing.assert_close(tau, -expected)
    _, oppose, _ = model.apply_position_target(zero, zero, qd)
    torch.testing.assert_close(oppose, -expected)
    assert tau[0, 2] == 0. and abs(tau[0, 3]) > abs(tau[0, 4])


def test_actuator_backlash_engages_and_takes_up_slack_after_reversal():
    model = actuator(backlash_half=.15)
    q = torch.zeros(1, 1)
    for command, expected in ((.10, 0.), (.25, .10), (.15, .10), (0., .10), (-.10, .05)):
        effective, _, _ = model.apply_position_target(torch.full_like(q, command), q, q)
        assert effective.item() == pytest.approx(expected)
        assert abs(model.backlash_pos.item()) <= .150001
    model.reset()
    delivered = [model.apply_torque(torch.full_like(q, command), q, q)[0].item() for command in (10., 10., -10., -10., -10., -10.)]
    assert delivered == [0., 10., 0., 0., -10., -10.]


def test_actuator_compliance_spring_damper_and_position_deflection():
    model = actuator(compliance_k=10., compliance_d=1.)
    q = torch.zeros(1, 1)
    load = torch.full_like(q, 2.)
    delivered, diag = model.apply_torque(load, q, q)
    assert delivered.item() == pytest.approx(1.)
    assert diag["deflection"].item() == pytest.approx(.1)
    assert diag["deflection_vel"].item() == pytest.approx(1.)
    assert model.apply_torque(load, q, q)[0].item() == pytest.approx(1.5)
    assert model.apply_torque(q, q, q)[0].item() == pytest.approx(.75)
    model.reset()
    assert model.apply_position_target(load, q, q, load)[0].item() == pytest.approx(1.9)
    assert model.deflection.item() == pytest.approx(.1)


def test_actuator_action_sensor_fifo_with_heterogeneous_delays_and_reset():
    model = actuator(3, 1, action_latency_steps=2, sensor_latency_steps=2)
    model.params["action_latency_steps"].copy_(torch.tensor([0, 1, 2]))
    model.params["sensor_latency_steps"].copy_(torch.tensor([2, 0, 1]))
    actions = ([1., 0., 0.], [2., 1., 0.], [3., 2., 1.], [4., 3., 2.])
    sensors = ([0., 101., 0.], [0., 102., 101.], [101., 103., 102.], [102., 104., 103.])
    for k, (expected_action, expected_sensor) in enumerate(zip(actions, sensors), 1):
        action = torch.full((3, 1), float(k))
        sensor = torch.full((3, 4), 100. + k)
        assert model.delay_action(action)[:, 0].tolist() == expected_action
        assert model.delay_sensor(sensor)[:, 3].tolist() == expected_sensor
    mask = torch.tensor([False, False, True])
    model.reset(mask)
    action = torch.full((3, 1), 5.)
    sensor = torch.full((3, 4), 105.)
    assert model.delay_action(action)[:, 0].tolist() == [5., 4., 0.]
    assert model.delay_sensor(sensor)[:, 0].tolist() == [103., 105., 0.]
    model.prime_sensor(sensor, mask)
    assert model.delay_sensor(sensor + 1)[:, 0].tolist() == [104., 106., 105.]


def assert_exact(lhs, rhs):
    if isinstance(lhs, dict):
        assert lhs.keys() == rhs.keys()
        for name in lhs:
            assert_exact(lhs[name], rhs[name])
    else:
        assert torch.equal(lhs, rhs)


def test_swingup_disabled_is_bitwise_identical(monkeypatch):
    def fail_if_called(*args, **kwargs):
        pytest.fail("disabled realism instantiated an actuator")

    monkeypatch.setattr(swing, "ActuatorRealism", fail_if_called)
    cfg = swing.train_cfg()
    cfg.num_envs = 8
    cfg.sim.episode_s = .2
    changed = apply_overrides(cfg, {"supervisor.trip_thresh": .7, "realism.randomize": True,
                                    "realism.cal.tau_coulomb": 8., "realism.cal.sensor_latency_steps": 4})
    original, disabled = swing.SwingUp(cfg, "cpu"), swing.SwingUp(changed, "cpu")
    assert_exact(original.reset(), disabled.reset())
    for k in range(24):
        action = torch.linspace(-1., 1., 8) * math.cos(k)
        for lhs, rhs in zip(original.step(action), disabled.step(action)):
            assert_exact(lhs, rhs)
        assert_exact(original.s, disabled.s)
    assert torch.equal(original.gen.get_state(), disabled.gen.get_state())


def test_swingup_realism_changes_dynamics_and_stages():
    cfg = apply_overrides(swing.Cfg(), {"num_envs": 8, "obs.noise_scale": 0.})
    enabled = apply_overrides(cfg, {"realism.enabled": True, "realism.cal.action_latency_steps": 2,
                                    "realism.cal.sensor_latency_steps": 2, "realism.cal.tau_coulomb": .12,
                                    "realism.cal.compliance_k": 10., "realism.cal.compliance_d": 1.})
    nominal, realistic = swing.SwingUp(cfg, "cpu"), swing.SwingUp(enabled, "cpu")
    assert_exact(nominal.reset(), realistic.reset())
    first_measurement = realistic.meas.clone()
    for k in range(25):
        action = torch.full((8,), .6 * math.cos(k / 6))
        nominal.step(action)
        od, reward, _, info = realistic.step(action)
        assert torch.isfinite(od["obs"]).all() and torch.isfinite(reward).all()
        if k == 0:
            torch.testing.assert_close(realistic.meas, first_measurement)
            torch.testing.assert_close(info["stages"]["applied"], action)
            assert not torch.equal(info["stages"]["applied"], info["stages"]["delivered"])
    assert (realistic.s - nominal.s).abs().max() > .05


def test_swingup_supervisor_rescues_broken_residual_and_logs_ledger():
    cfg = swing.Cfg(num_envs=8)
    expert = swing.make_expert(cfg, "cpu")
    broken = algo_ppo.controller(SimpleNamespace(mean=lambda obs: torch.ones_like(obs[:, :1])), expert, True, residual_bound=.5)
    base = swing.evaluate(broken, cfg, {}, n=8, device="cpu")
    cfg.supervisor.enabled = True
    cfg.supervisor.max_residual_sat_steps = 1
    rescued = swing.evaluate(broken, cfg, {}, n=8, device="cpu")
    assert rescued["success"] == 1. and rescued["success"] > base["success"]
    assert "supervisor" not in base and "residual_request" not in base["stages"]
    assert rescued["supervisor"]["trip_count"] == rescued["supervisor"]["trip_reasons"]["residual_saturation"] == 8
    assert rescued["supervisor"]["fallback_active_rate"] == 1.
    assert rescued["stages"]["residual_request"]["max_abs"] == 1.
    assert rescued["stages"]["residual_filtered"]["max_abs"] == .5
    assert rescued["stages"]["residual_applied"]["max_abs"] == 0.
    assert "supervisor" not in swing.evaluate(algo_ppo.controller(broken.ac, expert, False), cfg, {}, n=8, device="cpu")


@pytest.mark.parametrize("task", (bottle, swing))
def test_task_config_overrides_and_old_json(task):
    original = task.Cfg()
    old = asdict(original)
    del old["supervisor"], old["realism"]
    old["num_envs"] = 8
    loaded = apply_overrides(task.Cfg(), flatten(json.loads(json.dumps(old))))
    assert loaded.num_envs == 8 and not loaded.supervisor.enabled and not loaded.realism.enabled
    enabled = apply_overrides(loaded, {"supervisor.enabled": "true", "supervisor.clear_thresh": ".45",
                                       "realism.enabled": "yes", "realism.randomize": "on", "realism.cal.compliance_k": "11",
                                       "realism.dr.sensor_latency_steps": "1,3"})
    assert enabled.supervisor.enabled and enabled.realism.enabled and enabled.realism.randomize
    assert enabled.supervisor.clear_thresh == .45 and enabled.realism.cal.compliance_k == 11.
    assert enabled.realism.dr.sensor_latency_steps == (1, 3)
    roundtrip = apply_overrides(task.Cfg(), flatten(json.loads(json.dumps(asdict(enabled)))))
    assert json.loads(json.dumps(asdict(roundtrip))) == json.loads(json.dumps(asdict(enabled)))


def test_task_supervisor_risk_signals():
    cfg = swing.Cfg(num_envs=6)
    assert not hasattr(swing.SwingUp(cfg, "cpu"), "peak_cos")
    cfg.supervisor.enabled = True
    env = swing.SwingUp(cfg, "cpu")
    env.s.copy_(torch.tensor([[1.55, 0., 0., 0.], [0., 0., 5.5, 0.], [0., 2.5, 0., 0.],
                              [0., 2.5, 0., 0.], [0., 2., 0., 0.], [0., 0., 0., 0.]]))
    env.t.fill_(224)
    torch.testing.assert_close(env.supervisor_risk(), torch.tensor([1., 1., 0., 0., 0., 0.]))
    env.s[4, 1] = 2.5
    env.t[3:] = 225
    torch.testing.assert_close(env.supervisor_risk(), torch.tensor([1., 1., 0., 1., 0., 0.]))

    assert env.peak_cos[4] > -.5
    env._apply_reset(torch.tensor([False, False, False, False, True, True]))
    torch.testing.assert_close(env.peak_cos[4:], torch.full((2,), -1.))
    torch.testing.assert_close(env.peak_cos[3], torch.tensor(2.5).cos())
    assert env.ever_upright_enough[0]
    assert not env.ever_upright_enough[5]

    qpos, qvel = torch.zeros((6, 16)), torch.zeros((6, 15))
    qpos[1, 0] = 1.
    qvel[2:, 9] = .7
    axis = torch.zeros((6, 3))
    axis[:, 2] = torch.tensor([math.cos(math.radians(12.)), 1., 1., 1., 0., 0.])
    panda = SimpleNamespace(t=torch.tensor([43, 43, 43, 43, 42, 57]), ctrl_dt=.1,
                            holding=torch.tensor([False, False, True, False, True, True]),
                            bottle_axis=lambda: axis, qpos=qpos, qvel=qvel, lo=-torch.ones(7), hi=torch.ones(7))
    risk = bottle.PandaBottle.supervisor_risk(panda)
    torch.testing.assert_close(risk, torch.tensor([1., 0., 2., 0., 0., 0.]))
