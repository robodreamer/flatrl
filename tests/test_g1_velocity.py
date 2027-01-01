"""Independent task-math checks against the pinned reference (not simulator parity)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import task_g1_velocity as g1


def _reference_dir():
    """Pinned XSoMa reference checkout: FLATRL_XSOMA_REF, else the checkout that holds FLATRL_G1_XML (<ref>/assets/g1_29dof.xml)."""
    ref = os.environ.get('FLATRL_XSOMA_REF', '')
    if ref:
        return Path(ref)
    xml = os.environ.get('FLATRL_G1_XML', '')
    return Path(xml).resolve().parent.parent if xml else None


def test_reference_and_train_dr_use_independent_seeds(monkeypatch):
    seeds = []
    monkeypatch.setattr(g1, 'evaluate', lambda ctrl, base, cond, n, seed, device, stages: seeds.append(seed))
    g1.eval_suite(None, None, ['reference', 'train_dr'])
    assert seeds == [123, 124]


def test_task_math_against_xsoma():
    ref = _reference_dir()
    if ref is None or not ref.is_dir():
        pytest.skip('set FLATRL_G1_XML (or FLATRL_XSOMA_REF) to use the pinned XSoMa reference')
    pytest.importorskip('jax')
    sys.path.insert(0, str(ref))
    try:
        from xsoma import task as xs
    finally:
        sys.path.remove(str(ref))
    import jax.numpy as jnp

    rng = np.random.default_rng(123)
    n = 8
    a = rng.normal(size=(n, 29)).astype(np.float32)
    old = rng.normal(size=(n, 29)).astype(np.float32)
    q = (np.asarray(g1.Q0) + rng.normal(size=(n, 29)) * .03).astype(np.float32)
    qd = rng.normal(size=(n, 29)).astype(np.float32)
    phase = rng.uniform(-np.pi, np.pi, (n, 2)).astype(np.float32)
    cmd = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
    heights = rng.uniform(-.02, .12, (n, 2)).astype(np.float32)
    yaw = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    R = np.tile(np.eye(3, dtype=np.float32), (n, 1, 1))
    R[:, 0, 0] = R[:, 1, 1] = np.cos(yaw)
    R[:, 1, 0] = np.sin(yaw)
    R[:, 0, 1] = -np.sin(yaw)
    p = rng.normal(size=(n, 3)).astype(np.float32)
    v = rng.normal(size=(n, 3)).astype(np.float32)
    w = rng.normal(size=(n, 3)).astype(np.float32)
    feet = rng.normal(size=(n, 2, 3)).astype(np.float32)
    feet_R = np.tile(R[:, None], (1, 2, 1, 1))
    arr = [p, R, v, w, q, qd, feet, feet, feet_R]
    robot = g1.Robot(*(torch.from_numpy(x) for x in arr))
    rref = xs.Robot(*(jnp.asarray(x) for x in arr))
    th = lambda x: torch.from_numpy(x)
    obs = g1.observations(robot, th(a), th(cmd), th(phase))
    refobs = xs.observations(rref, jnp.asarray(a), jnp.asarray(cmd), jnp.asarray(phase))
    for actual, expected in zip(obs, refobs):
        np.testing.assert_allclose(actual.numpy(), np.asarray(expected), rtol=1e-4, atol=1e-6)
    actual = g1.reward_terms(robot, th(heights), th(a), th(old), th(cmd), th(phase))
    expected = xs.reward_terms(rref, jnp.asarray(heights), jnp.asarray(a), jnp.asarray(old), jnp.asarray(cmd), jnp.asarray(phase))
    for name in expected:
        np.testing.assert_allclose(actual[name].numpy(), np.asarray(expected[name]), rtol=1e-4, atol=1e-6, err_msg=name)
    ones = np.ones((n, 29), np.float32)
    actual_tau = g1.torques(th(q), th(qd), th(a), th(ones), th(ones))
    expected_tau = xs.torques(jnp.asarray(q), jnp.asarray(qd), jnp.asarray(a), jnp.asarray(ones), jnp.asarray(ones))
    np.testing.assert_allclose(actual_tau.numpy(), np.asarray(expected_tau), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('terrain', ['plane', 'mix'])
def test_ground_contact_reward_replay(terrain):
    ref_dir = _reference_dir()
    if ref_dir is None or not ref_dir.is_dir() or not torch.cuda.is_available():
        pytest.skip('requires the pinned XSoMa reference (FLATRL_G1_XML or FLATRL_XSOMA_REF) and a CUDA device')
    jax = pytest.importorskip('jax')
    if not any(d.platform == 'gpu' for d in jax.devices()):
        pytest.skip('requires the JAX CUDA backend')
    pytest.importorskip('mujoco_warp')
    import jax.numpy as jnp
    sys.path.insert(0, str(ref_dir))
    try:
        from xsoma import task as xs
        from xsoma.sim import Sim, SimCfg
    finally:
        sys.path.remove(str(ref_dir))
    n = 2
    sim = Sim(SimCfg(num_envs=n, terrain=terrain, terrain_scale=.5, sole_friction=False, preset='fast_sac'))
    state = jax.jit(sim.init)(jax.random.PRNGKey(8))
    # This patch is flat within the generated mixed heightfield, away from its border.
    q = state.data.qpos.at[:, :2].set(jnp.asarray([14., 2.])).at[:, 2].set(.7565)
    q = q.at[:, 3:7].set(jnp.asarray([1., 0., 0., 0.])).at[:, 7:].set(jnp.asarray(g1.Q0))
    data = state.data.replace(qpos=q, qvel=jnp.zeros_like(state.data.qvel), qacc_warmstart=jnp.zeros_like(state.data.qacc_warmstart))
    state = state._replace(data=data, delay=jnp.zeros_like(state.delay), push_at=jnp.full_like(state.push_at, 9999), scale=jnp.asarray(1., jnp.float32))
    cfg = g1.Cfg(num_envs=n, terrain=terrain, dr='none', fixed_delay=0, push=False, penalty_scale=1, observation_noise=False)
    env = g1.G1Velocity(cfg, 'cuda:0')
    def put(dst, src):
        dst.copy_(torch.as_tensor(np.asarray(src).copy(), device='cuda'))
    for key in ('body_mass', 'body_inertia', 'body_ipos', 'geom_friction'):
        put(env.model_tensors[key], getattr(state.world, key))
    for key, value in [('qpos', state.data.qpos), ('qvel', state.data.qvel), ('warm', state.data.qacc_warmstart),
                       ('kp', state.kp), ('kd', state.kd), ('last', state.a_last), ('cmd', state.cmd), ('phase', state.phase),
                       ('freq', state.freq), ('offset', state.offset), ('t', state.t), ('delay', state.delay)]:
        put(getattr(env, key), value)
    step = jax.jit(sim.step)
    foot_geoms = [i for i in range(env.m.ngeom) if env.m.geom_bodyid[i] in env.feet_ids and env.m.geom_contype[i]]
    contacted = np.zeros(n, dtype=bool)
    for i in range(8):
        action = np.zeros((n, 29), np.float32) if i < 4 else (np.sin(np.arange(n * 29).reshape(n, 29) * .11 + i) * .1).astype(np.float32)
        state, tr = step(state._replace(scale=jnp.asarray(1., jnp.float32)), jnp.asarray(action))
        jax.block_until_ready(tr.reward)
        _, reward, done, info = env.step(torch.as_tensor(action, device='cuda'))
        count = int(env.wp.to_torch(env.wd.nacon)[0])
        geoms = env.wp.to_torch(env.wd.contact.geom)[:count].cpu().numpy()
        worlds = env.wp.to_torch(env.wd.contact.worldid)[:count].cpu().numpy()
        for w in range(n):
            contacted[w] |= np.isin(geoms[worlds == w], foot_geoms).any()
        np.testing.assert_array_equal(done.cpu().numpy(), np.asarray(tr.terminated | tr.truncated))
        for j, name in enumerate(xs.TERMS):
            np.testing.assert_allclose(info['terms'][name].cpu().numpy(), np.asarray(tr.parts[:, j]), rtol=1e-3, atol=2e-6, err_msg=name)
        assert (info['terms']['feet_phase'] > .01).all()
        np.testing.assert_allclose(reward.cpu().numpy(), np.asarray(tr.reward), rtol=1e-3, atol=2e-6)
    assert contacted.all()


@pytest.mark.parametrize('terrain', ['plane', 'mix'])
def test_warp_replay_against_xsoma(terrain):
    ref_dir = _reference_dir()
    if ref_dir is None or not ref_dir.is_dir() or not torch.cuda.is_available():
        pytest.skip('requires the pinned XSoMa reference (FLATRL_G1_XML or FLATRL_XSOMA_REF) and a CUDA device')
    jax = pytest.importorskip('jax')
    if not any(d.platform == 'gpu' for d in jax.devices()):
        pytest.skip('requires the JAX CUDA backend')
    pytest.importorskip('mujoco_warp')
    import jax.numpy as jnp
    sys.path.insert(0, str(ref_dir))
    try:
        from xsoma import task as xs
        from xsoma.sim import Sim, SimCfg
    finally:
        sys.path.remove(str(ref_dir))
    n = 2
    sim = Sim(SimCfg(num_envs=n, terrain=terrain, terrain_scale=.5, sole_friction=False, preset='fast_sac'))
    state = jax.jit(sim.init)(jax.random.PRNGKey(8))
    jax.block_until_ready(state.obs)
    data = state.data.replace(qpos=state.data.qpos.at[:, 2].set(2), qvel=jnp.zeros_like(state.data.qvel),
                              qacc_warmstart=jnp.zeros_like(state.data.qacc_warmstart))
    state = state._replace(data=data, delay=jnp.zeros_like(state.delay), push_at=jnp.full_like(state.push_at, 9999), scale=jnp.asarray(1., jnp.float32))
    cfg = g1.Cfg(num_envs=n, terrain=terrain, dr='none', fixed_delay=0, push=False, penalty_scale=1, observation_noise=False)
    env = g1.G1Velocity(cfg, 'cuda:0')
    def put(dst, src):
        dst.copy_(torch.as_tensor(np.asarray(src).copy(), device='cuda'))
    for key in ('body_mass', 'body_inertia', 'body_ipos', 'geom_friction'):
        put(env.model_tensors[key], getattr(state.world, key))
    for key, value in [('qpos', state.data.qpos), ('qvel', state.data.qvel), ('warm', state.data.qacc_warmstart),
                       ('kp', state.kp), ('kd', state.kd), ('last', state.a_last), ('cmd', state.cmd), ('phase', state.phase),
                       ('freq', state.freq), ('offset', state.offset), ('t', state.t), ('delay', state.delay)]:
        put(getattr(env, key), value)
    step = jax.jit(sim.step)
    for i in range(8):
        action = np.zeros((n, 29), np.float32) if i < 4 else (np.sin(np.arange(n * 29).reshape(n, 29) * .11 + i) * .1).astype(np.float32)
        state, tr = step(state._replace(scale=jnp.asarray(1., jnp.float32)), jnp.asarray(action))
        jax.block_until_ready(tr.reward)
        od, reward, done, info = env.step(torch.as_tensor(action, device='cuda'))
        torch.cuda.synchronize()
        expected_critic = np.asarray(state.critic)
        expected_actor = np.concatenate((expected_critic[:, :32], expected_critic[:, 35:]), -1)
        actor, critic = od['obs'].cpu().numpy(), od['priv'].cpu().numpy()
        np.testing.assert_allclose(actor, expected_actor, rtol=1e-4, atol=5e-6)
        np.testing.assert_allclose(critic, expected_critic, rtol=1e-4, atol=5e-6)
        for actual, expected in ((actor, expected_actor), (critic, expected_critic)):
            relative = np.linalg.norm(actual - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
            assert (relative < 1e-4).all()
        np.testing.assert_array_equal(done.cpu().numpy(), np.asarray(tr.terminated | tr.truncated))
        for j, name in enumerate(xs.TERMS):
            np.testing.assert_allclose(info['terms'][name].cpu().numpy(), np.asarray(tr.parts[:, j]), rtol=1e-4, atol=1e-7, err_msg=name)
        np.testing.assert_allclose(reward.cpu().numpy(), np.asarray(tr.reward), rtol=1e-4, atol=1e-6)

    # Advance to an actual termination, then replay its exact pre-step state in
    # the reference. Contact trajectories themselves are not expected to stay
    # bit-identical after impact.
    for _ in range(250):
        keys = ('qpos', 'qvel', 'warm', 'last', 'kp', 'kd', 'cmd', 'phase', 'freq', 'offset', 't', 'delay')
        before = {key: getattr(env, key).clone() for key in keys}
        _, _, _, info = env.step(torch.zeros((n, 29), device='cuda'))
        if info['fall'].any(): break
    else:
        pytest.fail('the contact-termination replay did not reach a fall')
    as_jax = lambda value: jnp.asarray(value.detach().cpu().numpy())
    data = state.data.replace(qpos=as_jax(before['qpos']), qvel=as_jax(before['qvel']), qacc_warmstart=as_jax(before['warm']))
    state = state._replace(data=data, a_last=as_jax(before['last']), kp=as_jax(before['kp']), kd=as_jax(before['kd']),
                           cmd=as_jax(before['cmd']), phase=as_jax(before['phase']), freq=as_jax(before['freq']),
                           offset=as_jax(before['offset']), t=as_jax(before['t']), delay=as_jax(before['delay']), scale=jnp.asarray(1., jnp.float32))
    _, tr = step(state, jnp.zeros((n, 29), jnp.float32))
    np.testing.assert_array_equal(info['fall'].cpu().numpy(), np.asarray(tr.terminated))
