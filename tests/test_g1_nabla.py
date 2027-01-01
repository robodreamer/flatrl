"""Tests of the optional NablaEngine backend (task_g1_velocity_nabla + algo_nablapo). Skipped without the extra or a GPU,
except the import test, which must pass everywhere."""
import os
import subprocess
import sys
import tempfile

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_import_without_extra():
    code = ("import sys; sys.modules['nablaengine'] = None\n"
            "import rl, task_g1_velocity_nabla as t, algo_nablapo\n"
            "try:\n    t.engine()\nexcept ImportError as e:\n    assert 'flatrl[nabla]' in str(e); print('HINT OK')\n")
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert 'HINT OK' in r.stdout, r.stderr


try:
    import nablaengine  # noqa: F401
    HAVE = torch.cuda.is_available()
except ImportError:
    HAVE = False
need = pytest.mark.skipif(not HAVE, reason='needs flatrl[nabla] and a CUDA GPU')


def make(n=8, **kw):
    import task_g1_velocity_nabla as t
    cfg = t.Cfg(num_envs=n, **kw); return t, t.G1VelocityNabla(cfg, 'cuda')


@need
def test_gradient_matches_finite_differences():
    t, env = make(4, reset_noise=False, dr='none', push=False, observation_noise=False, fixed_delay=0)
    for _ in range(25): env.step(torch.zeros(4, 29, device='cuda'))   # settle onto the ground
    env.detach(); q, v, w = env.qpos.clone(), env.qvel.clone(), env.warm.clone()
    torch.manual_seed(0); wq, wv = torch.randn(4, 36, device='cuda'), torch.randn(4, 35, device='cuda')
    u0 = env.ctrl(torch.zeros(4, 29, device='cuda'))
    L = lambda u: ((env.physics(q, v, w, u)[0] * wq).sum() + (env.physics(q, v, w, u)[1] * wv).sum())
    u = u0.clone().requires_grad_(True); out = env.physics(q.requires_grad_(True), v, w, u)
    g, gq = torch.autograd.grad((out[0] * wq).sum() + (out[1] * wv).sum(), (u, q))
    q = q.detach()
    for k in range(3):
        d = torch.randn_like(u0); d /= d.norm(); eps = 1e-3
        with torch.no_grad(): fd = (L(u0 + eps * d) - L(u0 - eps * d)) / (2 * eps)
        an = (g * d).sum()
        assert abs(fd - an) <= 0.02 * abs(an) + 1e-2, (k, fd.item(), an.item())
    assert torch.isfinite(gq).all()


@need
def test_packing_round_trip():
    t, env = make(8)
    for _ in range(5): env.step(0.1 * torch.randn(8, 29, device='cuda'))
    s = env.pack_state(); a = 0.1 * torch.randn(8, 29, device='cuda')
    env.step(a); q1, v1 = env.qpos.clone(), env.qvel.clone(); env.unpack_state(s); assert torch.equal(env.pack_state(), s)
    env.step(a); assert torch.equal(env.qpos, q1) and torch.equal(env.qvel, v1)   # same packed state + action -> bitwise the same next physics state
    x = 2 * torch.rand(8, 29, device='cuda') - 1
    assert torch.allclose(env.action_of_ctrl(env.ctrl(x)), x, atol=1e-5)
    import numpy as np
    E = t.engine(); n = 8
    ms, ad, co, kp, kd = torch.rand(n, 9, device='cuda') + .5, torch.rand(n, device='cuda'), torch.rand(n, 3, device='cuda') * .1, torch.rand(n, 29, device='cuda') + .5, torch.rand(n, 29, device='cuda') + .5
    mine = env.pack_params(ms, ad, co, kp, kd).cpu().numpy()
    d = {k: np.asarray(v, np.float32) for k, v in E['defaults'].items()}
    bi = np.repeat(d['body_inertial'][None], n, 0); bi[..., 0] *= ms.cpu().numpy(); bi[..., 1:4] *= ms.cpu().numpy()[..., None]
    tm = d['torso_mass'][None] + ad.cpu().numpy()[:, None]
    ref = E['P'].pack(E['m'].nv, body_inertial=bi, torso_mass=tm, torso_inertia=d['torso_inertia'][None] * tm / d['torso_mass'][None],
                      actuator_kp=d['actuator_kp'][None] * kp.cpu().numpy(), actuator_kv=d['actuator_kv'][None] * kd.cpu().numpy())
    assert np.allclose(mine[:, 3:], ref, rtol=1e-6, atol=1e-7) and np.allclose(mine[:, :3], co.cpu().numpy())


@need
def test_replay_restores_other_worlds_and_their_reset_parameters():
    _, env = make(8, push=False)
    env.step(torch.zeros(8, 29, device='cuda'))
    pick = torch.tensor([3, 3, 2, 6, 1, 7, 0, 4], device='cuda')
    state = env.pack_state()[pick]
    params = {k: v[pick] for k, v in env.params.items()}
    env.unpack_state(state)
    assert torch.equal(env.pack_state(), state)
    assert all(torch.equal(env.params[k], v) for k, v in params.items())
    mask = torch.ones(8, dtype=torch.bool, device='cuda')
    env._reset_states(mask)
    assert torch.equal(env.com, env.pack_params(params['mass_scale'], params['torso_added_mass'],
                                               params['torso_com_offset'], env.kp, env.kd))


@need
def test_linear_tracking_reward_is_additive_and_configurable():
    t, legacy = make(2, dr='none', push=False, reset_noise=False, fixed_delay=0)
    _, shaped = make(2, dr='none', push=False, reset_noise=False, fixed_delay=0,
                     rew=t.Rew(alive=1., tracking_lin_l1=2., tracking_yaw_l1=1.5))
    cmd = torch.tensor([[3., 4., -2.], [-6., 8., 4.]], device='cuda')
    a = torch.zeros(2, 29, device='cuda')
    shaped.cmd = legacy.cmd = cmd
    _, old_reward, _, old = legacy.step(a)
    _, new_reward, _, new = shaped.step(a)
    lin = -t.DT * 2. * old['v_err']
    yaw = -t.DT * 1.5 * (cmd[:, 2] - shaped.robot().w[:, 2]).abs()
    assert 'tracking_lin_l1' not in old['terms'] and 'tracking_yaw_l1' not in old['terms']
    assert torch.equal(new['terms']['tracking_lin_vel'], old['terms']['tracking_lin_vel'])
    assert torch.equal(new['terms']['tracking_ang_vel'], old['terms']['tracking_ang_vel'])
    assert torch.allclose(new['terms']['tracking_lin_l1'], lin)
    assert torch.allclose(new['terms']['tracking_yaw_l1'], yaw)
    assert torch.allclose(new_reward, old_reward - t.DT * 9. + lin + yaw)


@need
def test_reset_only_masked_envs():
    t, env = make(8)
    for _ in range(10): env.step(0.2 * torch.randn(8, 29, device='cuda'))
    before = env.pack_state(); mask = torch.tensor([1, 0, 1, 0, 0, 0, 0, 1], dtype=torch.bool, device='cuda')
    env._reset_states(mask); after = env.pack_state()
    assert torch.equal(after[~mask], before[~mask])
    assert torch.allclose(env.qpos[mask, 2], torch.full((3,), .8, device='cuda')) and (env.qvel[mask, 6:] == 0).all()
    assert (env.t[mask] == 0).all() and (env.last[mask] == 0).all() and (env.qpos[mask, 3] == 1).all()
    lo, hi = torch.tensor(t.Q0, device='cuda') * .5, torch.tensor(t.Q0, device='cuda') * 1.5
    assert ((env.qpos[mask, 7:] >= torch.minimum(lo, hi) - 1e-6) & (env.qpos[mask, 7:] <= torch.maximum(lo, hi) + 1e-6)).all()
    # a fall resets that env inside step
    env.qpos = torch.where(mask[:, None], env.qpos * torch.tensor([1, 1, 0.3] + [1] * 33, device='cuda'), env.qpos); env._kin = None
    _, _, done, info = env.step(torch.zeros(8, 29, device='cuda'))
    assert info['fall'][mask].all() and (env.t[mask] == 0).all() and (env.t[~mask] > 0).all()


@need
@pytest.mark.parametrize('replay_rows', [0, 3])
def test_learner_smoke_and_eval(replay_rows):
    import algo_nablapo as A
    from common import Run
    t, env = make(64)
    cfg = A.Cfg(iters=3, horizon=8, tgt_batch=512, critic_batch=512, eval_every=100,
                replay_rows=replay_rows, collect_steps=2)
    run = Run(tempfile.mkdtemp(), 'nabla_smoke', {'task_name': 'g1_velocity_nabla'}, '', ROOT)
    out = A.train(env, cfg, None, run, lambda c: {})
    rows = [__import__('json').loads(x) for x in open(run.path('metrics.jsonl'))]
    assert all(torch.isfinite(torch.tensor([r['J'], r['tgt_loss'], r['critic_loss']])).all() for r in rows if 'J' in r)
    assert rows[0]['collector_steps'] == (2 * 64 if replay_rows else 0)
    ctrl = A.load(run.path('ckpt', 'last.pt'), env, None, 'cuda')
    led = t.evaluate(ctrl, t.Cfg(), t.CONDITIONS['grid_nodr'], device='cuda')
    assert led['episodes'] == 15 and set(led['action_stages']) == {'request', 'clipped', 'filtered', 'delivered', 'applied'} and out['env_steps'] == 3 * 8 * 64
