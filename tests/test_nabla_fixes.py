import torch

import algo_ppo


def test_truncation_bootstrap_adds_terminal_value_only_there():
    T, N = 4, 3
    rew = torch.ones(T, N); val = torch.full((T, N), 0.5); last_v = torch.full((N,), 0.7)
    done = torch.zeros(T, N); done[1, 0] = 1; done[2, 1] = 1          # env 0 truncates at t=1, env 1 falls at t=2
    boot = torch.zeros(T, N); boot[1, 0] = 0.99 * 2.0                  # terminal V = 2.0 on the truncation
    a = algo_ppo.gae(rew, val, done, boot, last_v, 0.99, 0.95)
    a0 = algo_ppo.gae(rew, val, done, torch.zeros(T, N), last_v, 0.99, 0.95)
    assert torch.allclose(a[1, 0], a0[1, 0] + 0.99 * 2.0)             # truncation: terminal value bootstrapped
    assert torch.allclose(a[2, 1], a0[2, 1])                          # fall: no bootstrap
    assert torch.allclose(a[:, 2], a0[:, 2])                          # untouched env identical
    assert torch.allclose(a[0, 0], a0[0, 0] + 0.99 * 0.95 * 0.99 * 2.0)   # earlier step in the same episode sees it through the GAE trace
    assert torch.allclose(a[2, 0], a0[2, 0])                          # after the reset the new episode is unaffected (trace cut)


def test_obs_norm_running_stats_roundtrip():
    rms = algo_ppo.RMS(3); x = torch.randn(5000, 3) * 4 + 2; rms.update(x)
    assert torch.allclose(rms.mean, x.mean(0), atol=0.05)
    z = rms(x); assert z.mean(0).abs().max() < 0.05 and (z.std(0) - 1).abs().max() < 0.05
    cfg = algo_ppo.Cfg(obs_norm=True); ac = algo_ppo.AC(5, 6, cfg, 2)
    sd = ac.state_dict(); assert "obs_rms.mean" in sd and "priv_rms.var" in sd
    ac2 = algo_ppo.AC(5, 6, cfg, 2); ac2.load_state_dict(sd)
    assert torch.equal(ac2.obs_rms.mean, ac.obs_rms.mean)


def _fake_env(timeout_every=0):
    class Env:
        device = "cpu"; num_envs = 8; obs_dim = 6; priv_dim = 7; action_dim = 3
        def __init__(self): self.k = 0
        def _od(self): return {"obs": torch.randn(8, 6) * 30 + 100, "priv": torch.randn(8, 7) * 0.01 - 5}   # badly scaled on purpose
        def reset(self): return self._od()
        def expert_state(self, measured): return torch.zeros(8, 3)
        def step(self, a):
            self.k += 1; done = torch.zeros(8, dtype=torch.bool); inf = {"terms": {}}
            if timeout_every and self.k % timeout_every == 0:
                done[:3] = True; inf.update(timeout=done.clone(), fall=torch.zeros(8, dtype=torch.bool), terminal_priv=torch.randn(8, 7))
            return self._od(), -a.square().sum(-1), done, inf
    class Expert:
        def act(self, state): return torch.zeros_like(state)
    return Env(), Expert()


def _run(tmp_path, cfg, env, expert):
    logs = []
    class Run:
        def path(self, *parts): return str(tmp_path.joinpath(*parts))
        def log(self, *a, **kw): logs.append(kw)
    (tmp_path / "ckpt").mkdir(exist_ok=True)
    algo_ppo.train(env, cfg, expert, Run(), lambda c: {})
    return logs


def test_obs_norm_ppo_update_sees_same_logprobs_as_rollout(tmp_path):
    """Regression: update used to normalize already-normalized obs (and rollout acted before the stats update), so KL at the first minibatch was huge."""
    torch.manual_seed(0); env, expert = _fake_env()
    cfg = algo_ppo.Cfg(iters=3, steps=8, epochs=2, minibatches=2, obs_norm=True, init_log_std=0.0, eval_every=1)
    logs = _run(tmp_path, cfg, env, expert)
    assert all(l["kl0"] < 1e-4 for l in logs), [l["kl0"] for l in logs]


def test_truncation_bootstrap_fires_and_is_counted(tmp_path):
    torch.manual_seed(0); env, expert = _fake_env(timeout_every=2)
    cfg = algo_ppo.Cfg(iters=2, steps=8, epochs=1, minibatches=1, trunc_bootstrap=True, obs_norm=True, eval_every=1)
    logs = _run(tmp_path, cfg, env, expert)
    assert logs[-1]["trunc_boot_total"] == 3 * (8 // 2) * 2          # 3 envs x 4 timeouts per rollout x 2 iterations
