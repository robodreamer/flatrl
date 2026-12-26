import torch

import algo_ppo


def test_vector_ppo_train_save_load(tmp_path):
    class Env:
        device = "cpu"
        num_envs = 4
        obs_dim = 100
        priv_dim = 103
        action_dim = 29

        def reset(self):
            return {"obs": torch.zeros(4, 100), "priv": torch.zeros(4, 103)}

        def expert_state(self, measured):
            return torch.zeros(4, 29)

        def step(self, action):
            assert action.shape == (4, 29)
            return self.reset(), -action.square().sum(-1), torch.zeros(4, dtype=torch.bool), {"terms": {}}

    class Expert:
        def act(self, state):
            return torch.zeros_like(state)

    class Run:
        def path(self, *parts):
            return str(tmp_path.joinpath(*parts))

        def log(self, *args, **kwargs):
            pass

    (tmp_path / "ckpt").mkdir()
    env, expert = Env(), Expert()
    cfg = algo_ppo.Cfg(iters=1, steps=2, epochs=1, minibatches=1)
    algo_ppo.train(env, cfg, expert, Run(), lambda controller: {})
    ctrl = algo_ppo.load(str(tmp_path / "ckpt" / "last.pt"), env, expert, "cpu")
    assert ctrl(env.reset(), env).shape == (4, 29)
