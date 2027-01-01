"""Fast tests (run: pytest -q  or  python tests/test_flatrl.py). Each test is independent and < 5 s on GPU."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # run as a script or under pytest
import torch

import common
import task_wheeled_pendulum as T


def dev():
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_overrides_and_unknown_key_message():
    c = common.apply_overrides(T.Cfg(), {"rew.vel": "2", "push.force": "40,80", "fix.mass": "1.5", "dr": "holdout"})
    assert c.rew.vel == 2.0 and c.push.force == (40.0, 80.0) and c.fix.mass == 1.5 and c.dr == "holdout"
    try: common.apply_overrides(T.Cfg(), {"rew.nope": 1})
    except KeyError as e: assert "valid" in str(e) and "vel" in str(e)
    else: raise AssertionError("unknown key must raise")


def test_action_chain_bounds_and_rate_limit():
    c = T.Cfg(); c.num_envs = 64; c.act.rate_limit = 0.1; env = T.WheeledPendulum(c, dev()); env.reset()
    prev = torch.zeros(64, device=env.device)
    for _ in range(20):
        _, _, d, info = env.step(torch.full((64,), 5.0, device=env.device)); s = info["stages"]
        assert s["clipped"].max() <= 1.0 and s["filtered"].max() <= 1.0 + 1e-6
        assert (s["filtered"] - prev).abs().max() <= 0.1 + 1e-6, "rate limit violated"; prev = s["filtered"] * (~d)   # env.prev_a is zeroed on reset


def test_torque_speed_envelope_limits_applied_torque():
    c = T.Cfg(); c.num_envs = 64; c.act.w_free = 25.0; env = T.WheeledPendulum(c, dev()); env.reset(); env.s[:, 2] = 1.0   # 10 rad/s wheel -> 60% limit
    _, _, _, info = env.step(torch.ones(64, device=env.device)); assert info["tau"].abs().max() <= 0.62 * c.act.tau_max


def test_dr_sets_are_separate_and_logged():
    for name in ("train", "holdout"):
        c = T.Cfg(); c.num_envs = 512; c.dr = name; env = T.WheeledPendulum(c, dev()); env.reset(); r = T.DRS[name]
        assert env.par["mass"].min() >= r.mass[0] - 1e-5 and env.par["mass"].max() <= r.mass[1] + 1e-5
        assert env.lat.min() >= r.latency[0] and env.lat.max() <= r.latency[1]
    assert T.DRS["train"].mass != T.DRS["holdout"].mass


def test_priv_dim_matches_obs_for_any_par_names():
    c = T.Cfg(); c.num_envs = 8; env = T.WheeledPendulum(c, dev()); od = env.reset()
    assert od["priv"].shape[1] == env.priv_dim and od["obs"].shape[1] == env.obs_dim


def test_common_py_stays_under_budget():
    assert sum(1 for _ in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common.py"))) <= 250, "common.py budget exceeded: move the code into the task/algo file that needs it"


def test_reward_terms_sum_to_total():
    c = T.Cfg(); c.num_envs = 32; env = T.WheeledPendulum(c, dev()); env.reset(); _, rew, _, info = env.step(torch.zeros(32, device=env.device))
    W = c.rew; tot = sum(getattr(W, k) * v for k, v in info["terms"].items())
    assert torch.allclose(tot, rew, atol=1e-5)


def test_mjcf_and_scenario_script():
    try:
        import mujoco
    except ImportError:
        return                                     # viewer extra not installed: skip
    c = T.Cfg(); m = mujoco.MjModel.from_xml_string(T.mjcf(c)); assert m.nq == 3 and m.nu == 1 and m.nmocap == 1
    env = T.scenario_env(c, "push_latency", "cpu"); env.reset(); sc = T.script(env, 2.6, "push_latency")
    assert sc["push"] == 50.0 and sc["v_ref"] == 0.8 and env.lat[0] == 2 and float(env.F[0]) == 50.0


def test_expert_parity_nominal():
    c = T.train_cfg(); ex = T.make_expert(c, dev())
    led = T.evaluate(lambda od, env: ex.act(env.expert_state(True)), c, T.CONDITIONS["nominal"], n=512, device=dev())
    assert led["success"] >= 0.98


def test_old_task_name_wip_alias_still_resolves():
    import json
    import subprocess
    import tempfile

    import rl

    assert rl.task_name("wip") == "wheeled_pendulum" and rl.task_name("wheeled_pendulum") == "wheeled_pendulum"
    assert rl.TASKS[rl.task_name("wip")] is rl.task_wheeled_pendulum
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for verb in ("train", "eval"):   # the CLI accepts the old name and lists it in --help
        out = subprocess.run([sys.executable, os.path.join(repo, "rl.py"), verb, "--help"], capture_output=True, text=True, check=True).stdout
        assert "wip" in out and "alias" in out
    bad = subprocess.run([sys.executable, os.path.join(repo, "rl.py"), "train", "--task", "nope"], capture_output=True, text=True)
    assert bad.returncode != 0 and "invalid choice" in bad.stderr
    with tempfile.TemporaryDirectory() as d:   # a run saved by v0.1.0 records task_name "wip"; eval/render resolve it through the alias
        json.dump({"task_name": "wip", "algo_name": "ppo"}, open(os.path.join(d, "config.json"), "w"))
        json.dump({"status": "ok"}, open(os.path.join(d, "results.json"), "w"))
        cfg = common.load_run(d)["config"]
        assert rl.TASKS[rl.task_name(cfg.get("task_name", "wheeled_pendulum"))] is rl.task_wheeled_pendulum


def test_cli_reference_matches_argparse():
    import rl
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    text = open(os.path.join(repo, "docs", "cli.md"), encoding="utf-8").read()
    parser = rl.build_parser()
    verbs = []
    for action in parser._actions:
        if isinstance(getattr(action, "choices", None), dict):
            verbs = list(action.choices)
            parsers = action.choices
            break
    assert verbs, "argparse subcommands missing"
    for verb in verbs:
        assert f"python rl.py {verb}" in text, verb
        for opt in parsers[verb]._actions:
            for flag in opt.option_strings:
                if flag.startswith("--") and flag != "--help":
                    assert flag in text, f"{verb} {flag} missing from docs/cli.md"


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"): t = time.time(); f(); print(f"ok  {k}  {time.time() - t:.1f}s")
