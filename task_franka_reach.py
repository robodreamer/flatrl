"""Panda pose tracking on MuJoCo Warp with a damped differential-IK baseline."""
import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from common import StageLog, refresh_subtree_mass, tail

HOME = (0., -.45, 0., -2.15, 0., 1.75, .78, .04, .04)
GOAL_SPAN = (.36, .27, .26, .25, .3, .25, .32)
ACTION_SCALE = .08
KP = (650, 650, 550, 550, 240, 220, 140)
KD = (32, 32, 27, 27, 11, 10, 7)
POS_TOL = .03
ANG_TOL = .15
SUCCESS_STEPS = 5
DEFAULT_EVAL_N = 240


@dataclass
class Sim:
    dt: float = .005
    decimation: int = 5
    steps: int = 100
    contacts_per_world: int = 96
    constraint_rows: int = 768


@dataclass
class Cfg:
    xml_path: str = field(default_factory=lambda: os.environ.get("FLATRL_PANDA_XML", ""))
    num_envs: int = 512
    seed: int = 0
    sim: Sim = field(default_factory=Sim)
    dr: str = "train"
    backend: str = "warp"
    history: int = 2
    strong_push: bool = True
    eval_train_n: int = DEFAULT_EVAL_N


# Each holdout scale lies outside the training interval.
DR = {
    "mass": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "damping": ((.75, 1.25), ((.50, .72), (1.28, 1.65))),
    "friction": ((.75, 1.25), ((.45, .72), (1.28, 1.75))),
    "gain": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
}
NOISE = {"none": (0., 0.), "train": (.001, .004), "holdout": (.006, .012)}
DELAYS = {"none": (0, 1), "train": (0, 2), "holdout": (2, 4)}
CONDITIONS = {name: dr for name, dr in (("nominal", "none"), ("train_dr", "train"), ("holdout_dr", "holdout"))}
ERR_KEY = "pos_error"
TRAIN_CONDITION = "train_dr"
TRAIN_EVAL_ONLY = True
PROGRESS_SCENARIO = "nominal"


def make_model(cfg):
    import mujoco as mj

    path = Path(cfg.xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Set FLATRL_PANDA_XML or task.xml_path to Menagerie panda.xml (got {cfg.xml_path!r})")
    spec = mj.MjSpec.from_file(str(path))
    spec.body("hand").add_site(name="tcp", pos=[0, 0, .1034], size=[.012], rgba=[0, .7, 1, .5])
    spec.worldbody.add_light(pos=[.1, -.6, 1.8], dir=[0, .4, -1])
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, .1],
                            rgba=[.23, .27, .31, 1], contype=0, conaffinity=0)
    model = spec.compile()
    model.opt.timestep = cfg.sim.dt
    model.opt.iterations = 8
    model.actuator_gainprm[:7, 0] = KP
    model.actuator_biasprm[:7, 1] = -np.array(KP)
    model.actuator_biasprm[:7, 2] = -np.array(KD)
    model.body_gravcomp[1:] = 1.
    # The Menagerie model's default joint frictionloss is zero. Supply a small
    # nonzero nominal value so the friction DR axis actually affects dynamics.
    model.dof_frictionloss[:7] = .08
    return model


@lru_cache(maxsize=4)
def goal_bank(xml_path, count, seed):
    import mujoco as mj

    model = make_model(Cfg(xml_path=xml_path))
    data = mj.MjData(model)
    site = model.site("tcp").id
    goals = []
    for offset in np.random.default_rng(seed).uniform(-1, 1, (count, 7)) * GOAL_SPAN:
        data.qpos[:] = HOME
        data.qpos[:7] += offset
        mj.mj_kinematics(model, data)
        goals.append(np.r_[data.site_xpos[site], data.site_xmat[site]])
    return np.asarray(goals, dtype=np.float32)


def pose_error(position, rotation, goal):
    target = goal[:, 3:].reshape(-1, 3, 3)
    rel = target @ rotation.transpose(1, 2)
    axis_sin = .5 * torch.stack((rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]), -1)
    sin = axis_sin.norm(dim=-1)
    cos = .5 * (rel.diagonal(dim1=1, dim2=2).sum(-1) - 1)
    angle = torch.atan2(sin, cos)
    return goal[:, :3] - position, axis_sin * (angle / sin.clamp_min(1e-7))[:, None], angle


def encoder_chain(model, site):
    import mujoco as mj

    data = mj.MjData(model)
    data.qpos[:7] = 0.
    mj.mj_kinematics(model, data)
    bodies = model.jnt_bodyid[:7]
    world = np.broadcast_to(np.eye(4), (8, 4, 4)).copy()
    world[:7, :3, :3] = data.xmat[bodies].reshape(7, 3, 3)
    world[:7, :3, 3] = data.xpos[bodies]
    world[7, :3, 3] = data.site_xpos[site]
    return np.linalg.inv(np.concatenate((np.eye(4)[None], world[:-1]))) @ world


def sample_scale(env, name):
    shape = (env.num_envs, 1)
    train, (low, high) = DR[name]
    if env.cfg.dr == "none":
        return torch.ones(shape, device=env.device)
    if env.cfg.dr == "train":
        return env.uniform(shape, *train)
    return torch.where(env.uniform(shape, 0, 1) < .5, env.uniform(shape, *low), env.uniform(shape, *high))


class PandaReach:
    action_dim = 7

    def __init__(self, cfg, device, evaluation=False, fixed=False):
        import mujoco_warp as mw
        import warp as wp

        if not str(device).startswith("cuda"):
            raise ValueError("franka_reach requires CUDA for MuJoCo Warp")
        if cfg.dr not in NOISE or cfg.history < 1:
            raise ValueError(f"Invalid dr or history: {cfg.dr}, {cfg.history}")
        self.cfg, self.device, self.num_envs = cfg, device, cfg.num_envs
        self.evaluation, self.fixed = evaluation, fixed
        self.max_steps = cfg.sim.steps
        self.ctrl_dt = cfg.sim.dt * cfg.sim.decimation
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        self.m, self.wp, self.mw = make_model(cfg), wp, mw
        self.site = self.m.site("tcp").id
        n = cfg.num_envs
        wp.init()
        self.physics_stream = wp.Stream(device=device)
        self.torch_physics_stream = torch.cuda.ExternalStream(self.physics_stream.cuda_stream, device=device)
        varying = ("body_mass", "body_subtreemass", "body_inertia", "dof_damping", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm")
        with self.scope():
            self.wm = mw.put_model(self.m, {key: n for key in varying})
            self.wd = mw.make_data(self.m, nworld=n, nconmax=cfg.sim.contacts_per_world, njmax=cfg.sim.constraint_rows)
            self.force_samples = wp.zeros((cfg.sim.decimation, n, self.m.nu), dtype=wp.float32, device=device)
            self.row_samples = wp.zeros((cfg.sim.decimation, n), dtype=wp.int32, device=device)
        self.qpos, self.qvel, self.ctrl = (wp.to_torch(getattr(self.wd, key)) for key in ("qpos", "qvel", "ctrl"))
        self.warm, self.force, self.push = (wp.to_torch(getattr(self.wd, key)) for key in ("qacc_warmstart", "actuator_force", "qfrc_applied"))
        self.pos, self.rot = wp.to_torch(self.wd.site_xpos)[:, self.site], wp.to_torch(self.wd.site_xmat)[:, self.site]
        self.anchors = wp.to_torch(self.wd.xanchor)[:, :7]
        self.axes = wp.to_torch(self.wd.xaxis)[:, :7]
        self.home = self.tensor(HOME)
        self.encoder_chain = self.tensor(encoder_chain(self.m, self.site))
        self.joint_rotation = torch.eye(4, device=device).repeat(n, 8, 1, 1)
        self.lo, self.hi = self.tensor(self.m.jnt_range[:7]).T
        self.limit = self.tensor(self.m.actuator_forcerange[:7, 1])
        self.bank = self.tensor(goal_bank(cfg.xml_path, 15 if fixed else 4096, 123 if evaluation else 413))
        self.params = {name: sample_scale(self, name) for name in DR}
        self.params["noise"] = self.uniform((n, 1), *NOISE[cfg.dr])
        self.params["delay"] = torch.randint(*DELAYS[cfg.dr], (n, 1), device=device, generator=self.gen)
        self.apply_dr()
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.goal = torch.zeros((n, 12), device=device)
        self.actions = torch.zeros((n, 4, 7), device=device)
        self.history = torch.zeros((n, cfg.history, 27), device=device)
        self.sampled_rows = wp.to_torch(self.row_samples)
        self.sampled_force = wp.to_torch(self.force_samples)[:, :, :7]
        self.graph = None
        od = self.reset()
        self.obs_dim = od["obs"].shape[-1]
        self.priv_dim = od["priv"].shape[-1]

    def scope(self):
        # Torch owns the stream and its dependencies, including graph capture.
        return self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False)

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def uniform(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.device)

    def apply_dr(self):
        for model_field, scale in (("body_mass", "mass"), ("body_inertia", "mass"), ("dof_damping", "damping"), ("dof_frictionloss", "friction"),
                             ("actuator_gainprm", "gain"), ("actuator_biasprm", "gain")):
            array = self.wp.to_torch(getattr(self.wm, model_field))
            if scale == "gain":
                array[:, :7] *= self.params[scale][..., None]
            else:
                array *= self.params[scale].reshape(self.num_envs, *([1] * (array.ndim - 1)))
        refresh_subtree_mass(self.wp.to_torch(self.wm.body_mass), self.wp.to_torch(self.wm.body_subtreemass), self.m.body_parentid)

    def kin(self):
        with self.scope():
            self.mw.kinematics(self.wm, self.wd)

    def reset_state(self, mask):
        m = mask[:, None]
        q = self.home.expand(self.num_envs, -1).clone()
        if not self.fixed:
            q[:, :7] += self.uniform((self.num_envs, 7), -.09, .09)
        if self.fixed:
            goal_id = torch.arange(self.num_envs, device=self.device) % len(self.bank)
        else:
            goal_id = torch.randint(len(self.bank), (self.num_envs,), generator=self.gen, device=self.device)
        self.goal.copy_(torch.where(m, self.bank[goal_id], self.goal))
        self.qpos.copy_(torch.where(m, q, self.qpos))
        self.qvel.masked_fill_(m, 0)
        self.warm.masked_fill_(m, 0)
        self.t.masked_fill_(mask, 0)
        self.actions.masked_fill_(m[..., None], 0)

    def reset(self):
        mask = torch.ones_like(self.t, dtype=torch.bool)
        self.reset_state(mask)
        self.kin()
        return self.observe(mask)

    def observe(self, reset):
        p, r, _ = pose_error(self.pos, self.rot, self.goal)
        q = self.qpos[:, :7] - self.home[:7]
        v = self.qvel[:, :7] * .1
        exact = torch.cat((q, v, 4 * p, r, self.actions[:, 0]), -1)
        noisy = exact + torch.cat((self.uniform((self.num_envs, 20), -1, 1) * self.params["noise"],
                                   torch.zeros_like(self.actions[:, 0])), -1)
        shifted = torch.cat((noisy[:, None], self.history[:, :-1]), 1)
        self.history.copy_(torch.where(reset[:, None, None], noisy[:, None], shifted))
        return {"obs": self.history.flatten(1).clone(), "priv": torch.cat((exact, *self.params.values()), -1)}

    def expert_state(self, measured):
        if not measured:
            p, r, _ = pose_error(self.pos, self.rot, self.goal)
            error = torch.cat((p, r), -1)
            axes, anchors, position = self.axes, self.anchors, self.pos
        else:
            frame = self.history[:, 0]
            error = torch.cat((frame[:, 14:17] / 4, frame[:, 17:20]), -1)
            q = frame[:, :7] + self.home[:7]
            rotor = self.joint_rotation
            rotor[:, :7, 0, 0] = rotor[:, :7, 1, 1] = q.cos()
            rotor[:, :7, 1, 0] = q.sin()
            rotor[:, :7, 0, 1] = -rotor[:, :7, 1, 0]
            poses = self.encoder_chain @ rotor
            for stride in (1, 2, 4):
                poses = torch.cat((poses[:, :stride], poses[:, :-stride] @ poses[:, stride:]), 1)
            axes, anchors, position = poses[:, :7, :3, 2], poses[:, :7, :3, 3], poses[:, 7, :3, 3]
        jac = torch.cat((torch.linalg.cross(axes, position[:, None] - anchors), axes), -1).transpose(1, 2)
        return jac, error

    def physics(self):
        width = self.num_envs * self.m.nu
        for index in range(self.cfg.sim.decimation):
            self.mw.step(self.wm, self.wd)
            self.wp.copy(self.force_samples, self.wd.actuator_force, dest_offset=index * width, count=width)
            self.wp.copy(self.row_samples, self.wd.nefc, dest_offset=index * self.num_envs, count=self.num_envs)
        self.mw.kinematics(self.wm, self.wd)

    def step(self, action):
        clipped = action.clamp(-1, 1)
        previous = self.actions[:, 0].clone()
        filtered = previous + (clipped - previous).clamp(-.4, .4)
        self.actions.copy_(torch.cat((filtered[:, None], self.actions[:, :3]), 1))
        applied = self.actions.gather(1, self.params["delay"][:, :, None].expand(-1, 1, 7)).squeeze(1)
        self.ctrl[:, :7] = (self.qpos[:, :7] + ACTION_SCALE * applied).clamp(self.lo, self.hi)
        self.ctrl[:, 7] = 255.
        self.t += 1
        amplitude = 0. if self.cfg.dr == "none" else (5. if self.cfg.strong_push else 2.)
        hit = self.uniform((self.num_envs, 1), 0, 1) < .04
        self.push[:, :7] = self.uniform((self.num_envs, 7), -amplitude, amplitude) * hit
        current = torch.cuda.current_stream(self.device)
        self.torch_physics_stream.wait_stream(current)
        with self.wp.ScopedStream(self.physics_stream, sync_enter=False):
            if self.graph is None:
                self.physics()
                with self.wp.ScopedCapture() as capture:
                    self.physics()
                self.graph = capture.graph
            else:
                self.wp.capture_launch(self.graph)
        current.wait_stream(self.torch_physics_stream)
        force = self.sampled_force.abs()
        p, _, angle = pose_error(self.pos, self.rot, self.goal)
        error = p.norm(dim=-1)
        rate = (filtered - previous).norm(dim=-1)
        joint = ((self.qpos[:, :7] < self.lo - 1e-3) | (self.qpos[:, :7] > self.hi + 1e-3)).any(-1)
        near = (error <= POS_TOL) & (angle <= ANG_TOL)
        terms = {"position": -5 * error, "orientation": -.7 * angle, "near": .4 * near, "rate": -.03 * rate, "joint_limit": -.25 * joint}
        info = {"terms": terms, "pos_error": error, "angle": angle, "near": near, "joint": joint,
                "tau": force.amax((0, 2)), "sat": (force >= self.limit - 1e-3).float().mean((0, 2)), "rate": rate,
                "stages": {"request": action, "clipped": clipped, "filtered": filtered, "delivered": applied, "applied": self.force[:, :7].clone()}}
        done = self.t >= self.max_steps
        if not self.evaluation:
            self.reset_state(done)
            self.kin()
        return self.observe(done), sum(terms.values()), done, info


class DifferentialIK:
    def act(self, state):
        jac, error = state
        damping = .035 ** 2 * torch.eye(6, device=jac.device)
        correction = torch.linalg.solve_ex(jac @ jac.transpose(1, 2) + damping, error[..., None]).result
        delta = (jac.transpose(1, 2) @ correction).squeeze(-1)
        return (.55 / ACTION_SCALE * delta).clamp(-1, 1)


def train_cfg():
    return Cfg()


def make_env(cfg, device):
    if cfg.backend == "nabla":
        return NablaReach(cfg, device)
    if cfg.backend != "warp":
        raise ValueError(f"Invalid franka_reach backend: {cfg.backend}")
    return PandaReach(cfg, device)


def make_expert(cfg, device):
    return DifferentialIK()


@torch.no_grad()
def evaluate(ctrl, base, cond, n=240, seed=123, device="cuda", stages=True):
    fixed = cond == "none"
    n = 15 if fixed else n
    cfg = replace(base, dr=cond, num_envs=n, seed=seed, strong_push=False)
    env = PandaReach(cfg, device, evaluation=True, fixed=fixed)
    od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
    joint = torch.zeros(n, device=device)
    peak, saturations, rates = [], [], []
    term_sum = {}
    stage_log = StageLog()
    peak_rows = torch.zeros((), dtype=torch.int32, device=device)
    streak = torch.zeros_like(env.t)
    first = torch.full_like(streak, -1)
    for step in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        joint += info["joint"]
        torch.maximum(peak_rows, env.sampled_rows.max(), out=peak_rows)
        peak.append(info["tau"])
        saturations.append(info["sat"])
        rates.append(info["rate"])
        streak = torch.where(info["near"], streak + 1, 0)
        first = torch.where((first < 0) & (streak >= SUCCESS_STEPS), step + 1, first)
        for name, value in info["terms"].items():
            term_sum[name] = term_sum.get(name, 0.) + value.mean()
        if stages:
            for name, value in info["stages"].items():
                stage_log.add(name, value, torch.ones_like(value), env.limit - 1e-3 if name == "applied" else .999)
    error, angle = info["pos_error"], info["angle"]
    success = streak >= SUCCESS_STEPS
    worst = error.argmax().item()
    tau, sat, rate = map(torch.stack, (peak, saturations, rates))
    position = tail(error)
    angular = tail(angle)
    time_to_success = tail(first[success] * env.ctrl_dt) if success.any() else None
    worst_params = {key: value[worst].item() for key, value in env.params.items()}
    worst_params["goal"] = env.goal[worst].tolist()
    return {"n": n, "seed": seed, "success": success.float().mean().item(), "success_count": success.sum().item(),
            "violation_rate": (joint > 0).float().mean().item(), "joint_limit_violation_rate": (joint > 0).float().mean().item(),
            "joint_limit_step_rate": (joint / env.max_steps).mean().item(), "peak_tau": tail(tau.amax(0)),
            "sat_frac": tail(sat.mean(0)), "torque_saturation_rate": sat.mean().item(),
            "act_step_max": tail(rate.amax(0)), "action_rate_p95": torch.quantile(rate.flatten(), .95).item(),
            ERR_KEY: position, "angle_error": angular, "time_to_success": time_to_success,
            "reward_terms": {key: (value / env.max_steps).item() for key, value in term_sum.items()},
            "worst_episode": {"index": worst, ERR_KEY: error[worst].item(), "params": worst_params},
            "extra": {"err_p50": position["p50"], "constraint_rows_max": peak_rows.item(), "angle_p50": angular["p50"], "angle_p95": angular["p95"]},
            **({"stages": stage_log.summary()} if stages else {})}


def eval_suite(ctrl, base, conds=None, n=240, seed=123, device="cuda", stages=True):
    return {name: evaluate(ctrl, base, CONDITIONS[name], n, seed, device, stages) for name in (conds or CONDITIONS)}


@torch.no_grad()
def scenario_frames(ctrl, cfg, condition, device, title, size, index=0, seed=123):
    import mujoco as mj
    from PIL import Image, ImageDraw

    dr = CONDITIONS[condition]
    n = 15 if dr == "none" else 240
    env = PandaReach(replace(cfg, dr=dr, num_envs=n, seed=seed, strong_push=False), device, evaluation=True, fixed=dr == "none")
    od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
    qpos, errors, angles, stages = [], [], [], {}
    for _ in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        qpos.append(env.qpos[index].clone())
        errors.append(info["pos_error"][index].item())
        angles.append(info["angle"][index].item())
        for key, value in info["stages"].items():
            stages.setdefault(key, []).append(value[index].tolist())
    m, data = env.m, mj.MjData(env.m)
    goal = env.goal[index].cpu().numpy()
    camera = mj.MjvCamera()
    camera.lookat[:] = [.35, 0, .43]
    camera.azimuth, camera.elevation, camera.distance = 132, -23, 1.55
    frames = []
    with mj.Renderer(m, size[1], size[0]) as renderer:
        for k, q in enumerate(torch.stack(qpos).cpu().numpy()):
            data.qpos[:] = q
            mj.mj_forward(m, data)
            renderer.update_scene(data, camera)
            scene = renderer.scene
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .018),
                            goal[:3].astype(np.float64), np.eye(3).ravel(), np.array([.3, 1., .45, .6], np.float32))
            scene.ngeom += 1
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, size[0], 48), fill=(22, 26, 31))
            draw.text((10, 7), title, fill="white")
            draw.text((10, 26), f"{(k + 1) * env.ctrl_dt:.2f} s    {100 * errors[k]:.1f} cm    {angles[k]:.2f} rad", fill="white")
            frames.append(np.asarray(frame))
    return frames, {"pos_error": errors[-1], "angle_error": angles[-1], "position": errors, "angle": angles, "stages": stages}


@lru_cache(maxsize=2)
def nabla_model(xml_path, timestep):
    import mujoco as mj
    from nablaengine import params, torch_ffi
    from nablaengine.envs.convert import to_engine

    path = Path(xml_path)
    assets = {str(asset.relative_to(path.parent)): asset.read_bytes()
              for asset in (path.parent / "assets").iterdir() if asset.is_file()}
    model = to_engine(path.read_text(), assets).model
    model.opt.timestep = timestep
    model.opt.iterations = 8
    model.actuator_gainprm[:7, 0] = KP
    model.actuator_biasprm[:7, 1] = -np.asarray(KP)
    model.actuator_biasprm[:7, 2] = -np.asarray(KD)
    model.body_gravcomp[1:] = 1.
    model.dof_frictionloss[:7] = .08
    columns = params.PhysicsParams(("body_inertial", "dof_damping", "dof_frictionloss"),
                                   inertial_bodies=tuple(range(1, model.nbody)))
    info = torch_ffi.init(model=model, foot_pairs=[], com_body="link7", params=columns)
    source = make_model(Cfg(xml_path=xml_path))
    data = mj.MjData(source)
    data.qpos[:] = HOME
    mj.mj_kinematics(source, data)
    body, site = source.body("link7").id, source.site("tcp").id
    rot = data.xmat[body].reshape(3, 3)
    tcp_pos = rot.T @ (data.site_xpos[site] - data.xpos[body])
    tcp_rot = rot.T @ data.site_xmat[site].reshape(3, 3)
    return model, torch_ffi, info, columns.defaults(model, [], "link7"), tcp_pos, tcp_rot


class NablaReach:
    """Differentiable training rollouts for the same observations and requests as PandaReach."""
    action_dim = 7
    action_scale = ACTION_SCALE
    scale = 1.

    def __init__(self, cfg, device):
        self.cfg, self.device, self.num_envs = cfg, device, cfg.num_envs
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        self.m, self.ffi, info, defaults, tcp_pos, tcp_rot = nabla_model(cfg.xml_path, cfg.sim.dt)
        self.wrist = self.m.body("link7").id
        self.tcp_pos, self.tcp_rot = self.tensor(tcp_pos), self.tensor(tcp_rot)
        self.bank = self.tensor(goal_bank(cfg.xml_path, 4096, 413))
        self.home = self.tensor(HOME)
        self.lo, self.hi = self.tensor(self.m.jnt_range[:7]).T
        self.limit = self.tensor(self.m.actuator_forcerange[:7, 1])
        n = self.num_envs
        self.params = {name: sample_scale(self, name) for name in DR}
        self.params["noise"] = self.uniform((n, 1), *NOISE[cfg.dr])
        self.params["delay"] = torch.randint(*DELAYS[cfg.dr], (n, 1), device=device, generator=self.gen)
        self.friction = torch.ones(n, device=device)
        self.com = torch.zeros((n, info["com_words"]), device=device)
        for name, (start, width) in info["com_layout"].items():
            short = name.removeprefix("params.")
            if short not in defaults:
                continue
            value = self.tensor(defaults[short]).expand(n, *defaults[short].shape).clone()
            if short == "body_inertial":
                value[..., :4] *= self.params["mass"][..., None]
            else:
                value *= self.params["damping" if short == "dof_damping" else "friction"]
            self.com[:, start:start + width] = value.reshape(n, -1)
        od = self.reset()
        self.obs_dim, self.priv_dim = od["obs"].shape[-1], od["priv"].shape[-1]

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def uniform(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.device)

    def reset(self):
        n = self.num_envs
        self.qpos = self.home.expand(n, -1).clone()
        self.qvel = torch.zeros_like(self.qpos)
        self.warm = torch.zeros_like(self.qvel)
        self.t = torch.zeros(n, dtype=torch.long, device=self.device)
        self.goal = torch.zeros((n, 12), device=self.device)
        self.actions = torch.zeros((n, 4, 7), device=self.device)
        self.history = torch.zeros((n, self.cfg.history, 27), device=self.device)
        reset = torch.ones(n, dtype=torch.bool, device=self.device)
        self.reset_state(reset)
        self.kinematics()
        self.update_obs(reset)
        return self.observe()

    def reset_state(self, mask):
        m = mask[:, None]
        n = self.num_envs
        q = self.home.expand(n, -1).clone()
        q[:, :7] += self.uniform((n, 7), -.09, .09)
        goal_id = torch.randint(len(self.bank), (n,), generator=self.gen, device=self.device)
        self.goal = torch.where(m, self.bank[goal_id], self.goal)
        self.qpos = torch.where(m, q, self.qpos)
        self.qvel = torch.where(m, 0., self.qvel)
        self.warm = torch.where(m, 0., self.warm)
        self.t = torch.where(mask, 0, self.t)
        self.actions = torch.where(m[..., None], 0., self.actions)

    def detach(self):
        for name in ("qpos", "qvel", "warm", "actions", "history", "position", "rotation"):
            setattr(self, name, getattr(self, name).detach())
        self.od = {key: value.detach() for key, value in self.od.items()}

    def kinematics(self, xpos=None, xquat=None):
        if xpos is None:
            _, xpos, xquat, *_ = self.ffi.kinematics(self.qpos.contiguous(), self.qvel.contiguous(), self.com)
        w, x, y, z = xquat[:, self.wrist].unbind(-1)
        rotation = torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
                                2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
                                2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)), -1).reshape(-1, 3, 3)
        self.position = xpos[:, self.wrist] + rotation @ self.tcp_pos
        self.rotation = rotation @ self.tcp_rot

    def privileged(self):
        p, r, _ = pose_error(self.position, self.rotation, self.goal)
        q = self.qpos[:, :7] - self.home[:7]
        frame = torch.cat((q, .1 * self.qvel[:, :7], 4 * p, r, self.actions[:, 0]), -1)
        return frame, torch.cat((frame, *self.params.values()), -1)

    def update_obs(self, reset):
        frame, priv = self.privileged()
        noise = self.uniform((self.num_envs, 20), -1, 1) * self.params["noise"]
        noisy = frame + torch.cat((noise, torch.zeros_like(self.actions[:, 0])), -1)
        shifted = torch.cat((noisy[:, None], self.history[:, :-1]), 1)
        self.history = torch.where(reset[:, None, None], noisy[:, None], shifted)
        self.od = {"obs": self.history.flatten(1), "priv": priv}

    def observe(self):
        return self.od

    def step(self, action, remat=False):
        from torch.utils.checkpoint import checkpoint

        clipped = action.clamp(-1, 1)
        previous = self.actions[:, 0]
        filtered = previous + (clipped - previous).clamp(-.4, .4)
        self.actions = torch.cat((filtered[:, None], self.actions[:, :3]), 1)
        delivered = self.actions.gather(1, self.params["delay"][:, :, None].expand(-1, 1, 7)).squeeze(1)
        target = (self.qpos[:, :7] + ACTION_SCALE * delivered).clamp(self.lo, self.hi)
        tau = self.params["gain"] * (self.tensor(KP) * (target - self.qpos[:, :7]) - self.tensor(KD) * self.qvel[:, :7])
        # Nabla's gain columns require joint transmissions on every motor.
        # Keep the gripper tendon and compensate at the arm's held setpoint.
        equivalent = self.qpos[:, :7] + (tau + self.tensor(KD) * self.qvel[:, :7]) / self.tensor(KP)
        ctrl = torch.cat((equivalent.clamp(self.lo, self.hi), torch.full_like(target[:, :1], 255.)), -1)
        hit = self.uniform((self.num_envs, 1), 0., 1.) < .04
        amplitude = 0. if self.cfg.dr == 'none' else (.10 if self.cfg.strong_push else .04)
        vel = self.qvel + torch.cat((self.uniform((self.num_envs, 7), -amplitude, amplitude) * hit,
                                      torch.zeros_like(self.qvel[:, 7:])), -1)

        def physics(q, v, w, u):
            return self.ffi.step(q, v, w, u, self.friction, self.com, kinematics=True, iterations=8,
                                 substeps=self.cfg.sim.decimation)

        inputs = (self.qpos.contiguous(), vel.contiguous(), self.warm.detach().contiguous(), ctrl.contiguous())
        out = checkpoint(physics, *inputs, use_reentrant=False) if remat and torch.is_grad_enabled() else physics(*inputs)
        self.qpos, self.qvel, self.warm = out[:3]
        self.kinematics(out[4], out[5])
        self.t = self.t + 1
        p, _, angle = pose_error(self.position, self.rotation, self.goal)
        error = p.norm(dim=-1)
        rate = (filtered - previous).norm(dim=-1)
        joint = ((self.qpos[:, :7] < self.lo - 1e-3) | (self.qpos[:, :7] > self.hi + 1e-3)).any(-1)
        near = (error <= POS_TOL) & (angle <= ANG_TOL)
        terms = {"position": -5 * error, "orientation": -.7 * angle, "near": .4 * near, "rate": -.03 * rate, "joint_limit": -.25 * joint}
        timeout = self.t >= self.cfg.sim.steps
        fall = ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
        done = timeout | fall
        info = {"terms": terms, "fall": fall, "timeout": timeout & ~fall, "hazards": (),
                "terminal_priv": self.privileged()[1] if done.any() else None,
                "stages": {"request": action.detach(), "clipped": clipped.detach(), "filtered": filtered.detach(),
                           "delivered": delivered.detach(), "applied": tau.clamp(-self.limit, self.limit).detach()}}
        if done.any():
            self.reset_state(done)
            self.kinematics()
        self.update_obs(done)
        return self.observe(), sum(terms.values()), done, info
