"""Panda cube grasp and lift on MuJoCo Warp with scripted Cartesian control."""
import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from common import StageLog, refresh_subtree_mass, tail

HOME = (0., -.45, 0., -2.15, 0., 1.75, .78, .04, .04)
TABLE_Z = .20
LIFT_HEIGHT = .15
NOMINAL_HALF_SIZE = .020
NOMINAL_MASS = .075
NOMINAL_FRICTION = .9
GRASP_STEPS = 3
CLOSE_S = 1.45
LIFT_S = 2.05
FRAME_DIM = 36
ACTION_SCALE = .08
KP = (650, 650, 550, 550, 240, 220, 140)
KD = (32, 32, 27, 27, 11, 10, 7)
OSC_KP = (220, 220, 220, 160, 160, 160)
OSC_KD = (8, 8, 8, 4, 4, 4)
POS_TOL = .03
SUCCESS_STEPS = 5
DEFAULT_EVAL_N = 240


@dataclass
class Sim:
    dt: float = .0025
    decimation: int = 10
    steps: int = 160
    solver_iterations: int = 24
    contacts_per_world: int = 96
    constraint_rows: int = 768


@dataclass
class Rew:
    goal_weight: float = 1.5
    goal_decay: float = 12.
    hold_weight: float = 0.
    hold_from_s: float = 2.75
    overshoot_weight: float = 0.


@dataclass
class Cfg:
    xml_path: str = field(default_factory=lambda: os.environ.get("FLATRL_PANDA_XML", ""))
    num_envs: int = 512
    seed: int = 0
    sim: Sim = field(default_factory=Sim)
    rew: Rew = field(default_factory=Rew)
    dr: str = "train"
    history: int = 2
    strong_push: bool = True
    eval_train_n: int = DEFAULT_EVAL_N
    preflight: bool = False


# Each holdout scale lies outside the training interval.
DR = {
    "mass": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "damping": ((.75, 1.25), ((.50, .72), (1.28, 1.65))),
    "friction": ((.75, 1.25), ((.45, .72), (1.28, 1.75))),
    "gain": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "object_mass": ((.70, 1.40), ((.40, .65), (1.45, 2.20))),
    "object_friction": ((.78, 1.22), ((.45, .72), (1.28, 1.65))),
    "object_size": ((.87, 1.13), ((.72, .84), (1.16, 1.32))),
}
NOISE = {"none": (0., 0.), "train": (.001, .004), "holdout": (.006, .012)}
DELAYS = {"none": (0, 1), "train": (0, 2), "holdout": (2, 4)}
CONDITIONS = {name: dr for name, dr in (("nominal", "none"), ("train_dr", "train"), ("holdout_dr", "holdout"))}
ERR_KEY = "pos_error"
TRAIN_CONDITION = "train_dr"
TRAIN_EVAL_ONLY = True
PROGRESS_SCENARIO = "nominal"


def make_spec(cfg):
    import mujoco as mj

    path = Path(cfg.xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Set FLATRL_PANDA_XML or task.xml_path to Menagerie panda.xml (got {cfg.xml_path!r})")
    spec = mj.MjSpec.from_file(str(path))
    spec.body("hand").add_site(name="tcp", pos=[0, 0, .1034], size=[.012], rgba=[0, .7, 1, .5])
    spec.delete(spec.key("home"))
    for body in spec.bodies[1:]:
        body.gravcomp = 1.
    for index in range(1, 8):
        spec.joint(f"joint{index}").frictionloss = .08
    spec.worldbody.add_geom(name="table", pos=[.49, 0, TABLE_Z - .035], type=mj.mjtGeom.mjGEOM_BOX,
                            size=[.26, .24, .035], friction=[.45, .005, .0001], rgba=[.31, .36, .44, 1])
    cube = spec.worldbody.add_body(name="cube", pos=[.44, 0, TABLE_Z + NOMINAL_HALF_SIZE])
    cube.add_joint(name="cube_joint", type=mj.mjtJoint.mjJNT_FREE)
    cube.add_geom(name="cube", type=mj.mjtGeom.mjGEOM_BOX, size=[NOMINAL_HALF_SIZE] * 3, mass=NOMINAL_MASS,
                  friction=[NOMINAL_FRICTION, .005, .0001], rgba=[.94, .50, .15, 1])
    spec.worldbody.add_light(pos=[.1, -.6, 1.8], dir=[0, .4, -1])
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, .1],
                            rgba=[.23, .27, .31, 1], contype=0, conaffinity=0)
    return spec


def make_model(cfg):
    model = make_spec(cfg).compile()
    model.opt.timestep = cfg.sim.dt
    model.opt.iterations = cfg.sim.solver_iterations
    model.actuator_gainprm[:7, 0] = KP
    model.actuator_biasprm[:7, 1] = -np.array(KP)
    model.actuator_biasprm[:7, 2] = -np.array(KD)
    model.actuator_gainprm[7, 0] = 40. / 255.
    model.actuator_biasprm[7, 1:3] = [-1000., -12.]
    for name in ("left_finger", "right_finger"):
        model.geom_friction[model.geom_bodyid == model.body(name).id, 0] = .55
    return model


@lru_cache(maxsize=2)
def nominal_inverse_mass(xml_path):
    import mujoco as mj

    model = make_model(Cfg(xml_path=xml_path))
    data = mj.MjData(model)
    data.qpos[:9] = HOME
    mj.mj_forward(model, data)
    matrix = np.zeros((model.nv, model.nv))
    mj.mj_fullM(model, data, matrix)
    return np.linalg.inv(matrix[:7, :7])


def downward_rotation(yaw):
    c, s = yaw.cos(), yaw.sin()
    z, o = torch.zeros_like(yaw), torch.ones_like(yaw)
    return torch.stack((c, s, z, s, -c, z, z, z, -o), -1)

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


class PandaLift:
    action_dim = 8

    def __init__(self, cfg, device, evaluation=False, fixed=False, stress=False):
        import mujoco_warp as mw
        import warp as wp

        if not str(device).startswith("cuda"):
            raise ValueError("franka_lift requires CUDA for MuJoCo Warp")
        if cfg.dr not in NOISE or cfg.history < 1:
            raise ValueError(f"Invalid dr or history: {cfg.dr}, {cfg.history}")
        self.cfg, self.device, self.num_envs = cfg, device, cfg.num_envs
        self.evaluation, self.fixed = evaluation, fixed
        self.max_steps = cfg.sim.steps
        self.ctrl_dt = cfg.sim.dt * cfg.sim.decimation
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        self.m, self.wp, self.mw = make_model(cfg), wp, mw
        self.site = self.m.site("tcp").id
        self.cube = self.m.body("cube").id
        self.cube_geom = self.m.geom("cube").id
        finger_side = np.zeros(self.m.ngeom, dtype=np.int64)
        finger_side[self.m.geom_bodyid == self.m.body("left_finger").id] = 1
        finger_side[self.m.geom_bodyid == self.m.body("right_finger").id] = 2
        self.finger_side = torch.as_tensor(finger_side, device=device)
        n = cfg.num_envs
        wp.init()
        self.physics_stream = wp.Stream(device=device)
        self.torch_physics_stream = torch.cuda.ExternalStream(self.physics_stream.cuda_stream, device=device)
        varying = ("body_mass", "body_subtreemass", "body_inertia", "dof_damping", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm",
                   "geom_size", "geom_aabb", "geom_rbound", "geom_friction", "body_invweight0", "dof_invweight0")
        with self.scope():
            self.wm = mw.put_model(self.m, {key: n for key in varying})
            self.wd = mw.make_data(self.m, nworld=n, nconmax=cfg.sim.contacts_per_world, njmax=cfg.sim.constraint_rows)
            self.force_samples = wp.zeros((cfg.sim.decimation, n, self.m.nu), dtype=wp.float32, device=device)
            self.row_samples = wp.zeros((cfg.sim.decimation, n), dtype=wp.int32, device=device)
            self.contact_samples = wp.zeros(cfg.sim.decimation, dtype=wp.int32, device=device) if stress else None
        self.qpos, self.qvel, self.ctrl = (wp.to_torch(getattr(self.wd, key)) for key in ("qpos", "qvel", "ctrl"))
        self.warm, self.force, self.push = (wp.to_torch(getattr(self.wd, key)) for key in ("qacc_warmstart", "actuator_force", "qfrc_applied"))
        self.pos, self.rot = wp.to_torch(self.wd.site_xpos)[:, self.site], wp.to_torch(self.wd.site_xmat)[:, self.site]
        self.contact_geom = wp.to_torch(self.wd.contact.geom)
        self.contact_world = wp.to_torch(self.wd.contact.worldid)
        self.contact_dist = wp.to_torch(self.wd.contact.dist)
        self.total_contacts = wp.to_torch(self.wd.nacon)
        self.contact_index = torch.arange(self.contact_geom.shape[0], device=device)
        self.anchors = wp.to_torch(self.wd.xanchor)[:, :7]
        self.axes = wp.to_torch(self.wd.xaxis)[:, :7]
        self.home = self.tensor(HOME)
        self.encoder_chain = self.tensor(encoder_chain(self.m, self.site))
        self.joint_rotation = torch.eye(4, device=device).repeat(n, 8, 1, 1)
        self.lo, self.hi = self.tensor(self.m.jnt_range[:7]).T
        self.limit = self.tensor(self.m.actuator_forcerange[:, 1])
        self.params = {name: self.scale(name) for name in DR}
        self.params["noise"] = self.uniform((n, 1), *NOISE[cfg.dr])
        self.params["delay"] = torch.randint(*DELAYS[cfg.dr], (n, 1), device=device, generator=self.gen)
        if stress:
            self.params["mass"][0] = .60
            self.params["gain"][0] = 1.45
            self.params["object_mass"][0] = .40
            self.params["delay"][1] = max(DELAYS["holdout"]) - 1
        self.apply_dr()
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.goal = torch.zeros((n, 12), device=device)
        self.start_z = torch.zeros(n, device=device)
        self.actions = torch.zeros((n, 4, self.action_dim), device=device)
        self.history = torch.zeros((n, cfg.history, FRAME_DIM), device=device)
        self.sampled_rows = wp.to_torch(self.row_samples)
        self.sampled_force = wp.to_torch(self.force_samples)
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

    def scale(self, name):
        shape = (self.num_envs, 1)
        train, (low, high) = DR[name]
        if self.cfg.dr == "none":
            return torch.ones(shape, device=self.device)
        if self.cfg.dr == "train":
            return self.uniform(shape, *train)
        return torch.where(self.uniform(shape, 0, 1) < .5, self.uniform(shape, *low), self.uniform(shape, *high))

    def apply_dr(self):
        for model_field, scale in (("body_mass", "mass"), ("body_inertia", "mass"), ("dof_damping", "damping"), ("dof_frictionloss", "friction"),
                                   ("actuator_gainprm", "gain"), ("actuator_biasprm", "gain")):
            array = self.wp.to_torch(getattr(self.wm, model_field))
            count = self.cube if scale == "mass" else 7
            array[:, :count] *= self.params[scale].reshape(self.num_envs, *([1] * (array.ndim - 1)))
        size, mass, friction = (self.params[f"object_{key}"] for key in ("size", "mass", "friction"))
        model = self.wm
        self.wp.to_torch(model.body_mass)[:, self.cube] *= mass[:, 0]
        self.wp.to_torch(model.body_inertia)[:, self.cube] *= mass * size.square()
        inverse_scale = torch.cat((mass.reciprocal(), (mass * size.square()).reciprocal()), -1)
        self.wp.to_torch(model.body_invweight0)[:, self.cube] *= inverse_scale
        self.wp.to_torch(model.dof_invweight0)[:, 9:] *= inverse_scale.repeat_interleave(3, dim=-1)
        self.wp.to_torch(model.geom_size)[:, self.cube_geom] *= size
        self.wp.to_torch(model.geom_rbound)[:, self.cube_geom] *= size[:, 0]
        self.wp.to_torch(model.geom_aabb)[:, self.cube_geom, 1] *= size
        self.wp.to_torch(model.geom_friction)[:, self.cube_geom, 0] *= friction[:, 0]
        refresh_subtree_mass(self.wp.to_torch(model.body_mass), self.wp.to_torch(model.body_subtreemass), self.m.body_parentid)

    def kin(self):
        with self.scope():
            self.mw.kinematics(self.wm, self.wd)

    def reset_state(self, mask):
        m = mask[:, None]
        n = self.num_envs
        q = torch.zeros_like(self.qpos)
        q[:, :9] = self.home
        if self.fixed:
            ids = torch.arange(n, device=self.device)
            x, y = .39 + .05 * (ids // 5), -.10 + .05 * (ids % 5)
            yaw = -.20 + .10 * (ids % 5)
        else:
            q[:, :7] += self.uniform((n, 7), -.055, .055)
            x, y, yaw = (self.uniform((n,), lo, hi) for lo, hi in ((.38, .51), (-.12, .12), (-.30, .30)))
        z = TABLE_Z + NOMINAL_HALF_SIZE * self.params["object_size"][:, 0]
        q[:, 9:12] = torch.stack((x, y, z), -1)
        q[:, 12], q[:, 15] = (yaw / 2).cos(), (yaw / 2).sin()
        goal = torch.cat((q[:, 9:12] + self.tensor([0., 0., LIFT_HEIGHT]), downward_rotation(yaw)), -1)
        self.goal.copy_(torch.where(m, goal, self.goal))
        self.start_z.copy_(torch.where(mask, z, self.start_z))
        self.qpos.copy_(torch.where(m, q, self.qpos))
        self.qvel.masked_fill_(m, 0)
        self.warm.masked_fill_(m, 0)
        self.t.masked_fill_(mask, 0)
        self.actions.masked_fill_(m[..., None], 0)
        self.actions[:, :, 7].masked_fill_(m, 1.)


    def reset(self):
        mask = torch.ones_like(self.t, dtype=torch.bool)
        self.reset_state(mask)
        self.kin()
        return self.observe(mask)

    def observe(self, reset):
        _, r, _ = pose_error(self.pos, self.rot, self.goal)
        cube = self.qpos[:, 9:12]
        q = self.qpos[:, :7] - self.home[:7]
        v = self.qvel[:, :7] * .1
        gap = self.qpos[:, 7:9].sum(-1, keepdim=True) / .08
        time = self.t.float()[:, None] * self.ctrl_dt
        exact = torch.cat((q, v, 4 * (cube - self.pos), r, 4 * (self.goal[:, :3] - cube), self.qvel[:, 9:12],
                           gap, time, self.actions[:, 0]), -1)
        noise = self.uniform((self.num_envs, 27), -1, 1) * self.params["noise"]
        noisy = exact + torch.cat((noise, torch.zeros_like(exact[:, 27:])), -1)
        shifted = torch.cat((noisy[:, None], self.history[:, :-1]), 1)
        self.history.copy_(torch.where(reset[:, None, None], noisy[:, None], shifted))
        return {"obs": self.history.flatten(1).clone(), "priv": torch.cat((exact, *self.params.values()), -1)}

    def expert_state(self, measured):
        elapsed = self.t.float() * self.ctrl_dt
        if not measured:
            delta, r, _ = pose_error(self.pos, self.rot, self.goal)
            cube_delta = self.goal[:, :3] - self.qpos[:, 9:12]
            velocity = self.qvel[:, :7]
            axes, anchors, position = self.axes, self.anchors, self.pos
        else:
            frame = self.history[:, 0]
            cube_delta = frame[:, 20:23] / 4
            delta = frame[:, 14:17] / 4 + cube_delta
            r = frame[:, 17:20]
            velocity = frame[:, 7:14] * 10.
            q = frame[:, :7] + self.home[:7]
            rotor = self.joint_rotation
            rotor[:, :7, 0, 0] = rotor[:, :7, 1, 1] = q.cos()
            rotor[:, :7, 1, 0] = q.sin()
            rotor[:, :7, 0, 1] = -rotor[:, :7, 1, 0]
            poses = self.encoder_chain @ rotor
            for stride in (1, 2, 4):
                poses = torch.cat((poses[:, :stride], poses[:, :-stride] @ poses[:, stride:]), 1)
            axes, anchors, position = poses[:, :7, :3, 2], poses[:, :7, :3, 3], poses[:, 7, :3, 3]
        delta = torch.where((elapsed >= LIFT_S)[:, None], cube_delta, delta)
        lower = ((elapsed - .65) / .58).clamp(0., 1.)
        lift = ((elapsed - LIFT_S) / .86).clamp(0., 1.)
        approach = (elapsed / .60).clamp(0., 1.)
        delta[:, 2] += .17 * (1. - approach) + .085 * (1. - lower) - LIFT_HEIGHT * (1. - lift)
        jac = torch.cat((torch.linalg.cross(axes, position[:, None] - anchors), axes), -1).transpose(1, 2)
        grip = torch.where(elapsed >= CLOSE_S, -1., 1.)[:, None]
        return jac, torch.cat((delta, r), -1), velocity, grip

    def grasp(self):
        contact = self.contact_geom
        has_cube = (contact[:, 0] == self.cube_geom) | (contact[:, 1] == self.cube_geom)
        other = torch.where(contact[:, 0] == self.cube_geom, contact[:, 1], contact[:, 0]).clamp(0, self.m.ngeom - 1)
        side = self.finger_side[other.long()]
        valid = has_cube & (self.contact_index < self.total_contacts[0]) & (self.contact_dist <= .001)
        world = self.contact_world.long().clamp(0, self.num_envs - 1)
        left = torch.zeros_like(self.t).scatter_add_(0, world, (valid & (side == 1)).long())
        right = torch.zeros_like(self.t).scatter_add_(0, world, (valid & (side == 2)).long())
        return (left > 0) & (right > 0)


    def physics(self):
        width = self.num_envs * self.m.nu
        for index in range(self.cfg.sim.decimation):
            self.mw.step(self.wm, self.wd)
            self.wp.copy(self.force_samples, self.wd.actuator_force, dest_offset=index * width, count=width)
            self.wp.copy(self.row_samples, self.wd.nefc, dest_offset=index * self.num_envs, count=self.num_envs)
            if self.contact_samples is not None:
                self.wp.copy(self.contact_samples, self.wd.nacon, dest_offset=index, count=1)
        self.mw.kinematics(self.wm, self.wd)

    def step(self, action):
        invalid_request = ~torch.isfinite(action).all(-1)
        action = torch.where(invalid_request[:, None], 0., action)
        clipped = action.clamp(-1, 1)
        previous = self.actions[:, 0].clone()
        filtered = previous + (clipped - previous).clamp(-.4, .4)
        self.actions.copy_(torch.cat((filtered[:, None], self.actions[:, :3]), 1))
        applied = self.actions.gather(1, self.params["delay"][:, :, None].expand(-1, 1, self.action_dim)).squeeze(1)
        self.ctrl[:, :7] = (self.qpos[:, :7] + ACTION_SCALE * applied[:, :7]).clamp(self.lo, self.hi)
        self.ctrl[:, 7] = 127.5 * (applied[:, 7] + 1.)
        self.t += 1
        amplitude = 0. if self.cfg.dr == "none" else (4. if self.cfg.strong_push else 1.5)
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
        diverged = (invalid_request | ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
                    | ~torch.isfinite(force).all((0, 2)) | (self.qvel.abs() > 1000.).any(-1))
        cube = self.qpos[:, 9:12]
        rise = cube[:, 2] - self.start_z
        goal_delta = self.goal[:, :3] - cube
        error = goal_delta.norm(dim=-1)
        pregrasp = (1. - (self.t * self.ctrl_dt - .60).clamp(0., .62) / .62) * .085
        hand_delta = cube - self.pos
        hand_delta[:, 2] += pregrasp
        hand_dist = hand_delta.norm(dim=-1)
        _, _, angle = pose_error(self.pos, self.rot, self.goal)
        grasp = self.grasp() & ~diverged
        near = grasp & (error <= POS_TOL)
        rate = (filtered - previous).norm(dim=-1)
        joint = ((self.qpos[:, :7] < self.lo - 1e-3) | (self.qpos[:, :7] > self.hi + 1e-3)).any(-1)
        rew = self.cfg.rew
        settling = self.t * self.ctrl_dt >= rew.hold_from_s
        terms = {"approach": .8 * (-12 * hand_dist).exp(), "align": .25 * (-4 * angle - 9 * hand_dist).exp(),
                 "open": 1.6 * self.qpos[:, 7:9].sum(-1) * (self.t * self.ctrl_dt < .94),
                 "grasp": .6 * grasp, "lift": 3.0 * (rise / LIFT_HEIGHT).clamp(0., 1.) * grasp,
                 "goal": rew.goal_weight * (-rew.goal_decay * error).exp() * grasp,
                 "hold": rew.hold_weight * (near & settling), "overshoot": -rew.overshoot_weight * (rise - LIFT_HEIGHT).clamp_min(0.),
                 "horizontal": -2 * goal_delta[:, :2].norm(dim=-1),
                 "rate": -.035 * rate, "joint_limit": -.25 * joint}
        terms = {name: torch.where(diverged, 0., value) for name, value in terms.items()}
        terms["divergence"] = -5. * diverged
        info = {"terms": terms, "pos_error": error, "lift_height": rise, "grasp": grasp, "near": near, "joint": joint,
                "diverged": diverged, "fall": diverged,
                "tau": force[:, :, :7].amax((0, 2)), "sat": (force[:, :, :7] >= self.limit[:7] - 1e-3).float().mean((0, 2)),
                "grip_force": force[:, :, 7].amax(0), "rate": rate,
                "stages": {"request": action, "clipped": clipped, "filtered": filtered, "delivered": applied, "applied": self.force.clone()}}


        done = (self.t >= self.max_steps) | diverged
        if not self.evaluation:
            self.reset_state(done)
            self.kin()
        elif diverged.any():
            # Keep other evaluation worlds on their original RNG stream.
            safe_cube = self.goal[:, :3] - self.tensor([0., 0., LIFT_HEIGHT])
            quaternion = self.tensor([1., 0., 0., 0.]).expand(self.num_envs, -1)
            safe_qpos = torch.cat((self.home.expand(self.num_envs, -1), safe_cube, quaternion), -1)
            m = diverged[:, None]
            self.qpos.copy_(torch.where(m, safe_qpos, self.qpos))
            self.qvel.masked_fill_(m, 0.)
            self.warm.masked_fill_(m, 0.)
            self.actions.masked_fill_(m[..., None], 0.)
            self.kin()
        return self.observe(done), sum(terms.values()), done, info


class ScriptedOSC:
    """Inertia-weighted Cartesian feedback with a fixed nominal arm model."""

    def __init__(self, cfg, device):
        self.inv_mass = torch.as_tensor(nominal_inverse_mass(cfg.xml_path), dtype=torch.float32, device=device)
        self.kp = torch.tensor(OSC_KP, dtype=torch.float32, device=device)
        self.kd = torch.tensor(OSC_KD, dtype=torch.float32, device=device)
        self.servo = torch.tensor(KP, dtype=torch.float32, device=device)
        self.regularizer = .035 ** 2 * torch.eye(6, device=device)

    def act(self, state):
        jac, error, velocity, grip = state
        jac_t = jac.transpose(1, 2)
        accel = self.kp * error - self.kd * (jac @ velocity[..., None]).squeeze(-1)
        wrench = torch.linalg.solve_ex(jac @ self.inv_mass @ jac_t + self.regularizer, accel[..., None]).result
        torque = (jac_t @ wrench).squeeze(-1)
        request = (torque / (self.servo * ACTION_SCALE)).clamp(-1, 1)
        return torch.cat((request, grip), -1)


def train_cfg():
    return Cfg()


def make_env(cfg, device):
    return PandaLift(cfg, device)


def make_expert(cfg, device):
    return ScriptedOSC(cfg, device)


@torch.no_grad()
def preflight(cfg, device):
    """Check compiled model wiring and replay a seeded contact rollout with stress worlds."""
    import mujoco as mj

    check_cfg = replace(cfg, dr="train", num_envs=6, seed=617, preflight=True)
    expert = make_expert(check_cfg, device)
    model = make_model(check_cfg)
    obj = model.body("cube").id
    data = mj.MjData(model)
    data.qpos[:9] = HOME
    mj.mj_forward(model, data)
    if not (model.body_gravcomp[1:obj] == 1).all() or model.body_gravcomp[obj] != 0 or np.linalg.norm(data.qfrc_gravcomp[:7]) < 1e-6:
        raise RuntimeError("Manipulation preflight: compiled arm gravity compensation is inactive or object compensation is enabled")
    joint_ids = [model.joint(f"joint{i}").id for i in range(1, 8)]
    transmissions = [mj.mjtTrn.mjTRN_JOINT] * 7 + [mj.mjtTrn.mjTRN_TENDON]
    if model.nu != 8 or list(model.actuator_trntype) != transmissions or list(model.actuator_trnid[:, 0]) != joint_ids + [model.tendon("split").id]:
        raise RuntimeError("Manipulation preflight: expected seven arm joint transmissions and one split finger tendon")
    replay = []
    commands = []
    for _ in range(2):
        env = PandaLift(check_cfg, device, evaluation=True, stress=True)
        od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
        trace = [env.qpos.clone()]
        rows = contacts = 0
        grasp = torch.zeros_like(env.t, dtype=torch.bool)
        for step in range(env.max_steps):
            if not replay:
                commands.append(expert.act(env.expert_state(True)))
            action = commands[step]
            od, _, _, info = env.step(action)
            if info["diverged"].any() or not torch.isfinite(od["obs"]).all():
                raise RuntimeError(f"Manipulation preflight: nonfinite contact dynamics at step {step + 1}")
            rows = max(rows, env.sampled_rows.max().item())
            contacts = max(contacts, env.wp.to_torch(env.contact_samples).max().item())
            if rows >= cfg.sim.constraint_rows or contacts >= cfg.sim.contacts_per_world * env.num_envs:
                raise RuntimeError(f"Manipulation preflight: contact capacity reached at step {step + 1} ({rows} rows, {contacts} contacts)")
            grasp |= info["grasp"]
            trace.append(env.qpos.clone())
        if not grasp.any() or contacts == 0:
            raise RuntimeError("Manipulation preflight: scripted rollout did not exercise finger-object contact")
        replay.append(torch.stack(trace))
    # CUDA contact reductions can vary in order. Compare reset exactly, then bound trajectory drift in physical units.
    delta = (replay[0] - replay[1]).abs()
    arm_delta = delta[..., :7].max().item()
    finger_delta = delta[..., 7:9].max().item()
    object_delta = delta[..., 9:12].norm(dim=-1).max().item()
    quat = torch.nn.functional.normalize(replay[0][..., 12:], dim=-1)
    quat_again = torch.nn.functional.normalize(replay[1][..., 12:], dim=-1)
    angle_delta = (2 * (quat * quat_again).sum(-1).abs().clamp_max(1).acos()).max().item()
    if delta[0].any() or arm_delta > .01 or max(finger_delta, object_delta) > .002 or angle_delta > .05:
        raise RuntimeError(f"Manipulation preflight: seeded replay mismatch (arm {arm_delta:.4g} rad, fingers {finger_delta:.4g} m, "
                           f"object {object_delta:.4g} m / {angle_delta:.4g} rad)")
    return {"worlds": check_cfg.num_envs, "steps": env.max_steps, "rows_max": rows, "contacts_max_total": contacts,
            "grasp_worlds": grasp.sum().item(), "replay_arm_rad": arm_delta, "replay_finger_m": finger_delta,
            "replay_object_m": object_delta, "replay_object_rad": angle_delta, "nonfinite_worlds": 0}


@torch.no_grad()
def evaluate(ctrl, base, cond, n=240, seed=123, device="cuda", stages=True):
    fixed = cond == "none"
    n = 15 if fixed else n
    cfg = replace(base, dr=cond, num_envs=n, seed=seed, strong_push=False, rew=Rew())
    env = PandaLift(cfg, device, evaluation=True, fixed=fixed)
    od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
    joint = torch.zeros(n, device=device)
    peak, saturations, rates, grip_forces = [], [], [], []
    term_sum = {}
    stage_log = StageLog()
    peak_rows = torch.zeros((), dtype=torch.int32, device=device)
    streak = torch.zeros_like(env.t)
    grasp_streak = torch.zeros_like(streak)
    first = torch.full_like(streak, -1)
    grasped = torch.zeros_like(streak, dtype=torch.bool)
    dropped = torch.zeros_like(grasped)
    invalid = torch.zeros_like(grasped)
    valid_steps = torch.zeros_like(joint)
    highest = torch.zeros_like(joint)
    for step in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        active = ~invalid
        invalid |= info["diverged"]
        valid = ~invalid
        valid_steps += valid
        joint += info["joint"] & valid
        torch.maximum(peak_rows, env.sampled_rows.max(), out=peak_rows)
        peak.append(torch.where(valid, info["tau"], 0.))
        saturations.append(torch.where(valid, info["sat"], torch.nan))
        rates.append(torch.where(valid, info["rate"], torch.nan))
        grip_forces.append(torch.where(valid, info["grip_force"], 0.))
        highest = torch.where(valid, torch.maximum(highest, info["lift_height"]), highest)
        dropped |= valid & (highest >= .06) & (info["lift_height"] <= .03)
        grasp_streak = torch.where(valid & info["grasp"], grasp_streak + 1, 0)
        grasped |= grasp_streak >= GRASP_STEPS
        streak = torch.where(valid & info["near"], streak + 1, 0)
        first = torch.where((first < 0) & (streak >= SUCCESS_STEPS), step + 1, first)
        for name, value in info["terms"].items():
            term_sum[name] = term_sum.get(name, 0.) + torch.where(active, value, 0.).sum()
        if stages:
            for name, value in info["stages"].items():
                stage_log.add(name, torch.where(valid[:, None], value, 0.), valid[:, None].expand_as(value),
                              env.limit - 1e-3 if name == "applied" else .999)
        for name, value in getattr(ctrl, "residual_stages", {}).items():
            stage_log.add(name, torch.where(valid[:, None], value, 0.), valid[:, None].expand_as(value), ctrl.residual_bound)
    error = info["pos_error"]
    success = streak >= SUCCESS_STEPS
    if invalid.all():
        raise RuntimeError(f"All {n} Panda lift episodes diverged in DR set {cond}")
    worst = torch.where(invalid, torch.inf, error + (~success).float()).argmax().item()
    tau, sat, rate = map(torch.stack, (peak, saturations, rates))
    valid_sat, valid_rate = sat[torch.isfinite(sat)], rate[torch.isfinite(rate)]
    position = tail(error, ~invalid)
    height = tail(info["lift_height"], ~invalid)
    time_to_success = tail(first[success] * env.ctrl_dt) if success.any() else None
    worst_params = {key: value[worst].item() for key, value in env.params.items()}
    worst_params["goal"] = env.goal[worst].tolist()
    grasp_rate, drop_rate = grasped.float().mean().item(), dropped.float().mean().item()
    stage_summary = stage_log.summary()
    return {"n": n, "seed": seed, "success": success.float().mean().item(), "success_count": success.sum().item(),
            "violation_rate": ((joint > 0) | invalid).float().mean().item(), "joint_limit_violation_rate": (joint > 0).float().mean().item(),
            "joint_limit_step_rate": (joint.sum() / valid_steps.sum()).item(), "peak_tau": tail(tau.amax(0)),
            "sat_frac": tail(sat.nansum(0) / valid_steps.clamp_min(1)), "torque_saturation_rate": valid_sat.mean().item(),
            "act_step_max": tail(rate.nan_to_num(nan=0.).amax(0)), "action_rate_p95": torch.quantile(valid_rate, .95).item(),
            ERR_KEY: position, "time_to_success": time_to_success,
            "lift_height": height, "peak_lift_height": tail(highest), "peak_gripper_force": tail(torch.stack(grip_forces).amax(0)),
            "grasp_success": grasp_rate, "drop_rate": drop_rate, "diverged_count": invalid.sum().item(),
            "reward_terms": {key: (value / valid_steps.sum()).item() for key, value in term_sum.items()},
            "worst_episode": {"index": worst, ERR_KEY: None if invalid[worst] else error[worst].item(),
                              "diverged": bool(invalid[worst]), "params": worst_params},
            "extra": {"err_p50": position["p50"], "constraint_rows_max": peak_rows.item(), "lift_p50": height["p50"],
                      "grasp_success": grasp_rate, "drop_rate": drop_rate, "diverged_count": invalid.sum().item(),
                      **{f"{name}/{key}": value for name, stats in stage_summary.items() if name.startswith("residual_")
                         for key, value in stats.items()}},
            **({"stages": stage_summary} if stages else {})}


def eval_suite(ctrl, base, conds=None, n=240, seed=123, device="cuda", stages=True):
    return {name: evaluate(ctrl, base, CONDITIONS[name], n, seed, device, stages) for name in (conds or CONDITIONS)}


@torch.no_grad()
def scenario_frames(ctrl, cfg, condition, device, title, size, index=0, seed=123):
    import mujoco as mj
    from PIL import Image, ImageDraw

    dr = CONDITIONS[condition]
    n = 15 if dr == "none" else 240
    env = PandaLift(replace(cfg, dr=dr, num_envs=n, seed=seed, strong_push=False), device, evaluation=True, fixed=dr == "none")
    od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
    qpos, errors, heights, grasps, stages = [], [], [], [], {}
    initial_qpos = env.qpos[index].clone()
    diverged_at = None
    for step in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        if info["diverged"][index]:
            diverged_at = (step + 1) * env.ctrl_dt
            break
        qpos.append(env.qpos[index].clone())
        errors.append(info["pos_error"][index].item())
        heights.append(info["lift_height"][index].item())
        grasps.append(info["grasp"][index].item())
        for key, value in info["stages"].items():
            stages.setdefault(key, []).append(value[index].tolist())
    m, data = env.m, mj.MjData(env.m)
    goal = env.goal[index].cpu().numpy()
    size_scale = env.params["object_size"][index].item()
    m.geom_size[env.cube_geom] *= size_scale
    camera = mj.MjvCamera()
    camera.lookat[:] = [.38, 0, .37]
    camera.azimuth, camera.elevation, camera.distance = 132, -23, 1.55
    if not qpos:
        qpos = [initial_qpos]
        heights = [0.]
        grasps = [False]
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
            status = f"{(k + 1) * env.ctrl_dt:.2f} s    Lift {100 * heights[k]:.1f} cm    Grasp {int(grasps[k])}"
            if diverged_at is not None and k == len(qpos) - 1:
                status = f"Simulation diverged at {diverged_at:.2f} s    Last valid lift {100 * heights[k]:.1f} cm"
            draw.text((10, 26), status, fill="white")
            frames.append(np.asarray(frame))
    return frames, {"pos_error": errors[-1] if errors else None, "lift_height": heights[-1], "diverged_at": diverged_at,
                    "position": errors, "height": heights, "grasp": grasps, "stages": stages}
