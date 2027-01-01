"""Panda bottle placement on MuJoCo Warp, with a terminal reward for released, stable upright poses."""
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from actuator_realism import ActuatorRealism, ActuatorRealismCfg
from common import StageLog, refresh_subtree_mass, tail
from supervisor import SupervisedController, SupervisorCfg, supervise_residual

HOME = (0., -.45, 0., -2.15, 0., 1.75, .78, .04, .04)
TABLE_Z = .20
RADIUS = .032
HALF_LENGTH = .100
GRASP_OFFSET = .035
NOMINAL_MASS = .13
NOMINAL_FRICTION = .85
GRASP_STEPS = 3
CLOSE_S = 1.45
RAISE_S = 2.05
RELEASE_S = 5.70
FRAME_DIM = 39
ACTION_SCALE = .08
KP = (650, 650, 550, 550, 240, 220, 140)
KD = (32, 32, 27, 27, 11, 10, 7)
TILT_LIMIT = np.deg2rad(10.)
SETTLE_S = .50
SETTLE_LINEAR_SPEED = .025
SETTLE_ANGULAR_SPEED = .25
OBJECT_PUSH_START_S = 2.45
OBJECT_PUSH_STEPS = 4
OBJECT_PUSH_FORCE = (1.5, 3.)
OBJECT_PUSH_DIRECTION = (-np.pi, np.pi)
JOINT_PUSH_PROBABILITY = .04
JOINT_PUSH_AMPLITUDE = (4., 1.5)  # strong training kicks, then evaluation kicks
DEFAULT_EVAL_N = 240


@dataclass
class Sim:
    dt: float = .0025
    decimation: int = 10
    steps: int = 300
    solver_iterations: int = 24
    contacts_per_world: int = 96
    constraint_rows: int = 768


@dataclass
class ReleaseGuard:
    enabled: bool = False
    expert_ablation: bool = False
    tilt_deg: float = 13.5
    tilt_rate: float = 1.5  # rad/s of bottle-axis rotation, excluding spin about the axis
    linear_speed: float = .22  # m/s
    clear_s: float = .075  # continuous time below 80% of all limits


@dataclass
class Cfg:
    xml_path: str = field(default_factory=lambda: os.environ.get("FLATRL_PANDA_XML", ""))
    num_envs: int = 512
    seed: int = 0
    sim: Sim = field(default_factory=Sim)
    dr: str = "train"
    history: int = 2
    strong_push: bool = True
    eval_train_n: int = DEFAULT_EVAL_N
    preflight: bool = False
    release_guard: ReleaseGuard = field(default_factory=ReleaseGuard)
    settle_bonus_per_s: float = 0.
    supervisor: SupervisorCfg = field(default_factory=SupervisorCfg)
    realism: ActuatorRealismCfg = field(default_factory=ActuatorRealismCfg)


# Each holdout scale lies outside the training interval.
DR = {
    "mass": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "damping": ((.75, 1.25), ((.50, .72), (1.28, 1.65))),
    "friction": ((.75, 1.25), ((.45, .72), (1.28, 1.75))),
    "gain": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "object_mass": ((.75, 1.30), ((.45, .70), (1.35, 1.90))),
    "object_friction": ((.78, 1.22), ((.45, .72), (1.28, 1.65))),
    "object_size": ((.92, 1.08), ((.83, .90), (1.10, 1.17))),
}
NOISE = {"none": (0., 0.), "train": (.001, .004), "holdout": (.006, .012)}
DELAYS = {"none": (0, 1), "train": (0, 2), "holdout": (2, 4)}
CONDITIONS = {name: dr for name, dr in (("nominal", "none"), ("train_dr", "train"), ("holdout_dr", "holdout"))}
ERR_KEY = "angle_error"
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
    bottle = spec.worldbody.add_body(name="bottle", pos=[.44, 0, TABLE_Z + RADIUS])
    bottle.add_joint(name="bottle_joint", type=mj.mjtJoint.mjJNT_FREE)
    # Finite gripper pads can transmit a moment about the contact normal.
    bottle.add_geom(name="bottle", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[RADIUS, HALF_LENGTH], mass=NOMINAL_MASS, condim=4,
                    friction=[NOMINAL_FRICTION, .012, .0001], rgba=[.16, .54, .80, 1])
    bottle.add_site(name="bottle_top", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[0., 0., HALF_LENGTH + .001],
                    size=[RADIUS * .82, .001], rgba=[.92, .76, .28, 1])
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
        model.geom_friction[model.geom_bodyid == model.body(name).id, 0] = .95
    return model


def wrist_rotation(yaw, pitch):
    c, s = yaw.cos(), yaw.sin()
    cp, sp = pitch.cos(), pitch.sin()
    return torch.stack((c * cp, s, c * sp, s * cp, -c, s * sp, sp, torch.zeros_like(yaw), -cp), -1)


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


class PandaBottle:
    action_dim = 8

    def __init__(self, cfg, device, evaluation=False, fixed=False, stress=False):
        import mujoco_warp as mw
        import warp as wp

        if not str(device).startswith("cuda"):
            raise ValueError("franka_bottle requires CUDA for MuJoCo Warp")
        if cfg.dr not in NOISE or cfg.history < 1:
            raise ValueError(f"Invalid dr or history: {cfg.dr}, {cfg.history}")
        self.cfg, self.device, self.num_envs = cfg, device, cfg.num_envs
        self.evaluation, self.fixed = evaluation, fixed
        self.max_steps = cfg.sim.steps
        self.ctrl_dt = cfg.sim.dt * cfg.sim.decimation
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        self.m, self.wp, self.mw = make_model(cfg), wp, mw
        self.site = self.m.site("tcp").id
        self.bottle = self.m.body("bottle").id
        self.bottle_geom = self.m.geom("bottle").id
        self.table_geom = self.m.geom("table").id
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
            self.params["object_mass"][0] = .45
            self.params["delay"][1] = max(DELAYS["holdout"]) - 1
        if cfg.dr == "holdout":
            direction = self.uniform((n, 1), *OBJECT_PUSH_DIRECTION)
            magnitude = self.uniform((n, 1), *OBJECT_PUSH_FORCE)
            self.params["push_x"] = magnitude * direction.cos()
            self.params["push_y"] = magnitude * direction.sin()
        else:
            self.params["push_x"] = torch.zeros((n, 1), device=device)
            self.params["push_y"] = torch.zeros((n, 1), device=device)
        self.object_push = torch.cat((self.params["push_x"], self.params["push_y"]), -1)
        self.apply_dr()
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.start = torch.zeros((n, 3), device=device)
        self.yaw = torch.zeros(n, device=device)
        self.release_pos = torch.zeros_like(self.start)
        self.release_rot = torch.zeros((n, 9), device=device)
        self.settle = torch.zeros_like(self.t)
        self.holding = torch.zeros_like(self.t, dtype=torch.bool)
        if cfg.release_guard.enabled:
            self.grip_contact = torch.zeros_like(self.holding)
            self.grip_latched = torch.zeros_like(self.holding)
            self.grip_clear = torch.zeros_like(self.t)
            self.grip_clear_steps = max(1, int(np.ceil(cfg.release_guard.clear_s / self.ctrl_dt)))
            self.grip_release_delay = torch.zeros_like(self.t)
            self.grip_release_started = torch.zeros_like(self.holding)
        self.pushed = torch.zeros_like(self.holding)
        self.push_remaining = torch.zeros_like(self.t)
        self.settle_steps = int(np.ceil(SETTLE_S / self.ctrl_dt))
        self.actions = torch.zeros((n, 4, self.action_dim), device=device)
        self.history = torch.zeros((n, cfg.history, FRAME_DIM), device=device)
        self.sampled_rows = wp.to_torch(self.row_samples)
        self.sampled_force = wp.to_torch(self.force_samples)
        self.graph = None
        if cfg.realism.enabled:
            gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
            self.realism = ActuatorRealism(cfg.realism, n, 7, self.ctrl_dt, device, gen, self.limit[:7])
            self.servo_kp = self.tensor(KP) * self.params["gain"]
            self.servo_kd = self.tensor(KD) * self.params["gain"]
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
            count = self.bottle if scale == "mass" else 7
            array[:, :count] *= self.params[scale].reshape(self.num_envs, *([1] * (array.ndim - 1)))
        size, mass, friction = (self.params[f"object_{key}"] for key in ("size", "mass", "friction"))
        model = self.wm
        self.wp.to_torch(model.body_mass)[:, self.bottle] *= mass[:, 0]
        self.wp.to_torch(model.body_inertia)[:, self.bottle] *= mass * size.square()
        inverse_scale = torch.cat((mass.reciprocal(), (mass * size.square()).reciprocal()), -1)
        self.wp.to_torch(model.body_invweight0)[:, self.bottle] *= inverse_scale
        self.wp.to_torch(model.dof_invweight0)[:, 9:] *= inverse_scale.repeat_interleave(3, dim=-1)
        self.wp.to_torch(model.geom_size)[:, self.bottle_geom] *= size
        self.wp.to_torch(model.geom_rbound)[:, self.bottle_geom] *= size[:, 0]
        self.wp.to_torch(model.geom_aabb)[:, self.bottle_geom, 1] *= size
        self.wp.to_torch(model.geom_friction)[:, self.bottle_geom, 0] *= friction[:, 0]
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
            yaw = -.40 + .20 * (ids % 5)
        else:
            q[:, :7] += self.uniform((n, 7), -.055, .055)
            x, y, yaw = (self.uniform((n,), lo, hi) for lo, hi in ((.38, .49), (-.105, .105), (-.46, .46)))
        z = TABLE_Z + RADIUS * self.params["object_size"][:, 0]
        q[:, 9:12] = torch.stack((x, y, z), -1)
        c, s = (yaw / 2).cos() * np.sqrt(.5), (yaw / 2).sin() * np.sqrt(.5)
        q[:, 12:] = torch.stack((c, -s, c, s), -1)
        self.start.copy_(torch.where(m, q[:, 9:12], self.start))
        self.yaw.copy_(torch.where(mask, yaw, self.yaw))
        self.qpos.copy_(torch.where(m, q, self.qpos))
        self.qvel.masked_fill_(m, 0.)
        self.warm.masked_fill_(m, 0.)
        self.t.masked_fill_(mask, 0)
        self.settle.masked_fill_(mask, 0)
        self.holding.masked_fill_(mask, False)
        if self.cfg.release_guard.enabled:
            self.grip_contact.masked_fill_(mask, False)
            self.grip_latched.masked_fill_(mask, False)
            self.grip_clear.masked_fill_(mask, 0)
            self.grip_release_delay.masked_fill_(mask, 0)
            self.grip_release_started.masked_fill_(mask, False)
        self.pushed.masked_fill_(mask, False)
        self.push_remaining.masked_fill_(mask, 0)
        self.actions.masked_fill_(m[..., None], 0.)
        self.actions[:, :, 7].masked_fill_(m, 1.)
        if self.cfg.realism.enabled:
            self.realism.reset(mask)

    def reset(self):
        mask = torch.ones_like(self.t, dtype=torch.bool)
        self.reset_state(mask)
        self.kin()
        return self.observe(mask)

    def bottle_axis(self):
        w, x, y, z = self.qpos[:, 12:].T
        return torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x.square() + y.square())), -1)

    def supervisor_risk(self):
        now = self.t * self.ctrl_dt
        tilt = self.bottle_axis()[:, 2].clamp(-1., 1.).acos()
        upright_phase = (now >= 4.3) & (now < RELEASE_S)
        tilt_risk = torch.where(upright_phase, tilt / np.deg2rad(12.), 0.)
        speed = torch.maximum(self.qvel[:, 9:12].norm(dim=-1) / .35, self.qvel[:, 12:15].norm(dim=-1) / 2.)
        return torch.maximum(tilt_risk, torch.where(upright_phase & self.holding, speed, 0.))

    def observe(self, reset):
        elapsed = self.t * self.ctrl_dt
        axis = self.bottle_axis()
        horizontal = torch.stack((self.yaw.cos(), self.yaw.sin(), torch.zeros_like(self.yaw)), -1)
        pitch = (np.pi / 2) * ((elapsed - 2.75) / 1.15).clamp(0., 1.)
        wrist = wrist_rotation(self.yaw, pitch)
        target_axis = wrist[:, [0, 3, 6]]
        center = self.start.clone()
        # The initial camera pose on the known table gives the cylinder radius.
        size = (self.start[:, 2] - TABLE_Z) / RADIUS
        carry = ((elapsed - RAISE_S) / .72).clamp(0., 1.)
        lower = ((elapsed - 4.20) / 1.05).clamp(0., 1.)
        carry_z = center[:, 2] + (.435 - center[:, 2]) * carry
        center[:, 2] = carry_z.lerp(TABLE_Z + HALF_LENGTH * size + .001, lower)
        position = center + GRASP_OFFSET * target_axis
        approach = ((elapsed - .64) / .61).clamp(0., 1.)
        entry = elapsed / .55
        position[:, 2] += .088 * (1 - approach) + .17 * (1 - entry.clamp(0., 1.))
        bottle = self.qpos[:, 9:12]
        bottle_velocity = self.qvel[:, 9:12]
        before_release = (elapsed < RELEASE_S)[:, None]
        retreat_elapsed = elapsed
        if self.cfg.release_guard.enabled:
            waiting = (self.grip_release_delay > 0) & ~self.grip_release_started
            before_release |= waiting[:, None]
            retreat_elapsed = elapsed - self.grip_release_delay * self.ctrl_dt
        self.release_pos.copy_(torch.where(before_release, self.pos, self.release_pos))
        self.release_rot.copy_(torch.where(before_release, self.rot.flatten(1), self.release_rot))
        retreat = ((retreat_elapsed - RELEASE_S - .22) / .48).clamp(0., 1.)[:, None]
        away = self.release_pos - .12 * retreat * horizontal
        away[:, 2] += .13 * ((retreat_elapsed - RELEASE_S - .52) / .50).clamp(0., 1.)
        goal = torch.cat((torch.where(before_release, position, away), torch.where(before_release, wrist, self.release_rot)), -1)
        wrist_delta, wrist_error, _ = pose_error(self.pos, self.rot, goal)
        # A round bottle can rotate in the grasp. Use its observed pose to guide the carry and placement.
        cross = torch.linalg.cross(axis, target_axis)
        sin = cross.norm(dim=-1, keepdim=True)
        bottle_error = cross * (torch.atan2(sin, (axis * target_axis).sum(-1, keepdim=True)) / sin.clamp_min(1e-7))
        twist = (wrist_error * target_axis).sum(-1, keepdim=True) * target_axis
        feedback = ((elapsed - 2.65) / .30).clamp(0., 1.)[:, None] * before_release
        delta = wrist_delta.lerp(center - bottle - .05 * bottle_velocity, feedback)
        rotation = wrist_error.lerp(bottle_error + twist, feedback)
        self.exact = torch.cat((self.qpos[:, :7] - self.home[:7], self.qvel[:, :7] * .1,
                                4 * (bottle - self.pos), axis, 4 * delta, rotation, bottle_velocity,
                                self.qpos[:, 7:9].sum(-1, keepdim=True) / .08, elapsed[:, None], self.actions[:, 0]), -1)
        noise = self.uniform((self.num_envs, 30), -1, 1) * self.params["noise"]
        noisy = self.exact + torch.cat((noise, torch.zeros_like(self.exact[:, 30:])), -1)
        if self.cfg.realism.enabled:
            encoders = noisy[:, :14]
            self.realism.prime_sensor(encoders, reset)
            noisy = torch.cat((self.realism.delay_sensor(encoders), noisy[:, 14:]), -1)
        shifted = torch.cat((noisy[:, None], self.history[:, :-1]), 1)
        self.history.copy_(torch.where(reset[:, None, None], noisy[:, None], shifted))
        return {"obs": self.history.flatten(1).clone(), "priv": torch.cat((self.exact, *self.params.values()), -1)}

    def expert_state(self, measured):
        frame = self.history[:, 0] if measured else self.exact  # measured encoders already passed through observe's FIFO
        if measured:
            q = frame[:, :7] + self.home[:7]
            rotor = self.joint_rotation
            rotor[:, :7, 0, 0] = rotor[:, :7, 1, 1] = q.cos()
            rotor[:, :7, 1, 0] = q.sin()
            rotor[:, :7, 0, 1] = -rotor[:, :7, 1, 0]
            poses = self.encoder_chain @ rotor
            for stride in (1, 2, 4):
                poses = torch.cat((poses[:, :stride], poses[:, :-stride] @ poses[:, stride:]), 1)
            axes, anchors, position = poses[:, :7, :3, 2], poses[:, :7, :3, 3], poses[:, 7, :3, 3]
        else:
            axes, anchors, position = self.axes, self.anchors, self.pos
        jac = torch.cat((torch.linalg.cross(axes, position[:, None] - anchors), axes), -1).transpose(1, 2)
        elapsed = frame[:, 30]
        grip = torch.where((elapsed >= CLOSE_S) & (elapsed < RELEASE_S), -1., 1.)[:, None]
        return jac, torch.cat((frame[:, 20:23] / 4, frame[:, 23:26]), -1), frame[:, 7:14] * 10., grip

    def contacts(self):
        contact = self.contact_geom
        has_bottle = (contact[:, 0] == self.bottle_geom) | (contact[:, 1] == self.bottle_geom)
        other = torch.where(contact[:, 0] == self.bottle_geom, contact[:, 1], contact[:, 0]).clamp(0, self.m.ngeom - 1)
        side = self.finger_side[other.long()]
        valid = has_bottle & (self.contact_index < self.total_contacts[0]) & (self.contact_dist <= .001)
        world = self.contact_world.long().clamp(0, self.num_envs - 1)
        left = torch.zeros_like(self.t).scatter_add_(0, world, (valid & (side == 1)).long()) > 0
        right = torch.zeros_like(self.t).scatter_add_(0, world, (valid & (side == 2)).long()) > 0
        table = torch.zeros_like(self.t).scatter_add_(0, world, (valid & (other == self.table_geom)).long()) > 0
        return left, right, table

    def physics(self):
        width = self.num_envs * self.m.nu
        for index in range(self.cfg.sim.decimation):
            self.mw.step(self.wm, self.wd)
            self.wp.copy(self.force_samples, self.wd.actuator_force, dest_offset=index * width, count=width)
            self.wp.copy(self.row_samples, self.wd.nefc, dest_offset=index * self.num_envs, count=self.num_envs)
            if self.contact_samples is not None:
                self.wp.copy(self.contact_samples, self.wd.nacon, dest_offset=index, count=1)
        self.mw.kinematics(self.wm, self.wd)

    def release_limit(self):
        guard = self.cfg.release_guard
        upright = self.bottle_axis()[:, 2]
        tilt_rate = self.qvel[:, 12:14].norm(dim=-1)
        speed = self.qvel[:, 9:12].norm(dim=-1)
        angle = np.deg2rad(guard.tilt_deg)
        unsafe = (upright < np.cos(angle)) | (tilt_rate > guard.tilt_rate) | (speed > guard.linear_speed)
        clear = (upright >= np.cos(.8 * angle)) & (tilt_rate <= .8 * guard.tilt_rate) & (speed <= .8 * guard.linear_speed)
        # Require bilateral contact to latch, but retain the latch through single-finger contact.
        self.grip_latched.copy_((self.grip_latched & self.grip_contact) | (self.holding & unsafe))
        self.grip_clear.copy_(torch.where(self.grip_latched & clear, self.grip_clear + 1, 0))
        self.grip_latched &= self.grip_clear < self.grip_clear_steps
        # The split tendon measures half the total aperture. Full control targets 40 mm on the tendon.
        aperture_limit = (self.qpos[:, 7:9].sum(-1) / .04 - 1.).clamp(-1., 1.)
        return torch.where(self.grip_latched, aperture_limit, 1.)

    def step_residual(self, action):
        return self.step(action, residual=True)

    def step(self, action, *, residual=False):
        invalid_request = ~torch.isfinite(action).all(-1)
        action = torch.where(invalid_request[:, None], 0., action)
        clipped = action.clamp(-1, 1)
        previous = self.actions[:, 0].clone()
        guard = self.cfg.release_guard
        guarded = guard.enabled and (residual or (self.evaluation and guard.expert_ablation))
        target = clipped
        if guarded:
            limit = self.release_limit()
            requested_hold = clipped[:, 7] > limit
            target = clipped.clone()
            # Keep the existing squeeze when vetoing a release request.
            target[:, 7] = torch.where(requested_hold, torch.minimum(previous[:, 7], limit), clipped[:, 7])
        filtered = previous + (target - previous).clamp(-.4, .4)
        if guarded:
            rate_limited_hold = filtered[:, 7] > limit
            filtered[:, 7] = torch.minimum(filtered[:, 7], limit)
        self.actions.copy_(torch.cat((filtered[:, None], self.actions[:, :3]), 1))
        applied = self.actions.gather(1, self.params["delay"][:, :, None].expand(-1, 1, self.action_dim)).squeeze(1)
        if self.cfg.realism.enabled:
            relative = torch.cat((applied[:, :7], applied[:, 7:] - 1.), -1)
            delayed = self.realism.delay_action(relative)
            applied = torch.cat((delayed[:, :7], delayed[:, 7:] + 1.), -1)
        if guarded:
            delayed_hold = applied[:, 7] > limit
            applied[:, 7] = torch.minimum(applied[:, 7], limit)
        self.ctrl[:, :7] = (self.qpos[:, :7] + ACTION_SCALE * applied[:, :7]).clamp(self.lo, self.hi)
        if self.cfg.realism.enabled:
            q, qd = self.qpos[:, :7], self.qvel[:, :7]

            def servo_torque(target):
                tau = self.servo_kp * (target.clamp(self.lo, self.hi) - q) - self.servo_kd * qd
                return tau.clamp(-self.limit[:7], self.limit[:7])

            effective, tau_oppose, _ = self.realism.apply_position_target(self.ctrl[:, :7], q, qd, servo_torque)
            self.ctrl[:, :7] = effective.clamp(self.lo, self.hi)
        self.ctrl[:, 7] = 127.5 * (applied[:, 7] + 1.)
        now = self.t * self.ctrl_dt
        if guarded:
            intervention = requested_hold | rate_limited_hold | delayed_hold
            release_pending = (now >= RELEASE_S) & ~self.grip_release_started
            # Continue placement feedback during a veto before retreating from the bottle.
            self.grip_release_delay += release_pending & intervention
            self.grip_release_started |= release_pending & ~intervention
        trigger = (self.cfg.dr == "holdout") & ~self.pushed & self.holding & (now >= OBJECT_PUSH_START_S) & (now < RELEASE_S)
        self.push_remaining.copy_(torch.where(trigger, OBJECT_PUSH_STEPS, self.push_remaining))
        self.pushed |= trigger
        self.push[:, 9:11] = self.object_push * (self.push_remaining > 0)[:, None]
        self.push_remaining.sub_(1).clamp_min_(0)
        self.t += 1
        amplitude = 0. if self.cfg.dr == "none" else JOINT_PUSH_AMPLITUDE[not self.cfg.strong_push]
        hit = self.uniform((self.num_envs, 1), 0, 1) < JOINT_PUSH_PROBABILITY
        self.push[:, :7] = self.uniform((self.num_envs, 7), -amplitude, amplitude) * hit
        if self.cfg.realism.enabled:
            self.push[:, :7].add_(tau_oppose)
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
        error = self.bottle_axis()[:, 2].clamp(-1., 1.).acos()
        left, right, table = self.contacts()
        grasp = left & right & ~diverged
        self.holding.copy_(grasp)
        released = ~left & ~right
        linear_speed = self.qvel[:, 9:12].norm(dim=-1)
        angular_speed = self.qvel[:, 12:15].norm(dim=-1)
        slow = (linear_speed <= SETTLE_LINEAR_SPEED) & (angular_speed <= SETTLE_ANGULAR_SPEED)
        stable = (error < TILT_LIMIT) & released & table & slow & ~diverged
        self.settle.copy_(torch.where(stable, self.settle + 1, 0))
        success = self.settle >= self.settle_steps
        rate = (filtered - previous).norm(dim=-1)
        joint = ((self.qpos[:, :7] < self.lo - 1e-3) | (self.qpos[:, :7] > self.hi + 1e-3)).any(-1)
        terms = {"success": (success & (self.t >= self.max_steps)).float()}
        if residual and not self.evaluation and self.cfg.settle_bonus_per_s:
            # Give partial credit for an upright, slowing bottle after release, before the full settle streak.
            error_ratio = error / TILT_LIMIT
            motion_ratio = torch.maximum(linear_speed / SETTLE_LINEAR_SPEED, angular_speed / SETTLE_ANGULAR_SPEED)
            quality = (1. - .5 * torch.maximum(error_ratio, motion_ratio)).clamp(0., 1.)
            placing = (now >= RELEASE_S) & released & table & ~diverged
            terms["settle_progress"] = torch.where(placing, quality * (self.cfg.settle_bonus_per_s * self.ctrl_dt), 0.)
        info = {"terms": terms, ERR_KEY: error, "height": self.qpos[:, 11].clone(), "grasp": grasp,
                "stable": stable, "released": released, "success": success, "push": self.pushed.clone(),
                "joint": joint, "diverged": diverged, "fall": diverged,
                "tau": force[:, :, :7].amax((0, 2)), "sat": (force[:, :, :7] >= self.limit[:7] - 1e-3).float().mean((0, 2)),
                "grip_force": force[:, :, 7].amax(0), "rate": rate,
                "stages": {"request": action, "clipped": clipped, "filtered": filtered, "delivered": applied, "applied": self.force.clone()}}
        if guarded:
            self.grip_contact.copy_((left | right) & ~diverged)
            info["action_metrics"] = {
                "gripper_requested": action[:, 7], "gripper_filtered": filtered[:, 7], "gripper_applied": applied[:, 7],
                "gripper_guard_active_rate": intervention, "diverged_rate": diverged,
            }

        done = (self.t >= self.max_steps) | diverged
        if not self.evaluation:
            self.reset_state(done)
            self.kin()
        elif diverged.any():
            # Keep other evaluation worlds on their original RNG stream.
            safe_bottle = self.start
            quaternion = self.tensor([1., 0., 0., 0.]).expand(self.num_envs, -1)
            safe_qpos = torch.cat((self.home.expand(self.num_envs, -1), safe_bottle, quaternion), -1)
            m = diverged[:, None]
            self.qpos.copy_(torch.where(m, safe_qpos, self.qpos))
            self.qvel.masked_fill_(m, 0.)
            self.warm.masked_fill_(m, 0.)
            self.actions.masked_fill_(m[..., None], 0.)
            self.kin()
        return self.observe(done), sum(terms.values()), done, info


class ScriptedExpert:
    """Damped least-squares pose feedback for the grasp, rotation, and place waypoints."""

    def __init__(self, device):
        self.weight = torch.tensor([1., 1., 1., .35, .35, .35], device=device)
        self.regularizer = .075 ** 2 * torch.eye(6, device=device)

    def act(self, state):
        jac, error, velocity, grip = state
        jac = self.weight[:, None] * jac
        jac_t = jac.transpose(1, 2)
        correction = torch.linalg.solve_ex(jac @ jac_t + self.regularizer, (self.weight * error)[..., None]).result
        offset = .22 * (jac_t @ correction).squeeze(-1) - .014 * velocity
        request = (offset / ACTION_SCALE).clamp(-1., 1.)
        return torch.cat((request, grip), -1)


def train_cfg():
    return Cfg()


def make_env(cfg, device):
    return PandaBottle(cfg, device)


def make_expert(cfg, device):
    return ScriptedExpert(device)


@torch.no_grad()
def preflight(cfg, device):
    """Check compiled model wiring and replay a seeded contact rollout with stress worlds."""
    import mujoco as mj

    check_cfg = replace(cfg, dr="train", num_envs=6, seed=617, preflight=True)
    expert = make_expert(check_cfg, device)
    model = make_model(check_cfg)
    obj = model.body("bottle").id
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
    steps = []
    for _ in range(2):
        env = PandaBottle(check_cfg, device, evaluation=True, stress=True)
        od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
        trace = [env.qpos.clone()]
        rows = contacts = 0
        grasp = torch.zeros_like(env.t, dtype=torch.bool)
        for step in range(env.max_steps):
            if not replay:
                action = expert.act(env.expert_state(True))
                steps.append((action, env.qpos.clone(), env.qvel.clone(), env.warm.clone()))
            else:
                action, qpos, qvel, warm = steps[step]
                env.qpos.copy_(qpos)
                env.qvel.copy_(qvel)
                env.warm.copy_(warm)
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
    # Compare reset exactly and replay each control step from its recorded physical state.
    # Contact reduction order can vary on CUDA and accumulate drift over a full free rollout.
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
    cfg = replace(base, dr=cond, num_envs=n, seed=seed, strong_push=False)
    env = PandaBottle(cfg, device, evaluation=True, fixed=fixed)
    ctrl = supervise_residual(ctrl, env, make_expert)
    supervised = isinstance(ctrl, SupervisedController)
    step_env = env.step_residual if getattr(ctrl, "residual", False) else env.step
    od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
    joint = torch.zeros(n, device=device)
    peak, saturations, rates, grip_forces = [], [], [], []
    term_sum = {}
    action_sum = {}
    stage_log = StageLog()
    peak_rows = torch.zeros((), dtype=torch.int32, device=device)
    grasp_streak = torch.zeros_like(env.t)
    first = torch.full_like(env.t, -1)
    invalid = torch.zeros_like(env.t, dtype=torch.bool)
    grasped = torch.zeros_like(invalid)
    released = torch.zeros_like(invalid)
    valid_steps = torch.zeros_like(joint)
    for step in range(env.max_steps):
        active = ~invalid
        command = ctrl(od, env, alive=active) if supervised else ctrl(od, env)
        od, _, _, info = step_env(command)
        invalid |= info["diverged"]
        valid = ~invalid
        valid_steps += valid
        joint += info["joint"] & valid
        torch.maximum(peak_rows, env.sampled_rows.max(), out=peak_rows)
        peak.append(torch.where(valid, info["tau"], 0.))
        saturations.append(torch.where(valid, info["sat"], torch.nan))
        rates.append(torch.where(valid, info["rate"], torch.nan))
        grip_forces.append(torch.where(valid, info["grip_force"], 0.))
        grasp_streak = torch.where(valid & info["grasp"], grasp_streak + 1, 0)
        grasped |= grasp_streak >= GRASP_STEPS
        released |= valid & grasped & info["released"]
        first = torch.where((first < 0) & valid & info["success"], step + 1, first)
        for name, value in info["terms"].items():
            term_sum[name] = term_sum.get(name, 0.) + torch.where(active, value, 0.).sum()
        for name, value in info.get("action_metrics", {}).items():
            action_sum[name] = action_sum.get(name, 0.) + torch.where(valid, value, 0.).sum()
        if stages:
            for name, value in info["stages"].items():
                stage_log.add(name, torch.where(valid[:, None], value, 0.), valid[:, None].expand_as(value),
                              env.limit - 1e-3 if name == "applied" else .999)
        for name, value in getattr(ctrl, "residual_stages", {}).items():
            stage_log.add(name, torch.where(valid[:, None], value, 0.), valid[:, None].expand_as(value), ctrl.residual_bound or .999)
    error = info[ERR_KEY]
    success = info["success"] & ~invalid
    worst = torch.where(invalid, torch.inf, error + 4 * (~success).float()).argmax().item()
    tau, sat, rate = map(torch.stack, (peak, saturations, rates))
    valid_sat, valid_rate = sat[torch.isfinite(sat)], rate[torch.isfinite(rate)]
    angle = tail(error, ~invalid)
    time_to_success = tail(first[success] * env.ctrl_dt) if success.any() else None
    worst_params = {key: value[worst].item() for key, value in env.params.items()}
    worst_params.update(start=env.start[worst].tolist(), yaw=env.yaw[worst].item())
    stage_summary = stage_log.summary()
    return {"n": n, "seed": seed, "success": success.float().mean().item(), "success_count": success.sum().item(),
            "violation_rate": ((joint > 0) | invalid).float().mean().item(), "joint_limit_violation_rate": (joint > 0).float().mean().item(),
            "joint_limit_step_rate": (joint.sum() / valid_steps.sum().clamp_min(1)).item(), "peak_tau": tail(tau.amax(0)),
            "sat_frac": tail(sat.nansum(0) / valid_steps.clamp_min(1)), "torque_saturation_rate": valid_sat.mean().item(),
            "act_step_max": tail(rate.nan_to_num(nan=0.).amax(0)),
            "action_rate_p95": torch.quantile(valid_rate, .95).item() if valid_rate.numel() else float("nan"),
            ERR_KEY: angle, "time_to_success": time_to_success, "peak_gripper_force": tail(torch.stack(grip_forces).amax(0)),
            "diverged_count": invalid.sum().item(),
            "reward_terms": {key: (value / active.numel()).item() for key, value in term_sum.items()},
            "worst_episode": {"index": worst, ERR_KEY: None if invalid[worst] else error[worst].item(),
                              "diverged": bool(invalid[worst]), "params": worst_params},
            "extra": {"err_p50": angle["p50"], "constraint_rows_max": peak_rows.item(),
                      "grasp_success": grasped.float().mean().item(), "release_rate": released.float().mean().item(),
                      "pushed_rate": info["push"].float().mean().item(), "diverged_count": invalid.sum().item(),
                      **{name: (value / valid_steps.sum().clamp_min(1)).item()
                         for name, value in action_sum.items() if name != "diverged_rate"},
                      **{f"{name}/{key}": value for name, stats in stage_summary.items() if name.startswith("residual_")
                         for key, value in stats.items()}},
            **({"stages": stage_summary} if stages else {}),
            **({"supervisor": ctrl.summary()} if supervised else {})}


def eval_suite(ctrl, base, conds=None, n=240, seed=123, device="cuda", stages=True):
    return {name: evaluate(ctrl, base, CONDITIONS[name], n, seed, device, stages) for name in (conds or CONDITIONS)}


@torch.no_grad()
def scenario_frames(ctrl, cfg, condition, device, title, size, index=0, seed=123):
    import mujoco as mj
    from PIL import Image, ImageDraw

    dr = CONDITIONS[condition]
    n = 15 if dr == "none" else 240
    env = PandaBottle(replace(cfg, dr=dr, num_envs=n, seed=seed, strong_push=False), device, evaluation=True, fixed=dr == "none")
    ctrl = supervise_residual(ctrl, env, make_expert)
    step_env = env.step_residual if getattr(ctrl, "residual", False) else env.step
    od = env.observe(torch.ones_like(env.t, dtype=torch.bool))
    qpos = [env.qpos[index].clone()]
    angles, heights, grasps, stable, pushes, stages = [np.pi / 2], [env.qpos[index, 11].item()], [False], [False], [False], {}
    diverged_at = None
    for step in range(env.max_steps):
        od, _, _, info = step_env(ctrl(od, env))
        if info["diverged"][index]:
            diverged_at = (step + 1) * env.ctrl_dt
            break
        qpos.append(env.qpos[index].clone())
        for track, key in ((angles, ERR_KEY), (heights, "height"), (grasps, "grasp"), (stable, "stable"), (pushes, "push")):
            track.append(info[key][index].item())
        for key, value in info["stages"].items():
            stages.setdefault(key, []).append(value[index].tolist())
    m, data = env.m, mj.MjData(env.m)
    size_scale = env.params["object_size"][index].item()
    m.geom_size[env.bottle_geom] *= size_scale
    m.site_pos[m.site("bottle_top").id, 2] *= size_scale
    m.site_size[m.site("bottle_top").id, 0] *= size_scale
    camera = mj.MjvCamera()
    camera.lookat[:] = [.39, 0., .37]
    camera.azimuth, camera.elevation, camera.distance = 128, -21, 1.52
    frames = []
    with mj.Renderer(m, size[1], size[0]) as renderer:
        for k, q in enumerate(torch.stack(qpos).cpu().numpy()):
            data.qpos[:] = q
            mj.mj_forward(m, data)
            renderer.update_scene(data, camera)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, size[0], 48), fill=(22, 26, 31))
            draw.text((10, 7), title, fill="white")
            status = f"{k * env.ctrl_dt:.2f} s    Tilt {np.rad2deg(angles[k]):.1f} deg    Grasp {int(grasps[k])}    Stable {int(stable[k])}"
            if diverged_at is not None and k == len(qpos) - 1:
                status = f"Simulation diverged at {diverged_at:.2f} s"
            draw.text((10, 26), status, fill="white")
            frames.append(np.asarray(frame))
    return frames, {ERR_KEY: angles[-1] if diverged_at is None else None, "diverged_at": diverged_at,
                    "tilt": angles, "height": heights, "grasp": grasps, "stable": stable, "pushed": pushes, "stages": stages}
