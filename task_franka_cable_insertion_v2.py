"""Search for and seat a tethered connector with a Franka Panda on MuJoCo Warp."""

import os
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch

from actuator_realism import ActuatorCalibration, ActuatorDRCfg, ActuatorRealism, ActuatorRealismCfg
from common import StageLog, refresh_subtree_mass, tail

HOME = (0., -.45, 0., -2.15, 0., 1.75, .78, .04, .04)
TABLE_Z = .20
ANCHOR = (.34, -.17, TABLE_Z + .015)
SOCKET = (.53, .07, TABLE_Z)
SEGMENT_LENGTH = .067
SEGMENT_RADIUS = .006
SEGMENT_MASS = .016
PLUG_MASS = .045
PIN_RADIUS = .010
PIN_HALF_LENGTH = .018
TIP_OFFSET = .060
BORE_HALF_WIDTH = .0120
BORE_DEPTH = .036
BORE_BOTTOM = .007
CHAMFER_HEIGHT = .004
CHAMFER_ANGLE = np.deg2rad(30)
ALIGN_CLEARANCE = .047
FRAME_DIM = 63
ACTION_SCALE = .08
KP = (650, 650, 550, 550, 240, 220, 140)
KD = (32, 32, 27, 27, 11, 10, 7)
SETTLE_S = .45
SETTLE_LINEAR_SPEED = .035
SETTLE_ANGULAR_SPEED = .40
TILT_COS = np.cos(np.deg2rad(12))
DEFAULT_EVAL_N = 240

# Spring reference and reset pose. The last link rises to the plug handle.
STAGING_YAW = (-1.218, .954, 1.147, 1.235, -.343)
STAGING_PITCH = -np.arcsin((TABLE_Z + TIP_OFFSET + .001 - ANCHOR[2]) / SEGMENT_LENGTH)
STAGING_GIMBAL = .20 - sum(STAGING_YAW)
STAGING = (*[angle for yaw in STAGING_YAW[:-1] for angle in (yaw, 0.)],
           STAGING_YAW[-1], STAGING_PITCH, -STAGING_PITCH, 0., STAGING_GIMBAL)


@dataclass
class Sim:
    dt: float = .0025
    decimation: int = 10
    steps: int = 360
    solver_iterations: int = 24
    contacts_per_world: int = 144
    constraint_rows: int = 1024


@dataclass
class Cfg:
    xml_path: str = field(default_factory=lambda: os.environ.get("FLATRL_PANDA_XML", ""))
    num_envs: int = 512
    seed: int = 0
    sim: Sim = field(default_factory=Sim)
    dr: str = "train"
    history: int = 4
    oracle_pose: bool = False
    realism: ActuatorRealismCfg = field(default_factory=lambda: ActuatorRealismCfg(
        enabled=True, randomize=True, cal=ActuatorCalibration(
            tau_0=0., w_no_load=2.6, regen_limit_scale=1., tau_coulomb=.25, tau_stiction=.45,
            v_stribeck=.08, v_smooth=.01, b_viscous=.10, backlash_half=.0010,
            compliance_k=6500., compliance_d=50., action_latency_steps=1, sensor_latency_steps=1)))
    strong_push: bool = True
    eval_train_n: int = DEFAULT_EVAL_N
    preflight: bool = False


DR = {
    "mass": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "damping": ((.75, 1.25), ((.50, .72), (1.28, 1.65))),
    "friction": ((.75, 1.25), ((.45, .72), (1.28, 1.75))),
    "gain": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "plug_mass": ((.75, 1.30), ((.45, .70), (1.35, 1.90))),
    "plug_friction": ((.78, 1.22), ((.45, .72), (1.28, 1.65))),
    "cable_stiffness": ((.60, 1.80), ((.30, .55), (1.90, 2.80))),
    "cable_damping": ((.60, 1.70), ((.30, .55), (1.80, 2.60))),
    "plug_size": ((.96, 1.04), ((.92, .95), (1.05, 1.08))),
    # XY is a radius in metres. Yaw and tilt are angles in degrees.
    "socket_xy": ((0., .035), ((.036, .043), (.044, .050))),
    "socket_yaw": ((-12., 12.), ((-28., -13.), (13., 28.))),
    "socket_tilt": ((0., 3.), ((3.1, 4.5), (4.6, 6.))),
}
NOMINAL_POSE = {"socket_xy": (0., .015), "socket_yaw": (0., 0.), "socket_tilt": (0., 0.)}
POSE_BIAS = {
    "none": ((.004, .0085), (-3., 3.), (0., 1.5)),
    "train": ((.004, .010), (-5., 5.), (0., 2.5)),
    "holdout": ((.009, .013), ((-8., -5.), (5., 8.)), (2.5, 4.)),
}
# Latency ranges are inclusive offsets from calibration, as in ActuatorDRCfg.
REALISM_DR = {
    "none": ActuatorDRCfg(),
    "train": ActuatorDRCfg(
        tau_0=(.88, 1.05), w_no_load=(.85, 1.10), tau_coulomb=(.7, 1.4), tau_stiction=(.7, 1.4),
        b_viscous=(.7, 1.4), backlash_half=(.6, 1.4), compliance_k=(.75, 1.25), compliance_d=(.75, 1.25),
        action_latency_steps=(-1, 0), sensor_latency_steps=(-1, 0)),
    "holdout": ActuatorDRCfg(
        tau_0=(.78, .87), w_no_load=(.72, .84), tau_coulomb=(1.45, 2.), tau_stiction=(1.45, 2.),
        b_viscous=(1.45, 2.), backlash_half=(1.45, 2.), compliance_k=(.55, .72), compliance_d=(.55, .72),
        action_latency_steps=(0, 1), sensor_latency_steps=(0, 1)),
}
NOISE = {"none": (0., 0.), "train": (.001, .004), "holdout": (.0045, .009)}
DELAYS = {"none": (0, 1), "train": (0, 1), "holdout": (0, 1)}
CONDITIONS = {"nominal": "none", "train_dr": "train", "holdout_dr": "holdout"}
ERR_KEY = "insertion_error"
TRAIN_CONDITION = "train_dr"
TRAIN_EVAL_ONLY = True
PROGRESS_SCENARIO = "nominal"


class Phase(IntEnum):
    APPROACH_PLUG = 0
    DESCEND_GRASP = 1
    CLOSE_GRIP = 2
    LIFT_PLUG = 3
    ALIGN_SOCKET = 4
    PRE_INSERT = 5
    PUSH_SEAT = 6
    HOLD = 7
    RELEASE = 8
    RETREAT = 9
    DONE = 10


def make_spec(cfg):
    import mujoco as mj

    path = Path(cfg.xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Set FLATRL_PANDA_XML or task.xml_path to Menagerie panda.xml (got {cfg.xml_path!r})")
    spec = mj.MjSpec.from_file(str(path))
    spec.modelname = "franka_cable_insertion_v2"
    spec.option.timestep = cfg.sim.dt
    spec.option.iterations = cfg.sim.solver_iterations
    spec.body("hand").add_site(name="tcp", pos=[0, 0, .1034], size=[.012], rgba=[0, .7, 1, .5])
    spec.delete(spec.key("home"))
    for body in spec.bodies[1:]:
        body.gravcomp = 1.
    for index in range(1, 8):
        spec.joint(f"joint{index}").frictionloss = .08
        actuator = spec.actuator(f"actuator{index}")
        actuator.gainprm[0] = KP[index - 1]
        actuator.biasprm[1:3] = [-KP[index - 1], -KD[index - 1]]
    gripper = spec.actuator("actuator8")
    gripper.gainprm[0] = 40. / 255.
    gripper.biasprm[1:3] = [-1000., -12.]
    # The Panda retains its original contacts and finger synchronizer.
    # New groups: support=2, plug=4, cable=8. Only fingers accept the plug.
    for name in ("left_finger", "right_finger"):
        for geom in spec.body(name).geoms:
            geom.friction[0] = .95
            if geom.contype or geom.conaffinity:
                geom.conaffinity |= 4

    box, cylinder, capsule = mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_CAPSULE
    spec.worldbody.add_geom(name="table", pos=[.50, 0, TABLE_Z - .035], type=box, size=[.28, .28, .035],
                            friction=[.45, .005, .0001], rgba=[.31, .36, .44, 1], contype=2, conaffinity=1 | 4 | 8)
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, .1],
                            rgba=[.23, .27, .31, 1], contype=2, conaffinity=4 | 8)
    spec.worldbody.add_geom(name="cable_anchor", type=cylinder, pos=ANCHOR, size=[.014, .015],
                            rgba=[.31, .33, .37, 1], contype=0, conaffinity=0)

    link = spec.worldbody
    for index in range(5):
        name = f"cable_seg{index}"
        link = link.add_body(name=name, pos=ANCHOR if index == 0 else [SEGMENT_LENGTH, 0., 0.])
        for joint, axis, angle in zip(("yaw", "pitch"), ([0, 0, 1], [0, 1, 0]), STAGING[2 * index:2 * index + 2]):
            link.add_joint(name=f"{name}_{joint}", axis=axis, armature=.0025, damping=.08, stiffness=.025,
                           springref=angle, limited=1, range=np.deg2rad([-75., 75.]))
        link.add_geom(name=name, type=capsule, fromto=[0, 0, 0, SEGMENT_LENGTH, 0, 0], size=[SEGMENT_RADIUS],
                      mass=SEGMENT_MASS, rgba=[.12, .13, .15, 1], contype=8, conaffinity=0, friction=[.35, .005, .0001])
        link.add_site(name=f"{name}_collar", type=cylinder, pos=[.008, 0, 0], zaxis=[1, 0, 0],
                      size=[.0065, .004], rgba=[.98, .8, .11, 1])

    plug = link.add_body(name="plug", pos=[SEGMENT_LENGTH, 0, 0])
    for name, axis, angle in zip(("pitch", "roll", "yaw"), ([0, 1, 0], [1, 0, 0], [0, 0, 1]), STAGING[-3:]):
        plug.add_joint(name=f"plug_{name}", axis=axis, armature=.002, damping=.04, stiffness=.015,
                       springref=angle, limited=1, range=np.deg2rad([-100., 100.]))
    plug.add_geom(name="plug_handle", type=box, size=[.017, .013, .018], mass=.75 * PLUG_MASS, condim=4,
                  friction=[.95, .012, .0001], rgba=[.92, .42, .12, 1], contype=4, conaffinity=0, priority=1)
    plug.add_geom(name="plug_pin", type=cylinder, size=[PIN_RADIUS, PIN_HALF_LENGTH], pos=[0, 0, PIN_HALF_LENGTH - TIP_OFFSET],
                  mass=.25 * PLUG_MASS, condim=4, friction=[.48, .008, .0001], rgba=[.22, .62, .78, 1],
                  contype=4, conaffinity=0, priority=1)
    plug.add_site(name="plug_neck", type=cylinder, pos=[0, 0, -.021], size=[.008, .004], rgba=[.22, .62, .78, 1])
    plug.add_site(name="plug_grasp", size=[.002], rgba=[1, .73, .37, .6])
    plug.add_site(name="plug_tip", pos=[0, 0, -TIP_OFFSET], size=[.002], rgba=[.6, .9, 1, .7])

    fixture = spec.worldbody.add_body(name="socket_fixture", pos=SOCKET, mocap=1)
    slate, collar = [.22, .25, .30, 1], [.18, .72, .58, 1]
    half_height = (BORE_DEPTH - CHAMFER_HEIGHT) / 2
    wall = .012
    fixture.add_geom(name="socket_floor", type=box, pos=[0, 0, BORE_BOTTOM - .004],
                     size=[BORE_HALF_WIDTH + 2 * wall] * 2 + [.004], rgba=slate, contype=2, conaffinity=1 | 4 | 8)
    for index in range(4):
        # One cross-section along +X, rotated around the bore for the other sides.
        yaw = index * np.pi / 2
        thickness = .005
        for name, radial, z, pitch, size, rgba in (
            ("bore", BORE_HALF_WIDTH + wall, BORE_BOTTOM + half_height, 0.,
             [wall, BORE_HALF_WIDTH + 2 * wall, half_height], slate),
            ("chamfer", BORE_HALF_WIDTH + CHAMFER_HEIGHT / 2 * np.tan(CHAMFER_ANGLE) + thickness * np.cos(CHAMFER_ANGLE),
             BORE_BOTTOM + BORE_DEPTH - CHAMFER_HEIGHT / 2 - thickness * np.sin(CHAMFER_ANGLE), CHAMFER_ANGLE,
             [thickness, BORE_HALF_WIDTH + 2 * wall, CHAMFER_HEIGHT / (2 * np.cos(CHAMFER_ANGLE))], collar),
        ):
            cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
            cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
            fixture.add_geom(name=f"socket_{name}{index}", type=box, pos=[radial * np.cos(yaw), radial * np.sin(yaw), z],
                             quat=[cy * cp, -sy * sp, cy * sp, sy * cp], size=size, rgba=rgba, contype=2, conaffinity=1 | 4 | 8)
    fixture.add_site(name="socket_target", pos=[0, 0, BORE_BOTTOM], size=[.003], rgba=[.18, .72, .58, .7])
    fixture.add_site(name="socket_entry", pos=[0, 0, BORE_BOTTOM + BORE_DEPTH], size=[.003], rgba=[.18, .72, .58, .4])
    spec.worldbody.add_light(pos=[.1, -.6, 1.8], dir=[0, .4, -1])
    spec.add_key(name="home", qpos=[*HOME, *STAGING], ctrl=[*HOME[:7], 255.])
    return spec


def make_model(cfg):
    return make_spec(cfg).compile()


def encoder_chain(model, site):
    import mujoco as mj

    data = mj.MjData(model)
    data.qpos[:7] = 0.
    mj.mj_kinematics(model, data)
    bodies = model.jnt_bodyid[:7]
    world = np.broadcast_to(np.eye(4), (8, 4, 4)).copy()
    world[:7, :3, :3] = data.xmat[bodies].reshape(7, 3, 3)
    world[:7, :3, 3] = data.xpos[bodies]
    world[7, :3, :3] = data.site_xmat[site].reshape(3, 3)
    world[7, :3, 3] = data.site_xpos[site]
    return np.linalg.inv(np.concatenate((np.eye(4)[None], world[:-1]))) @ world


class ScriptedExpert:
    """State-driven cable insertion with damped least-squares wrist control."""

    def __init__(self, device):
        self.weight = torch.tensor([1., 1., 1., .40, .40, .40], device=device)
        self.regularizer = .060 ** 2 * torch.eye(6, device=device)

    def act(self, state):
        jac, error, velocity, grip = state
        jac = self.weight[:, None] * jac
        jac_t = jac.transpose(1, 2)
        correction = torch.linalg.solve_ex(jac @ jac_t + self.regularizer, (self.weight * error)[..., None]).result
        offset = .40 * (jac_t @ correction).squeeze(-1) - .014 * velocity
        request = (offset / ACTION_SCALE).clamp(-1., 1.)
        return torch.cat((request, grip), -1)


class PandaCableInsertionV2:
    action_dim = 8

    def __init__(self, cfg, device, evaluation=False):
        import mujoco_warp as mw
        import warp as wp

        if not str(device).startswith("cuda"):
            raise ValueError("franka_cable_insertion_v2 requires CUDA for MuJoCo Warp")
        if cfg.dr not in NOISE or cfg.history < 1:
            raise ValueError(f"Invalid dr or history: {cfg.dr}, {cfg.history}")
        self.cfg, self.device, self.num_envs = cfg, device, cfg.num_envs
        self.evaluation = evaluation
        self.max_steps = cfg.sim.steps
        self.ctrl_dt = cfg.sim.dt * cfg.sim.decimation
        self.settle_steps = int(np.ceil(SETTLE_S / self.ctrl_dt))
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        self.m, self.wp, self.mw = make_model(cfg), wp, mw
        self.site = self.m.site("tcp").id
        self.grasp_site = self.m.site("plug_grasp").id
        self.tip_site = self.m.site("plug_tip").id
        self.entry_site = self.m.site("socket_entry").id
        self.target_site = self.m.site("socket_target").id
        self.plug_body = self.m.body("plug").id
        self.first_link = self.m.body("cable_seg0").id
        self.cable_bodies = slice(self.first_link, self.plug_body + 1)
        self.root = self.m.body_rootid[self.plug_body]
        self.fixture = self.m.body("socket_fixture").id
        self.socket_mocap = self.m.body_mocapid[self.fixture]
        self.pin = self.m.geom("plug_pin").id
        self.plug_geoms = [self.m.geom(name).id for name in ("plug_handle", "plug_pin")]
        n = cfg.num_envs
        wp.init()
        self.physics_stream = wp.Stream(device=device)
        self.torch_physics_stream = torch.cuda.ExternalStream(self.physics_stream.cuda_stream, device=device)
        varying = ("body_mass", "body_subtreemass", "body_inertia", "body_invweight0", "dof_invweight0", "dof_damping",
                   "dof_frictionloss", "jnt_stiffness", "actuator_gainprm", "actuator_biasprm",
                   "geom_size", "geom_aabb", "geom_rbound", "geom_friction")
        with self.scope():
            self.wm = mw.put_model(self.m, {key: n for key in varying})
            self.wd = mw.make_data(self.m, nworld=n, nconmax=cfg.sim.contacts_per_world, njmax=cfg.sim.constraint_rows)
            self.force_samples = wp.zeros((cfg.sim.decimation, n, self.m.nu), dtype=wp.float32, device=device)
            self.row_samples = wp.zeros((cfg.sim.decimation, n), dtype=wp.int32, device=device)
            self.contact_samples = wp.zeros(cfg.sim.decimation, dtype=wp.int32, device=device)
        self.qpos, self.qvel, self.ctrl = (wp.to_torch(getattr(self.wd, key)) for key in ("qpos", "qvel", "ctrl"))
        self.warm, self.force, self.push = (wp.to_torch(getattr(self.wd, key)) for key in ("qacc_warmstart", "actuator_force", "qfrc_applied"))
        self.plug_push = wp.to_torch(self.wd.xfrc_applied)[:, self.plug_body, :3]
        self.sim_time = wp.to_torch(self.wd.time)
        self.site_pos = wp.to_torch(self.wd.site_xpos)
        self.pos = self.site_pos[:, self.site]
        self.tip = self.site_pos[:, self.tip_site]
        self.plug_pos = self.site_pos[:, self.grasp_site]
        self.entry = self.site_pos[:, self.entry_site]
        self.target = self.site_pos[:, self.target_site]
        self.body_pos, self.body_quat, self.body_rot, self.body_vel, self.subtree_com = (
            wp.to_torch(getattr(self.wd, key)) for key in ("xpos", "xquat", "xmat", "cvel", "subtree_com"))
        self.plug_axis = self.body_rot[:, self.plug_body, :, 2]
        self.grip_axis = self.body_rot[:, self.plug_body, :, 1]
        self.socket_axis = self.body_rot[:, self.fixture, :, 2]
        self.mocap_pos = wp.to_torch(self.wd.mocap_pos)[:, self.socket_mocap]
        self.mocap_quat = wp.to_torch(self.wd.mocap_quat)[:, self.socket_mocap]
        self.sampled_force = wp.to_torch(self.force_samples)
        self.sampled_rows = wp.to_torch(self.row_samples)
        self.sampled_contacts = wp.to_torch(self.contact_samples)
        self.home = self.tensor(self.m.key("home").qpos)
        self.world = torch.arange(n, device=device)
        self.up = self.tensor([0., 0., 1.])
        self.encoder_chain = self.tensor(encoder_chain(self.m, self.site))
        self.joint_rotation = torch.eye(4, device=device).repeat(n, 8, 1, 1)
        self.lo, self.hi = self.tensor(self.m.jnt_range[:7]).T
        self.limit = self.tensor(self.m.actuator_forcerange[:, 1])
        self.params = {name: self.scale(name) for name in DR}
        self.params["noise"] = self.uniform((n, 1), *NOISE[cfg.dr])
        self.params["delay"] = torch.randint(*DELAYS[cfg.dr], (n, 1), device=device, generator=self.gen)
        azimuth = self.uniform((n, 1), -np.pi, np.pi)
        self.params["socket_dx"] = self.params["socket_xy"] * azimuth.cos()
        self.params["socket_dy"] = self.params["socket_xy"] * azimuth.sin()
        self.params["socket_tilt_dir"] = self.uniform((n, 1), -np.pi, np.pi)
        self.socket_position = self.tensor(SOCKET) + torch.cat((self.params["socket_dx"], self.params["socket_dy"],
                                                               torch.zeros_like(azimuth)), -1)
        half_tilt = self.params["socket_tilt"].deg2rad() / 2
        half_yaw = self.params["socket_yaw"].deg2rad() / 2
        tilt_dir = self.params["socket_tilt_dir"] - half_yaw
        self.socket_quaternion = torch.cat((half_tilt.cos() * half_yaw.cos(), half_tilt.sin() * tilt_dir.cos(),
                                            half_tilt.sin() * tilt_dir.sin(), half_tilt.cos() * half_yaw.sin()), -1)
        self.disturbances = []
        for index in range(2):
            direction = self.uniform((n, 1), -np.pi, np.pi)
            strength = {"none": (0., 0.), "train": (.35, 1.1), "holdout": (.85, 2.0)}[cfg.dr]
            impulse = self.uniform((n, 1), *strength) * torch.cat((direction.cos(), direction.sin(), self.uniform((n, 1), .4, .85)), -1)
            self.disturbances.append(impulse)
            for axis, value in zip("xyz", impulse.split(1, dim=1)):
                self.params[f"push{index}_{axis}"] = value
        self.apply_dr()
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.settle = torch.zeros_like(self.t)
        self.phase = torch.zeros_like(self.t)
        self.phase_ticks = torch.zeros_like(self.t)
        self.hold_only = torch.zeros_like(self.t, dtype=torch.bool)
        self.start_pose = torch.zeros((n, 7), device=device)
        self.milestones = torch.zeros((n, 4), dtype=torch.bool, device=device)
        self.actions = torch.zeros((n, max(DELAYS[cfg.dr]), self.action_dim), device=device)
        self.history = torch.zeros((n, cfg.history, FRAME_DIM), device=device)
        self.camera_frame = torch.zeros((n, 18), device=device)
        self.last_cmd_q = torch.zeros_like(self.ctrl[:, :7])
        self.socket_bias_xy = torch.zeros_like(self.entry)
        self.socket_bias_axis = torch.zeros_like(self.socket_axis)
        self.est_socket_axis = self.socket_bias_axis
        for name in ("bias_x", "bias_y", "bias_r", "bias_yaw_deg", "bias_tilt_deg", "bias_tilt_dir"):
            self.params[name] = torch.zeros((n, 1), device=device)
        realism = replace(cfg.realism, randomize=cfg.dr != "none", dr=REALISM_DR[cfg.dr])
        gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
        self.realism = ActuatorRealism(realism, n, 7, self.ctrl_dt, device, gen, self.limit[:7])
        self.servo_kp = self.tensor(KP) * self.params["gain"]
        self.servo_kd = self.tensor(KD) * self.params["gain"]
        self.graph = None
        od = self.reset()
        self.obs_dim = od["obs"].shape[-1]
        self.priv_dim = od["priv"].shape[-1]

    def scope(self):
        return self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False)

    def tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def uniform(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.device)

    def scale(self, name):
        shape = (self.num_envs, 1)
        train, (low, high) = DR[name]
        if self.cfg.dr == "none":
            if name in NOMINAL_POSE:
                return self.uniform(shape, *NOMINAL_POSE[name])
            return torch.ones(shape, device=self.device)
        if self.cfg.dr == "train":
            return self.uniform(shape, *train)
        return torch.where(self.uniform(shape, 0, 1) < .5, self.uniform(shape, *low), self.uniform(shape, *high))

    def apply_dr(self):
        model = self.wm
        for name, param in (("body_mass", "mass"), ("body_inertia", "mass"), ("body_invweight0", "mass"),
                            ("dof_invweight0", "mass"), ("dof_damping", "damping"), ("dof_frictionloss", "friction"),
                            ("actuator_gainprm", "gain"), ("actuator_biasprm", "gain")):
            array = self.wp.to_torch(getattr(model, name))
            count = self.first_link if name.startswith("body") else (9 if name == "dof_invweight0" else 7)
            scale = self.params[param]
            if "invweight" in name:
                scale = scale.reciprocal()
            array[:, :count] *= scale.reshape(self.num_envs, *([1] * (array.ndim - 1)))
        size, mass, friction = (self.params[f"plug_{key}"] for key in ("size", "mass", "friction"))
        self.wp.to_torch(model.body_mass)[:, self.plug_body] *= mass[:, 0]
        self.wp.to_torch(model.body_inertia)[:, self.plug_body] *= mass
        self.wp.to_torch(model.body_invweight0)[:, self.plug_body] /= mass
        self.wp.to_torch(model.dof_damping)[:, 9:] *= self.params["cable_damping"]
        self.wp.to_torch(model.jnt_stiffness)[:, 9:] *= self.params["cable_stiffness"]
        radius = PIN_RADIUS * size[:, 0]
        self.wp.to_torch(model.geom_size)[:, self.pin, 0] = radius
        self.wp.to_torch(model.geom_rbound)[:, self.pin] = (radius.square() + PIN_HALF_LENGTH ** 2).sqrt()
        self.wp.to_torch(model.geom_aabb)[:, self.pin, 1, :2] = radius[:, None]
        self.wp.to_torch(model.geom_friction)[:, self.plug_geoms, 0] *= friction
        refresh_subtree_mass(self.wp.to_torch(model.body_mass), self.wp.to_torch(model.body_subtreemass), self.m.body_parentid)

    def reset_state(self, mask):
        reset = mask[:, None]
        q = self.home.expand(self.num_envs, -1).clone()
        q[:, :7] += self.uniform((self.num_envs, 7), -.035, .035)
        # Jitter yaw only to preserve initial clearance above the table.
        yaw = self.uniform((self.num_envs, 5), -.025, .025)
        q[:, 9:19:2] += yaw
        q[:, -1] -= yaw.sum(-1)
        self.qpos.copy_(torch.where(reset, q, self.qpos))
        self.mocap_pos.copy_(torch.where(reset, self.socket_position, self.mocap_pos))
        self.mocap_quat.copy_(torch.where(reset, self.socket_quaternion, self.mocap_quat))
        for value in (self.qvel, self.warm, self.push, self.plug_push):
            value.masked_fill_(reset, 0.)
        self.sim_time.masked_fill_(mask, 0.)
        for value in (self.t, self.settle, self.phase, self.phase_ticks):
            value.masked_fill_(mask, 0)
        self.milestones.masked_fill_(reset, False)
        self.hold_only.masked_fill_(mask, False)
        self.actions.masked_fill_(reset[..., None], 0.)
        self.actions[..., 7].masked_fill_(reset, 1.)
        self.ctrl[:, :7].copy_(torch.where(reset, q[:, :7], self.ctrl[:, :7]))
        self.ctrl[:, 7].masked_fill_(mask, 255.)
        self.last_cmd_q.copy_(torch.where(reset, q[:, :7], self.last_cmd_q))
        self.realism.reset(mask)
        self.reset_pose_bias(reset)

    def reset_pose_bias(self, reset):
        shape = (self.num_envs, 1)
        radius, yaw, tilt = POSE_BIAS[self.cfg.dr]
        azimuth = self.uniform(shape, 0., 2 * np.pi)
        tilt_dir = self.uniform(shape, 0., 2 * np.pi)
        r = self.uniform(shape, *radius)
        yaw_deg = (self.uniform(shape, *yaw) if self.cfg.dr != "holdout" else
                   torch.where(self.uniform(shape, 0., 1.) < .5,
                               self.uniform(shape, *yaw[0]), self.uniform(shape, *yaw[1])))
        tilt_deg = self.uniform(shape, *tilt)
        if self.cfg.oracle_pose:
            r = yaw_deg = tilt_deg = tilt_dir = torch.zeros_like(azimuth)
        x, y = r * azimuth.cos(), r * azimuth.sin()
        self.socket_bias_xy.copy_(torch.where(reset, torch.cat((x, y, torch.zeros_like(r)), -1), self.socket_bias_xy))
        for name, value in (("bias_x", x), ("bias_y", y), ("bias_r", r), ("bias_yaw_deg", yaw_deg),
                            ("bias_tilt_deg", tilt_deg), ("bias_tilt_dir", tilt_dir)):
            self.params[name].copy_(torch.where(reset, value, self.params[name]))

    def kin(self):
        self.mw.kinematics(self.wm, self.wd)
        self.mw.com_pos(self.wm, self.wd)
        self.mw.com_vel(self.wm, self.wd)

    def reset(self):
        mask = torch.ones_like(self.t, dtype=torch.bool)
        self.reset_state(mask)
        with self.scope():
            self.kin()
        return self.observe(mask)

    @property
    def est_entry(self):
        return self.entry - self.socket_bias_xy

    def sensors(self):
        # Apply the camera tilt in the socket frame. Yaw rotates the tilt
        # direction about the bore, without changing the angle to the true axis.
        azimuth = self.params["bias_tilt_dir"] - self.params["bias_yaw_deg"].deg2rad()
        tilt = self.params["bias_tilt_deg"].deg2rad()
        axis = torch.cat((tilt.sin() * azimuth.cos(), tilt.sin() * azimuth.sin(), tilt.cos()), -1)
        self.socket_bias_axis.copy_((self.body_rot[:, self.fixture] @ axis[..., None]).squeeze(-1))
        grip = self.qpos[:, 7:9].sum(-1, keepdim=True)
        return torch.cat((self.qpos[:, :7], self.qvel[:, :7], grip, self.pos, self.plug_pos, self.tip,
                          self.plug_axis, self.grip_axis, self.est_entry, self.est_socket_axis), -1)

    def waypoints(self, sensors):
        tcp, plug, tip, _, _, entry, socket_axis = sensors[:, 15:].unflatten(-1, (7, 3)).unbind(1)
        grasp = plug - .007 * self.up
        approach = grasp + .065 * self.up
        lift = tcp + (TABLE_Z + .124 - tip[:, 2:]).clamp(0., .08) * self.up
        align = tcp + entry + ALIGN_CLEARANCE * socket_axis - tip
        preinsert = tcp + entry + .007 * socket_axis - tip
        push = tcp + (entry - (BORE_DEPTH + .010) * socket_axis - tip).clamp(-.030, .030)
        # Maintain axial preload without recentering on the camera estimate.
        hold_error = ((entry - tip) * socket_axis).sum(-1, keepdim=True) - (BORE_DEPTH + .004)
        hold = tcp + hold_error.clamp(-.012, .012) * socket_axis
        retreat = entry + .13 * self.up
        goals = torch.stack((approach, grasp, grasp, lift, align, preinsert, push, hold, tcp, retreat, retreat), 1)
        return goals[self.world, self.phase]

    def advance_expert(self, sensors, reset):
        grip = sensors[:, 14]
        tcp, plug, tip, plug_axis, _, entry, socket_axis = sensors[:, 15:].unflatten(-1, (7, 3)).unbind(1)
        target = entry - BORE_DEPTH * socket_axis
        axial = ((tip - target) * socket_axis).sum(-1)
        radial = (tip - target - axial[:, None] * socket_axis).norm(dim=-1)
        upright = (plug_axis * socket_axis).sum(-1) >= TILT_COS
        err = (self.waypoints(sensors) - tcp).norm(dim=-1)
        phase = self.phase
        elapsed = self.phase_ticks * self.ctrl_dt
        grasped = ((plug - tcp).norm(dim=-1) < .035) & (grip > .015) & (grip < .057)
        carrying = (phase >= Phase.LIFT_PLUG) & (phase <= Phase.HOLD)
        seated = (radial < .024) & (axial.abs() < .008) & upright
        holding = (radial <= .024) & (axial.abs() <= .010) & upright
        preinsert_ready = ((radial < .024) & (axial < BORE_DEPTH + .011) & upright
                           | (elapsed >= .25) & (radial < .028))
        tracking = (
            ((phase == Phase.APPROACH_PLUG) & (err < .018))
            | ((phase == Phase.DESCEND_GRASP) & (err < .006))
            | ((phase == Phase.CLOSE_GRIP) & (elapsed >= .20) & grasped)
            | ((phase == Phase.LIFT_PLUG) & (tip[:, 2] >= TABLE_Z + .093))
            | ((phase == Phase.ALIGN_SOCKET) & (err < .012) & upright)
            | ((phase == Phase.PRE_INSERT) & preinsert_ready)
            | ((phase == Phase.PUSH_SEAT) & seated)
            | ((phase == Phase.HOLD) & holding & (elapsed >= .45) & ~self.hold_only)
            | ((phase == Phase.RELEASE) & (grip > .067) & (elapsed >= .125))
            | ((phase == Phase.RETREAT) & (err < .018))
        )
        came_out = (phase >= Phase.RELEASE) & ~holding
        self.hold_only |= came_out
        retry = (carrying & ~grasped & (elapsed >= .075)) | ((phase == Phase.CLOSE_GRIP) & (elapsed >= .50) & ~grasped) | came_out
        misaligned = ((phase == Phase.PRE_INSERT) & (elapsed > .45) & (radial >= .028)
                      | (phase == Phase.PUSH_SEAT) & (elapsed > 1.25) & (axial > BORE_DEPTH - .006)
                      | (phase == Phase.HOLD) & (elapsed > .15) & ~holding)
        next_phase = torch.where(misaligned, Phase.ALIGN_SOCKET, phase + tracking.long())
        next_phase = torch.where(retry | reset, Phase.APPROACH_PLUG, next_phase)
        self.phase_ticks.copy_(torch.where(reset | (next_phase != phase), 0, self.phase_ticks + 1))
        self.phase.copy_(next_phase)

    def observe(self, reset):
        exact = self.sensors()
        noise = self.uniform(exact.shape, -1., 1.) * self.params["noise"]
        noise[:, 14:24] *= .25
        noise[:, 30:33] *= .25
        measured = exact + noise
        camera = measured[:, 18:]
        delayed = (self.params["delay"] > 0) & ~reset[:, None]
        head = measured[:, :18]
        encoders = head[:, :14]
        self.realism.prime_sensor(encoders, reset)
        head = torch.cat((self.realism.delay_sensor(encoders), head[:, 14:]), -1)
        self.measured = torch.cat((head, torch.where(delayed, self.camera_frame, camera)), -1)
        self.camera_frame.copy_(camera)
        self.exact = exact
        self.advance_expert(self.measured, reset)
        tcp, plug, tip, plug_axis, grip_axis, entry, socket_axis = self.measured[:, 15:].unflatten(-1, (7, 3)).unbind(1)
        target = entry - BORE_DEPTH * socket_axis
        progress = torch.stack((self.phase / Phase.DONE, self.t / self.max_steps), -1)
        # Include the handle's jaw axis so pickup yaw is observable to the actor.
        q_err = (self.last_cmd_q - head[:, :7]).clamp(-.5, .5).masked_fill(reset[:, None], 0.)
        tau_norm = (self.force[:, :7] / self.limit[:7]).clamp(-1.5, 1.5).masked_fill(reset[:, None], 0.)
        frame = torch.cat((head, plug - tcp, tip - entry, tip - target, plug_axis, socket_axis, entry - tcp,
                           grip_axis, progress, q_err, tau_norm, self.actions[:, 0]), -1)
        shifted = torch.cat((frame[:, None], self.history[:, :-1]), 1)
        self.history.copy_(torch.where(reset[:, None, None], frame[:, None], shifted))
        cable_pos = self.body_pos[:, self.cable_bodies]
        cable_quat = self.body_quat[:, self.cable_bodies]
        angular, linear = self.body_vel[:, self.cable_bodies].split(3, -1)
        linear = linear + torch.linalg.cross(angular, cable_pos - self.subtree_com[:, self.root, None])
        pose = torch.cat((cable_pos, cable_quat), -1)
        self.start_pose.copy_(torch.where(reset[:, None], pose[:, -1], self.start_pose))
        actuator_params = (value.reshape(self.num_envs, -1) for value in self.realism.params.values()) if self.realism.cfg.enabled else ()
        return {"obs": self.history.flatten(1).clone(),
                "priv": torch.cat((exact[:, :18], pose.flatten(1), torch.cat((linear, angular), -1).flatten(1),
                                   self.body_pos[:, self.fixture], self.body_quat[:, self.fixture], progress,
                                   self.entry, self.socket_axis, self.socket_bias_xy, *self.params.values(), *actuator_params), -1)}

    def expert_state(self, measured):
        sensors = self.measured if measured else self.exact
        q = sensors[:, :7]
        rotor = self.joint_rotation
        rotor[:, :7, 0, 0] = rotor[:, :7, 1, 1] = q.cos()
        rotor[:, :7, 1, 0] = q.sin()
        rotor[:, :7, 0, 1] = -rotor[:, :7, 1, 0]
        poses = self.encoder_chain @ rotor
        for stride in (1, 2, 4):
            poses = torch.cat((poses[:, :stride], poses[:, :-stride] @ poses[:, stride:]), 1)
        axes, anchors, position = poses[:, :7, :3, 2], poses[:, :7, :3, 3], poses[:, 7, :3, 3]
        jac = torch.cat((torch.linalg.cross(axes, position[:, None] - anchors), axes), -1).transpose(1, 2)
        rotation = poses[:, 7, :3, :3]
        plug_axis, jaw, socket_axis = sensors[:, 24:27], sensors[:, 27:30], sensors[:, 33:36]
        carrying = (self.phase >= Phase.LIFT_PLUG) & (self.phase <= Phase.HOLD)
        # Match the handle on pickup. During insertion, tilt the wrist to
        # correct the measured plug axis, keeping the current wrist yaw.
        down = -torch.nn.functional.normalize(plug_axis + .55 * self.up, dim=-1)
        jaw = torch.where((jaw * rotation[:, :, 1]).sum(-1, keepdim=True) >= 0, jaw, -jaw)
        x = torch.nn.functional.normalize(torch.linalg.cross(jaw, down), dim=-1)
        wrist = torch.stack((x, torch.linalg.cross(down, x), down), -1)
        rel = wrist @ rotation.transpose(1, 2)
        skew = .5 * torch.stack((rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]), -1)
        sin = skew.norm(dim=-1, keepdim=True)
        cos = .5 * (rel.diagonal(dim1=1, dim2=2).sum(-1, keepdim=True) - 1)
        pickup = skew * (torch.atan2(sin, cos) / sin.clamp_min(1e-7))
        align = torch.linalg.cross(plug_axis, socket_axis)
        orientation = torch.where(carrying[:, None], align, pickup)
        orientation = torch.where((self.phase == Phase.RELEASE)[:, None], 0., orientation)
        grip = torch.where((self.phase >= Phase.CLOSE_GRIP) & (self.phase <= Phase.HOLD), -1., 1.)[:, None]
        return jac, torch.cat((self.waypoints(sensors) - position, orientation), -1), sensors[:, 7:14], grip

    def physics(self):
        width = self.num_envs * self.m.nu
        for index in range(self.cfg.sim.decimation):
            self.mw.step(self.wm, self.wd)
            self.wp.copy(self.force_samples, self.wd.actuator_force, dest_offset=index * width, count=width)
            self.wp.copy(self.row_samples, self.wd.nefc, dest_offset=index * self.num_envs, count=self.num_envs)
            self.wp.copy(self.contact_samples, self.wd.nacon, dest_offset=index, count=1)
        self.kin()

    def insertion(self):
        delta = self.tip - self.target
        axial = (delta * self.socket_axis).sum(-1)
        radial = (delta - axial[:, None] * self.socket_axis).norm(dim=-1)
        upright = (self.plug_axis * self.socket_axis).sum(-1) >= TILT_COS
        seated = (radial <= .006) & (axial.abs() <= .007) & upright
        angular, linear = self.body_vel[:, self.plug_body].split(3, -1)
        linear = linear + torch.linalg.cross(angular, self.plug_pos - self.subtree_com[:, self.root])
        stable = seated & (linear.norm(dim=-1) < SETTLE_LINEAR_SPEED) & (angular.norm(dim=-1) < SETTLE_ANGULAR_SPEED)
        depth = (1 - axial / BORE_DEPTH).clamp(0., 1.) * (radial <= .008)
        return stable, delta.norm(dim=-1), radial, depth, seated

    def step(self, action):
        invalid_request = ~torch.isfinite(action).all(-1)
        clipped = action.nan_to_num().clamp(-1., 1.)
        previous = self.actions[:, 0].clone()
        filtered = previous + (clipped - previous).clamp(-.4, .4)
        self.actions.copy_(torch.cat((filtered[:, None], self.actions[:, :-1]), 1))
        delivered = self.actions[self.world, self.params["delay"][:, 0]]
        relative = torch.cat((delivered[:, :7], delivered[:, 7:] - 1.), -1)
        delayed = self.realism.delay_action(relative)
        delivered = torch.cat((delayed[:, :7], delayed[:, 7:] + 1.), -1)
        q, qd = self.qpos[:, :7], self.qvel[:, :7]
        self.last_cmd_q.copy_((q + ACTION_SCALE * delivered[:, :7]).clamp(self.lo, self.hi))

        def servo_torque(target):
            tau = self.servo_kp * (target.clamp(self.lo, self.hi) - q) - self.servo_kd * qd
            return tau.clamp(-self.limit[:7], self.limit[:7])

        effective, tau_oppose, _ = self.realism.apply_position_target(self.last_cmd_q, q, qd, servo_torque)
        self.ctrl[:, :7] = effective.clamp(self.lo, self.hi)
        self.ctrl[:, 7] = 127.5 * (delivered[:, 7] + 1.)
        if self.cfg.dr == "none":
            self.push[:, :7].zero_()
        else:
            amplitude = 4. if self.cfg.strong_push else 1.5
            hit = self.uniform((self.num_envs, 1), 0., 1.) < .04
            self.push[:, :7] = self.uniform((self.num_envs, 7), -amplitude, amplitude) * hit
            self.plug_push.zero_()
            for seconds, disturbance in zip((3., 5.5), self.disturbances):
                start = round(seconds / self.ctrl_dt)
                self.plug_push.add_(disturbance * ((self.t >= start) & (self.t < start + 2))[:, None])
        self.push[:, :7].add_(tau_oppose)
        self.t += 1
        current = torch.cuda.current_stream(self.device)
        self.torch_physics_stream.wait_stream(current)
        with self.wp.ScopedStream(self.physics_stream, sync_enter=False):
            if self.graph is None:
                with self.wp.ScopedCapture() as capture:
                    self.physics()
                self.graph = capture.graph
            self.wp.capture_launch(self.graph)
        current.wait_stream(self.torch_physics_stream)

        force = self.sampled_force[..., :7].abs()
        diverged = (invalid_request | ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
                    | ~torch.isfinite(self.sampled_force).all((0, 2)) | (self.qvel.abs() > 1000.).any(-1))
        stable, error, radial, depth, seated = self.insertion()
        self.settle.copy_(torch.where(stable & ~diverged, self.settle + 1, 0))
        success = self.settle >= self.settle_steps
        done = (self.t >= self.max_steps) | diverged
        joint = ((self.qpos[:, :7] < self.lo - 1e-3) | (self.qpos[:, :7] > self.hi + 1e-3)).any(-1)
        rate = (filtered - previous).norm(dim=-1)
        sat = (force >= self.limit[:7] - 1e-3).float().mean((0, 2))

        reach_error = (self.pos - self.plug_pos).norm(dim=-1)
        grip = self.qpos[:, 7:9].sum(-1)
        grasped = (reach_error < .028) & (grip > .015) & (grip < .052)
        lifted = grasped & (self.tip[:, 2] > TABLE_Z + .025)
        entry_error = (self.tip - self.entry).norm(dim=-1)
        aligned = lifted & (entry_error < .022)
        milestones = torch.stack((grasped, lifted, aligned, seated), -1) & ~self.milestones & ~diverged[:, None]
        self.milestones |= milestones
        radial_near = grasped & (self.tip[:, 2] < self.entry[:, 2] + .030)
        settle_frac = self.settle.clamp_max(self.settle_steps) / self.settle_steps
        force_norm = force / self.limit[:7]
        terms = {"reach": .012 * (-18 * reach_error).exp(), "grasp": .012 * grasped,
                 "lift": .016 * (self.tip[:, 2] - TABLE_Z).clamp(0., .06) / .06 * grasped,
                 "align": .025 * (-16 * entry_error).exp() * grasped, "radial_near": .035 * (-45. * radial).exp() * radial_near,
                 "depth": .06 * depth, "seat": .04 * seated, "settle": .05 * settle_frac,
                 "grasp_bonus": .3 * milestones[:, 0], "lift_bonus": .4 * milestones[:, 1],
                 "align_bonus": .6 * milestones[:, 2], "seat_bonus": 1.5 * milestones[:, 3],
                 "success": 10. * (success & done), "action": -.001 * clipped.square().mean(-1),
                 "rate": -.002 * rate.square(), "torque": -.004 * force_norm.square().mean((0, 2)),
                 "jam_force": -.025 * (force_norm - .60).clamp_min(0.).square().mean((0, 2)), "sat_pen": -.05 * sat}
        terms = {name: torch.where(diverged, 0., value) for name, value in terms.items()}
        info = {"terms": terms, ERR_KEY: error, "radial_error": radial, "depth_frac": depth, "seated": seated,
                "success": success, "stable": stable, "joint": joint, "diverged": diverged, "fall": diverged,
                "tau": force.amax((0, 2)), "sat": sat, "rate": rate,
                "stages": {"request": action, "clipped": clipped, "filtered": filtered,
                           "delivered": delivered, "applied": self.force.clone()}}
        reset = done if not self.evaluation else diverged
        if reset.any():
            self.reset_state(reset)
            with self.scope():
                self.kin()
        return self.observe(reset), sum(terms.values()), done, info


def train_cfg():
    return Cfg()


def make_env(cfg, device):
    return PandaCableInsertionV2(cfg, device)


def make_expert(cfg, device):
    return ScriptedExpert(device)


@torch.no_grad()
def preflight(cfg, device):
    model = make_model(cfg)
    if model.nu != 8 or model.nmocap != 1 or model.body_gravcomp[model.body("plug").id] != 0:
        raise RuntimeError("Cable insertion preflight: expected eight Panda actuators, a mocap socket and a passive plug")
    expert = make_expert(cfg, device)
    led = evaluate(lambda od, env: expert.act(env.expert_state(True)), cfg, "train", 8, 617, device, stages=False)
    if (led["divergences"] or led["extra"]["constraint_rows_max"] >= cfg.sim.constraint_rows
            or led["extra"]["contacts_max_total"] >= cfg.sim.contacts_per_world * led["n"]):
        raise RuntimeError("Cable insertion preflight: divergent physics or exceeded contact capacity")
    return led["extra"]


@torch.no_grad()
def evaluate(ctrl, base, cond, n=DEFAULT_EVAL_N, seed=123, device="cuda", stages=True):
    cfg = replace(base, dr=cond, num_envs=n, seed=seed, strong_push=False)
    env = PandaCableInsertionV2(cfg, device, evaluation=True)
    od = env.reset()
    start_pose = env.start_pose.clone()
    start_params = {key: value.clone() for key, value in env.params.items()}
    invalid = torch.zeros_like(env.t, dtype=torch.bool)
    joint = torch.zeros_like(invalid)
    valid_steps = torch.zeros(n, device=device)
    peak, sat, rate = (torch.zeros_like(valid_steps) for _ in range(3))
    peak_rows = torch.zeros((), dtype=torch.int32, device=device)
    peak_contacts = torch.zeros_like(peak_rows)
    term_sum = {}
    stage_log = StageLog()
    first = torch.full_like(env.t, -1)
    for step in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        invalid |= info["diverged"]
        valid = ~invalid
        valid_steps += valid
        joint |= info["joint"] & valid
        peak = torch.maximum(peak, torch.where(valid, info["tau"], 0.))
        sat += torch.where(valid, info["sat"], 0.)
        rate = torch.maximum(rate, torch.where(valid, info["rate"], 0.))
        torch.maximum(peak_rows, env.sampled_rows.max(), out=peak_rows)
        torch.maximum(peak_contacts, env.sampled_contacts.max(), out=peak_contacts)
        first = torch.where((first < 0) & valid & info["success"], step + 1, first)
        for name, value in info["terms"].items():
            term_sum[name] = term_sum.get(name, 0.) + torch.where(valid, value, 0.).sum()
        if stages:
            for name, value in info["stages"].items():
                mask = valid[:, None].expand_as(value)
                stage_log.add(name, torch.where(mask, value, 0.), mask, env.limit - 1e-3 if name == "applied" else .999)
    error = info[ERR_KEY]
    success = info["success"] & ~invalid
    worst = torch.where(invalid, torch.inf, error + (~success).float()).argmax().item()
    params = {key: value[worst].item() for key, value in start_params.items()}
    params["start_pose"] = start_pose[worst].tolist()
    diagnostics = {"radial_err_p95": tail(info["radial_error"], ~invalid)["p95"],
                   "depth_frac_mean": torch.where(invalid, 0., info["depth_frac"]).mean().item(),
                   "seated_rate": (info["seated"] & ~invalid).float().mean().item(),
                   "released_success_count": (success & (env.qpos[:, 7:9].sum(-1) > .067)).sum().item()}
    divergences = invalid.sum().item()
    return {"n": n, "seed": seed, "success": success.float().mean().item(), "success_count": success.sum().item(),
            "violation_rate": (joint | invalid).float().mean().item(), "joint_limit_violation_rate": joint.float().mean().item(),
            "divergences": divergences, "diverged_count": divergences, ERR_KEY: tail(error, ~invalid),
            "peak_tau": tail(peak, ~invalid), "sat_frac": tail(sat / valid_steps.clamp_min(1), ~invalid),
            "act_step_max": tail(rate, ~invalid), "time_to_success": tail(first * env.ctrl_dt, success) if success.any() else None,
            "reward_terms": {key: (value / n).item() for key, value in term_sum.items()}, **diagnostics,
            "extra": {**diagnostics, "divergences": divergences, "constraint_rows_max": peak_rows.item(), "contacts_max_total": peak_contacts.item()},
            "worst_episode": {"index": worst, ERR_KEY: None if invalid[worst] else error[worst].item(),
                              "diverged": bool(invalid[worst]), "params": params},
            **({"stages": stage_log.summary()} if stages else {})}


def eval_suite(ctrl, base, conds=None, n=DEFAULT_EVAL_N, seed=123, device="cuda", stages=True):
    return {name: evaluate(ctrl, base, CONDITIONS[name], n, seed, device, stages) for name in (conds or CONDITIONS)}


@torch.no_grad()
def render_episode(ctrl, cfg, condition, device, title, size, index=0, seed=123):
    import mujoco as mj
    from PIL import Image, ImageDraw

    cfg = replace(cfg, dr=CONDITIONS[condition], num_envs=max(DEFAULT_EVAL_N, index + 1), seed=seed, strong_push=False)
    env = PandaCableInsertionV2(cfg, device, evaluation=True)
    od = env.reset()
    qpos = [env.qpos[index].clone()]
    diverged_at = None
    bias_mm = 1000 * env.params["bias_r"][index].item()
    status = [(env.tip[index].sub(env.target[index]).norm().item(), False, False)]
    for step in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        if info["diverged"][index]:
            diverged_at = (step + 1) * env.ctrl_dt
            break
        qpos.append(env.qpos[index].clone())
        status.append((info[ERR_KEY][index].item(), bool(info["seated"][index]), bool(info["success"][index])))

    model = env.m
    model.geom_size[env.pin, 0] *= env.params["plug_size"][index].item()
    data = mj.MjData(model)
    data.mocap_pos[env.socket_mocap] = env.mocap_pos[index].cpu().numpy()
    data.mocap_quat[env.socket_mocap] = env.mocap_quat[index].cpu().numpy()
    camera = mj.MjvCamera()
    camera.lookat[:] = [.47, -.03, .29]
    camera.azimuth, camera.elevation, camera.distance = 119, -30, 1.25
    frames = []
    with mj.Renderer(model, size[1], size[0]) as renderer:
        for k, q in enumerate(torch.stack(qpos).cpu().numpy()):
            data.qpos[:] = q
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, size[0], 48), fill=(22, 26, 31))
            draw.text((10, 7), title, fill="white")
            error, seated, _ = status[k]
            caption = f"{k * env.ctrl_dt:.2f} s   Tip error {error * 1000:.1f} mm   Bias {bias_mm:.1f} mm   Seated {'yes' if seated else 'no'}"
            if diverged_at is not None and k == len(qpos) - 1:
                draw.text((max(10, size[0] - 190), 7), f"Diverged at {diverged_at:.2f} s", fill="white")
            draw.text((10, 26), caption, fill="white")
            frames.append(np.asarray(frame))
    return frames, {ERR_KEY: status[-1][0] if diverged_at is None else None, "seated": status[-1][1],
                    "success": status[-1][2], "bias_mm": bias_mm,
                    "diverged_at": diverged_at, "steps": len(frames) - 1}


scenario_frames = render_episode
