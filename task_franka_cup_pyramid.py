"""Build a three-cup pyramid with the Franka Panda on MuJoCo Warp."""

import os
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch

from common import StageLog, refresh_subtree_mass, tail

HOME = (0., -.45, 0., -2.15, 0., 1.75, .78, .04, .04)
TABLE_Z = .20
RADIUS = .028
HALF_LENGTH = .042
NOMINAL_MASS = .085
CUP_COLORS = ((.84, .24, .22, 1.), (.20, .52, .84, 1.), (.92, .68, .16, 1.))
SLOTS = ((.52, -.032, TABLE_Z + HALF_LENGTH), (.52, .032, TABLE_Z + HALF_LENGTH), (.52, 0., TABLE_Z + 3 * HALF_LENGTH))
TARGET_XY = (.52, 0.)
FRAME_DIM = 50
ACTION_SCALE = .08
KP = (650, 650, 550, 550, 240, 220, 140)
KD = (32, 32, 27, 27, 11, 10, 7)
TILT_LIMIT = np.deg2rad(12.)
SETTLE_S = .50
SETTLE_LINEAR_SPEED = .035
SETTLE_ANGULAR_SPEED = .40
GRASP_OFFSET = .021
CARRY_Z = .405
DEFAULT_EVAL_N = 240


@dataclass
class Sim:
    dt: float = .0025
    decimation: int = 10
    steps: int = 400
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
    history: int = 2
    strong_push: bool = True
    eval_train_n: int = DEFAULT_EVAL_N
    preflight: bool = False


DR = {
    "mass": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "damping": ((.75, 1.25), ((.50, .72), (1.28, 1.65))),
    "friction": ((.75, 1.25), ((.45, .72), (1.28, 1.75))),
    "gain": ((.8, 1.2), ((.60, .78), (1.22, 1.45))),
    "object_mass": ((.75, 1.30), ((.45, .70), (1.35, 1.90))),
    "object_friction": ((.78, 1.22), ((.45, .72), (1.28, 1.65))),
    "object_size": ((.95, 1.05), ((.90, .94), (1.06, 1.10))),
}
NOISE = {"none": (0., 0.), "train": (.001, .004), "holdout": (.006, .012)}
DELAYS = {"none": (0, 1), "train": (0, 2), "holdout": (1, 2)}
CONDITIONS = {"nominal": "none", "train_dr": "train", "holdout_dr": "holdout"}
ERR_KEY = "pyramid_error"
TRAIN_CONDITION = "train_dr"
TRAIN_EVAL_ONLY = True
PROGRESS_SCENARIO = "nominal"


class Phase(IntEnum):
    APPROACH_ABOVE = 0
    DESCEND_GRASP = 1
    CLOSE = 2
    LIFT = 3
    TRANSIT = 4
    LOWER = 5
    RELEASE = 6
    RETREAT = 7
    DONE = 8


def make_spec(cfg):
    import mujoco as mj

    path = Path(cfg.xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Set FLATRL_PANDA_XML or task.xml_path to Menagerie panda.xml (got {cfg.xml_path!r})")
    spec = mj.MjSpec.from_file(str(path))
    spec.modelname = "franka_cup_pyramid"
    spec.body("hand").add_site(name="tcp", pos=[0, 0, .1034], size=[.012], rgba=[0, .7, 1, .5])
    spec.delete(spec.key("home"))
    for body in spec.bodies[1:]:
        body.gravcomp = 1.
    for index in range(1, 8):
        spec.joint(f"joint{index}").frictionloss = .08
    spec.worldbody.add_geom(name="table", pos=[.50, 0, TABLE_Z - .035], type=mj.mjtGeom.mjGEOM_BOX,
                            size=[.28, .28, .035], friction=[.45, .005, .0001], rgba=[.31, .36, .44, 1])
    for index, color in enumerate(CUP_COLORS):
        name = f"cup{index}"
        cup = spec.worldbody.add_body(name=name, pos=[.40, .135 * (index - 1), TABLE_Z + HALF_LENGTH])
        cup.add_joint(name=f"{name}_joint", type=mj.mjtJoint.mjJNT_FREE)
        cup.add_geom(name=name, type=mj.mjtGeom.mjGEOM_CYLINDER, size=[RADIUS, HALF_LENGTH], mass=NOMINAL_MASS,
                     condim=4, friction=[.90, .012, .0001], rgba=color, conaffinity=3)
        # Layer two non-contact sites to show a pale rim and a dark inside.
        cup.add_site(name=f"{name}_rim", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, HALF_LENGTH + .0005],
                     size=[RADIUS * .99, .0005], rgba=[.95, .94, .88, 1])
        cup.add_site(name=f"{name}_inside", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, HALF_LENGTH + .001],
                     size=[RADIUS * .85, .0005], rgba=[.11, .12, .14, 1])
    spec.worldbody.add_site(name="pyramid_target", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[*TARGET_XY, TABLE_Z + .0003],
                            size=[.076, .0003], rgba=[.70, .83, .83, .32])
    spec.worldbody.add_light(pos=[.1, -.6, 1.8], dir=[0, .4, -1])
    # Catch dropped cups on the floor without introducing arm-floor contacts.
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, .1],
                            rgba=[.23, .27, .31, 1], contype=2, conaffinity=0)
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
    """State-driven pick and place with damped least-squares wrist control."""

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


class PandaCupPyramid:
    action_dim = 8

    def __init__(self, cfg, device, evaluation=False):
        import mujoco_warp as mw
        import warp as wp

        if not str(device).startswith("cuda"):
            raise ValueError("franka_cup_pyramid requires CUDA for MuJoCo Warp")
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
        self.cup_bodies = [self.m.body(f"cup{i}").id for i in range(3)]
        self.cup_geoms = [self.m.geom(f"cup{i}").id for i in range(3)]
        n = cfg.num_envs
        wp.init()
        self.physics_stream = wp.Stream(device=device)
        self.torch_physics_stream = torch.cuda.ExternalStream(self.physics_stream.cuda_stream, device=device)
        varying = ("body_mass", "body_subtreemass", "body_inertia", "dof_damping", "dof_frictionloss",
                   "actuator_gainprm", "actuator_biasprm", "geom_size", "geom_aabb", "geom_rbound",
                   "geom_friction", "body_invweight0", "dof_invweight0")
        with self.scope():
            self.wm = mw.put_model(self.m, {key: n for key in varying})
            self.wd = mw.make_data(self.m, nworld=n, nconmax=cfg.sim.contacts_per_world, njmax=cfg.sim.constraint_rows)
            self.force_samples = wp.zeros((cfg.sim.decimation, n, self.m.nu), dtype=wp.float32, device=device)
            self.row_samples = wp.zeros((cfg.sim.decimation, n), dtype=wp.int32, device=device)
            self.contact_samples = wp.zeros(cfg.sim.decimation, dtype=wp.int32, device=device)
        self.qpos, self.qvel, self.ctrl = (wp.to_torch(getattr(self.wd, key)) for key in ("qpos", "qvel", "ctrl"))
        self.warm, self.force, self.push = (wp.to_torch(getattr(self.wd, key)) for key in ("qacc_warmstart", "actuator_force", "qfrc_applied"))
        self.sim_time = wp.to_torch(self.wd.time)
        self.pos = wp.to_torch(self.wd.site_xpos)[:, self.site]
        self.cup_pose = self.qpos[:, 9:].view(n, 3, 7)
        self.cup_vel = self.qvel[:, 9:].view(n, 3, 6)
        self.cup_push = self.push[:, 9:].view(n, 3, 6)
        self.sampled_force = wp.to_torch(self.force_samples)
        self.sampled_rows = wp.to_torch(self.row_samples)
        self.sampled_contacts = wp.to_torch(self.contact_samples)
        self.home = self.tensor(HOME)
        self.slots = self.tensor(SLOTS)
        self.target = self.tensor(TARGET_XY)
        self.world = torch.arange(n, device=device)
        self.cup_indices = torch.arange(3, device=device)
        # Close the jaws along world X for clearance beside the adjacent base.
        self.wrist_target = self.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        self.encoder_chain = self.tensor(encoder_chain(self.m, self.site))
        self.joint_rotation = torch.eye(4, device=device).repeat(n, 8, 1, 1)
        self.lo, self.hi = self.tensor(self.m.jnt_range[:7]).T
        self.limit = self.tensor(self.m.actuator_forcerange[:, 1])
        self.params = {name: self.scale(name) for name in DR}
        self.params["noise"] = self.uniform((n, 1), *NOISE[cfg.dr])
        self.params["delay"] = torch.randint(*DELAYS[cfg.dr], (n, 1), device=device, generator=self.gen)
        self.object_push = []
        for index in range(2):
            direction = self.uniform((n, 1), -np.pi, np.pi)
            strength = {"none": (0., 0.), "train": (.45, 1.05), "holdout": (.52, 1.08)}[cfg.dr]
            push = self.uniform((n, 1), *strength) * torch.cat((direction.cos(), direction.sin()), -1)
            self.object_push.append(push)
            self.params[f"push{index}_x"], self.params[f"push{index}_y"] = push.split(1, dim=1)
        self.apply_dr()
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.settle = torch.zeros_like(self.t)
        self.active = torch.zeros_like(self.t)
        self.phase = torch.zeros_like(self.t)
        self.phase_ticks = torch.zeros_like(self.t)
        self.start_pose = torch.zeros_like(self.cup_pose)
        self.measured_half_height = torch.zeros_like(self.t, dtype=torch.float32)
        self.milestones = torch.zeros((n, 3), dtype=torch.bool, device=device)
        self.actions = torch.zeros((n, max(DELAYS[cfg.dr]), self.action_dim), device=device)
        self.history = torch.zeros((n, cfg.history, FRAME_DIM), device=device)
        self.camera_frame = torch.zeros((n, 18), device=device)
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
            count = self.cup_bodies[0] if name.startswith("body") else (9 if name == "dof_invweight0" else 7)
            scale = self.params[param]
            if "invweight" in name:
                scale = scale.reciprocal()
            array[:, :count] *= scale.reshape(self.num_envs, *([1] * (array.ndim - 1)))
        size, mass, friction = (self.params[f"object_{key}"] for key in ("size", "mass", "friction"))
        inertia = mass * size.square()
        inverse_scale = torch.cat((mass.reciprocal(), inertia.reciprocal()), -1)
        self.wp.to_torch(model.body_mass)[:, self.cup_bodies] *= mass
        self.wp.to_torch(model.body_inertia)[:, self.cup_bodies] *= inertia[:, :, None]
        self.wp.to_torch(model.body_invweight0)[:, self.cup_bodies] *= inverse_scale[:, None]
        self.wp.to_torch(model.dof_invweight0)[:, 9:] *= inverse_scale.repeat_interleave(3, dim=-1).repeat(1, 3)
        self.wp.to_torch(model.geom_size)[:, self.cup_geoms] *= size[:, :, None]
        self.wp.to_torch(model.geom_rbound)[:, self.cup_geoms] *= size
        self.wp.to_torch(model.geom_aabb)[:, self.cup_geoms, 1] *= size[:, :, None]
        self.wp.to_torch(model.geom_friction)[:, self.cup_geoms, 0] *= friction
        refresh_subtree_mass(self.wp.to_torch(model.body_mass), self.wp.to_torch(model.body_subtreemass), self.m.body_parentid)

    def sample_xy(self):
        # Draw from the reachable table with room for the fingers and an empty target.
        # Retry entire triples in parallel, retaining the first valid triple per world.
        chosen = torch.zeros(self.num_envs, 3, 2, device=self.device)
        pending = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        while pending.any():
            xy = self.uniform((self.num_envs, 64, 3, 2), 0., 1.) * self.tensor([.20, .40]) + self.tensor([.37, -.20])
            pair_dist = (xy[:, :, [0, 0, 1]] - xy[:, :, [1, 2, 2]]).norm(dim=-1)
            slot_dist = (xy[..., None, :] - self.slots[:2, :2]).norm(dim=-1)
            valid = (pair_dist >= .105).all(-1) & (slot_dist >= .085).all((-1, -2))
            selected = xy[self.world, valid.long().argmax(dim=-1)]
            chosen.copy_(torch.where((pending & valid.any(-1))[:, None, None], selected, chosen))
            pending &= ~valid.any(-1)
        return chosen

    def reset_state(self, mask):
        reset = mask[:, None]
        q = self.home.expand(self.num_envs, -1).clone()
        q[:, :7] += self.uniform((self.num_envs, 7), -.035, .035)
        pose = torch.zeros_like(self.cup_pose)
        pose[..., :2] = self.sample_xy()
        pose[..., 2] = TABLE_Z + HALF_LENGTH * self.params["object_size"]
        half_yaw = self.uniform((self.num_envs, 3), -np.pi / 2, np.pi / 2)
        pose[..., 3], pose[..., 6] = half_yaw.cos(), half_yaw.sin()
        self.start_pose.copy_(torch.where(reset[..., None], pose, self.start_pose))
        self.qpos.copy_(torch.where(reset, torch.cat((q, pose.flatten(1)), -1), self.qpos))
        self.qvel.masked_fill_(reset, 0.)
        self.warm.masked_fill_(reset, 0.)
        self.push.masked_fill_(reset, 0.)
        self.sim_time.masked_fill_(mask, 0.)
        for value in (self.t, self.settle, self.active, self.phase, self.phase_ticks):
            value.masked_fill_(mask, 0)
        self.milestones.masked_fill_(reset, False)
        self.actions.masked_fill_(reset[..., None], 0.)
        self.actions[..., 7].masked_fill_(reset, 1.)
        self.ctrl[:, :7].copy_(torch.where(reset, q[:, :7], self.ctrl[:, :7]))
        self.ctrl[:, 7].masked_fill_(mask, 255.)

    def kin(self):
        with self.scope():
            self.mw.kinematics(self.wm, self.wd)

    def reset(self):
        mask = torch.ones_like(self.t, dtype=torch.bool)
        self.reset_state(mask)
        self.kin()
        return self.observe(mask)

    def sensors(self):
        w, x, y, z = self.cup_pose[..., 3:].unbind(-1)
        up = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x.square() + y.square())), -1)
        grip = self.qpos[:, 7:9].sum(-1, keepdim=True)
        return torch.cat((self.qpos[:, :7], self.qvel[:, :7], grip, self.pos,
                          self.cup_pose[..., :3].flatten(1), up.flatten(1)), -1)

    def waypoints(self, sensors):
        tcp, cups = sensors[:, 15:18], sensors[:, 18:27].unflatten(-1, (3, 3))
        active = self.active.clamp_max(2)
        cup = cups[self.world, active]
        slot = self.slots[active]
        grasp = cup.clone()
        grasp[:, 2] += GRASP_OFFSET
        approach = grasp.clone()
        approach[:, 2].clamp_min_(CARRY_Z)
        approach[:, :2] = torch.where(cup[:, 2:] > TABLE_Z, approach[:, :2], self.target)
        lift = tcp.clone()
        lift[:, 2] = CARRY_Z
        transit = slot.clone()
        transit[:, 2] = CARRY_Z
        # Use the observed cup-to-jaw offset while carrying. Infer cup height
        # from the reset views of the cups resting on the table.
        half_height = self.measured_half_height
        support = torch.where(active == 2, cups[:, :2, 2].mean(-1) + half_height, TABLE_Z)
        lower = slot.clone()
        lower[:, :2] = torch.where((active == 2)[:, None], cups[:, :2, :2].mean(1), lower[:, :2])
        lower[:, 2] = support + half_height
        release = lower.clone()
        release[:, 2] += GRASP_OFFSET
        lower += (tcp - cup).clamp(-.04, .04)
        retreat = transit
        goals = torch.stack((approach, grasp, grasp, lift, transit, lower, release, retreat, transit), 1)
        return goals[self.world, self.phase]

    def advance_expert(self, sensors, reset):
        grip, tcp = sensors[:, 14], sensors[:, 15:18]
        cups = sensors[:, 18:27].unflatten(-1, (3, 3))
        upright = sensors[:, 27:36].unflatten(-1, (3, 3))[..., 2] >= np.cos(TILT_LIMIT)
        cup = cups[self.world, self.active.clamp_max(2)]
        goal = self.waypoints(sensors)
        err = (goal - tcp).norm(dim=-1)
        phase = self.phase
        elapsed = self.phase_ticks * self.ctrl_dt
        near_jaws = ((cup[:, :2] - tcp[:, :2]).norm(dim=-1) < .032) & ((cup[:, 2] - tcp[:, 2]).abs() < .059)
        grasped = near_jaws & (grip > .033) & (grip < .069)
        carrying = (phase >= Phase.LIFT) & (phase <= Phase.LOWER)
        slipped = carrying & ~grasped & (elapsed >= .075)
        lowering_complete = (phase == Phase.LOWER) & (err < .009) & (elapsed >= .14) & ~slipped
        tracking = (
            ((phase == Phase.APPROACH_ABOVE) & (err < .027) & (cup[:, 2] > TABLE_Z))
            | ((phase == Phase.DESCEND_GRASP) & (err < .012))
            | ((phase == Phase.CLOSE) & (elapsed >= .20) & grasped)
            | ((phase == Phase.LIFT) & (tcp[:, 2] >= CARRY_Z - .019))
            | ((phase == Phase.TRANSIT) & (err < .015))
            | lowering_complete
            | ((phase == Phase.RELEASE) & (grip > .071) & (elapsed >= .175))
        )
        retreat = (phase == Phase.RETREAT) & (err < .033)
        retry = slipped | ((phase == Phase.CLOSE) & (elapsed >= .46) & ~grasped)
        # Re-select in order after each release and during the terminal hover,
        # so a disturbed placement can be picked up again.
        xy_err = (cups[..., :2] - self.slots[:, :2]).norm(dim=-1)
        z_err = (cups[..., 2] - self.slots[:, 2]).abs()
        placed = upright & (xy_err < .018) & (z_err < .015)
        all_placed = placed.all(-1)
        next_cup = torch.where(all_placed, 3, (~placed).long().argmax(-1))
        select = retreat | (phase == Phase.DONE)
        self.active.copy_(torch.where(select, next_cup, self.active))
        next_phase = phase + tracking.long()
        next_phase = torch.where(retry | select, Phase.APPROACH_ABOVE, next_phase)
        next_phase = torch.where(select & all_placed, Phase.DONE, next_phase)
        self.phase_ticks.copy_(torch.where(reset | (next_phase != phase), 0, self.phase_ticks + 1))
        self.phase.copy_(torch.where(reset, Phase.APPROACH_ABOVE, next_phase))

    def observe(self, reset):
        exact = self.sensors()
        noise = self.uniform(exact.shape, -1., 1.) * self.params["noise"]
        # Camera position noise is smaller in metres than encoder noise in radians.
        noise[:, 14:27] *= .25
        measured = exact + noise
        camera = measured[:, 18:]
        # In worlds with command latency, the camera also arrives one tick
        # behind the encoders. Prime the frame independently on each reset.
        delayed = (self.params["delay"] > 0) & ~reset[:, None]
        self.measured = torch.cat((measured[:, :18], torch.where(delayed, self.camera_frame, camera)), -1)
        self.camera_frame.copy_(camera)
        half_height = (self.measured[:, [20, 23, 26]] - TABLE_Z).mean(-1)
        self.measured_half_height.copy_(torch.where(reset, half_height, self.measured_half_height))
        self.advance_expert(self.measured, reset)
        cups = self.measured[:, 18:27].unflatten(-1, (3, 3))
        relative = torch.cat((cups - self.measured[:, None, 15:18], cups - self.slots,
                              self.measured[:, 27:36].unflatten(-1, (3, 3))), -1)
        active = self.active[:, None] == self.cup_indices
        frame = torch.cat((self.measured[:, :18], relative.flatten(1), active,
                           (self.phase / Phase.DONE)[:, None], (self.t / self.max_steps)[:, None]), -1)
        shifted = torch.cat((frame[:, None], self.history[:, :-1]), 1)
        self.history.copy_(torch.where(reset[:, None, None], frame[:, None], shifted))
        self.exact = exact
        return {"obs": self.history.flatten(1).clone(),
                "priv": torch.cat((exact[:, :18], self.cup_pose.flatten(1), self.cup_vel.flatten(1),
                                   frame[:, -5:], *self.params.values()), -1)}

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
        rel = self.wrist_target @ rotation.transpose(1, 2)
        axis = .5 * torch.stack((rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]), -1)
        sin = axis.norm(dim=-1, keepdim=True)
        cos = .5 * (rel.diagonal(dim1=1, dim2=2).sum(-1, keepdim=True) - 1)
        orientation = axis * (torch.atan2(sin, cos) / sin.clamp_min(1e-7))
        grip = torch.where((self.phase >= Phase.CLOSE) & (self.phase <= Phase.LOWER), -1., 1.)[:, None]
        return jac, torch.cat((self.waypoints(sensors) - position, orientation), -1), sensors[:, 7:14], grip

    def physics(self):
        width = self.num_envs * self.m.nu
        for index in range(self.cfg.sim.decimation):
            self.mw.step(self.wm, self.wd)
            self.wp.copy(self.force_samples, self.wd.actuator_force, dest_offset=index * width, count=width)
            self.wp.copy(self.row_samples, self.wd.nefc, dest_offset=index * self.num_envs, count=self.num_envs)
            self.wp.copy(self.contact_samples, self.wd.nacon, dest_offset=index, count=1)
        self.mw.kinematics(self.wm, self.wd)

    def pyramid(self):
        pos = self.cup_pose[..., :3]
        q = self.cup_pose[..., 3:]
        upright = 1 - 2 * q[..., 1:3].square().sum(-1) >= np.cos(TILT_LIMIT)
        slow = (self.cup_vel[..., :3].norm(dim=-1) < SETTLE_LINEAR_SPEED) & (self.cup_vel[..., 3:].norm(dim=-1) < SETTLE_ANGULAR_SPEED)
        on_table = ((pos[..., 2] - SLOTS[0][2]).abs() < .015) & ((pos[..., :2] - self.target).norm(dim=-1) < .12)
        # For each choice of top index, the remaining indices are its base pair.
        left, right = pos[:, [1, 2, 0]], pos[:, [2, 0, 1]]
        midpoint = (left[..., :2] + right[..., :2]) * .5
        separation = (left[..., :2] - right[..., :2]).norm(dim=-1)
        base = on_table[:, [1, 2, 0]] & on_table[:, [2, 0, 1]] & (separation >= .048) & (separation <= .085)
        top = (pos[..., 2] >= TABLE_Z + 2.5 * HALF_LENGTH) & ((pos[..., :2] - midpoint).norm(dim=-1) <= .025)
        retreated = ((pos - self.pos[:, None]).norm(dim=-1) >= .08) | (self.pos[:, 2:] >= TABLE_Z + 4.4 * HALF_LENGTH)
        open_grip = self.qpos[:, 7:9].sum(-1) > .072
        stable = (base & top & retreated).any(-1) & (upright & slow).all(-1) & open_grip
        distance = (pos[:, :, None] - self.slots).norm(dim=-1)
        left_error, right_error = distance[:, [1, 2, 0]], distance[:, [2, 0, 1]]
        base_error = torch.minimum(left_error[..., 0] + right_error[..., 1], left_error[..., 1] + right_error[..., 0])
        error = ((base_error + distance[..., 2]) / 3).amin(-1)
        near_slot = (distance < .020) & (upright & slow)[..., None]
        assigned = near_slot.diagonal(dim1=1, dim2=2)
        occupied = torch.where(stable, 3, near_slot.any(1).sum(-1))
        return stable, error, assigned, occupied, base.any(-1), (base & top).any(-1)

    def step(self, action):
        invalid_request = ~torch.isfinite(action).all(-1)
        clipped = action.nan_to_num().clamp(-1., 1.)
        previous = self.actions[:, 0].clone()
        filtered = previous + (clipped - previous).clamp(-.4, .4)
        self.actions.copy_(torch.cat((filtered[:, None], self.actions[:, :-1]), 1))
        delivered = self.actions[self.world, self.params["delay"][:, 0]]
        self.ctrl[:, :7] = (self.qpos[:, :7] + ACTION_SCALE * delivered[:, :7]).clamp(self.lo, self.hi)
        self.ctrl[:, 7] = 127.5 * (delivered[:, 7] + 1.)
        if self.cfg.dr != "none":
            amplitude = 4. if self.cfg.strong_push else 1.5
            hit = self.uniform((self.num_envs, 1), 0., 1.) < .04
            self.push[:, :7] = self.uniform((self.num_envs, 7), -amplitude, amplitude) * hit
            for index, seconds in enumerate((3.2, 6.2)):
                start = round(seconds / self.ctrl_dt)
                self.cup_push[:, index, :2] = self.object_push[index] * ((self.t >= start) & (self.t < start + 2))[:, None]
        self.t += 1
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

        force = self.sampled_force[..., :7].abs()
        diverged = (invalid_request | ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
                    | ~torch.isfinite(self.sampled_force).all((0, 2)) | (self.qvel.abs() > 1000.).any(-1))
        stable, error, placed, occupied, base_ok, top_stacked = self.pyramid()
        self.settle.copy_(torch.where(stable & ~diverged, self.settle + 1, 0))
        success = self.settle >= self.settle_steps
        done = (self.t >= self.max_steps) | diverged
        joint = ((self.qpos[:, :7] < self.lo - 1e-3) | (self.qpos[:, :7] > self.hi + 1e-3)).any(-1)
        rate = (filtered - previous).norm(dim=-1)
        sat = (force >= self.limit[:7] - 1e-3).float().mean((0, 2))
        milestones = placed.clone()
        milestones[:, 2] &= top_stacked
        milestones &= ~self.milestones & ~diverged[:, None]
        self.milestones |= milestones
        active = self.active.clamp_max(2)
        reach_error = (self.pos - self.cup_pose[self.world, active, :3]).norm(dim=-1)
        terms = {"placement": .035 * (-8 * error).exp(),
                 "reach": .012 * (-10 * reach_error).exp() * (self.phase < Phase.LIFT),
                 "cup0_placed": .75 * milestones[:, 0], "cup1_placed": .75 * milestones[:, 1],
                 "cup2_stacked": 1.5 * milestones[:, 2],
                 "settle_progress": .04 * self.settle.clamp_max(self.settle_steps) / self.settle_steps,
                 "success": 8. * (success & done), "action": -.001 * clipped.square().mean(-1),
                 "rate": -.002 * rate.square(), "torque": -.002 * (force / self.limit[:7]).square().mean((0, 2))}
        terms = {name: torch.where(diverged, 0., value) for name, value in terms.items()}
        info = {"terms": terms, ERR_KEY: error, "success": success, "stable": stable, "cups_placed": occupied,
                "base_ok": base_ok, "top_stacked": top_stacked, "joint": joint, "diverged": diverged, "fall": diverged,
                "tau": force.amax((0, 2)), "sat": sat, "rate": rate,
                "stages": {"request": action, "clipped": clipped, "filtered": filtered, "delivered": delivered, "applied": self.force.clone()}}
        reset = done if not self.evaluation else diverged
        if reset.any():
            self.reset_state(reset)
            self.kin()
        return self.observe(reset), sum(terms.values()), done, info


def train_cfg():
    return Cfg()


def make_env(cfg, device):
    return PandaCupPyramid(cfg, device)


def make_expert(cfg, device):
    return ScriptedExpert(device)


@torch.no_grad()
def preflight(cfg, device):
    model = make_model(cfg)
    if model.nu != 8 or not (model.body_gravcomp[1:-3] == 1).all() or model.body_gravcomp[-3:].any():
        raise RuntimeError("Cup pyramid preflight: expected eight Panda actuators and uncompensated cups")
    expert = make_expert(cfg, device)
    led = evaluate(lambda od, env: expert.act(env.expert_state(True)), cfg, "train", 8, 617, device, stages=False)
    if (led["divergences"] or led["extra"]["constraint_rows_max"] >= cfg.sim.constraint_rows
            or led["extra"]["contacts_max_total"] >= cfg.sim.contacts_per_world * led["n"]):
        raise RuntimeError("Cup pyramid preflight: divergent physics or exceeded contact capacity")
    return led["extra"]


@torch.no_grad()
def evaluate(ctrl, base, cond, n=DEFAULT_EVAL_N, seed=123, device="cuda", stages=True):
    cfg = replace(base, dr=cond, num_envs=n, seed=seed, strong_push=False)
    env = PandaCupPyramid(cfg, device, evaluation=True)
    od = env.reset()
    start_pose = env.start_pose.clone()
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
    params = {key: value[worst].item() for key, value in env.params.items()}
    params["start_pose"] = start_pose[worst].tolist()
    diagnostics = {"cups_placed_mean": torch.where(invalid, 0, info["cups_placed"]).float().mean().item(),
                   "base_ok_rate": (info["base_ok"] & ~invalid).float().mean().item(),
                   "top_stacked_rate": (info["top_stacked"] & ~invalid).float().mean().item()}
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
def scenario_frames(ctrl, cfg, condition, device, title, size, index=0, seed=123):
    import mujoco as mj
    from PIL import Image, ImageDraw

    cfg = replace(cfg, dr=CONDITIONS[condition], num_envs=max(DEFAULT_EVAL_N, index + 1), seed=seed, strong_push=False)
    env = PandaCupPyramid(cfg, device, evaluation=True)
    od = env.reset()
    qpos = [env.qpos[index].clone()]
    status = [(0, False)]
    diverged_at = None
    for step in range(env.max_steps):
        od, _, _, info = env.step(ctrl(od, env))
        if info["diverged"][index]:
            diverged_at = (step + 1) * env.ctrl_dt
            break
        qpos.append(env.qpos[index].clone())
        status.append((info["cups_placed"][index].item(), bool(info["success"][index])))
    model = env.m
    scale = env.params["object_size"][index].item()
    model.geom_size[env.cup_geoms] *= scale
    for cup in range(3):
        for accent in ("rim", "inside"):
            site = model.site(f"cup{cup}_{accent}").id
            model.site_pos[site, 2] *= scale
            model.site_size[site, 0] *= scale
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.lookat[:] = [.44, 0., .32]
    camera.azimuth, camera.elevation, camera.distance = 128, -25, 1.38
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
            cups, success = status[k]
            caption = f"{k * env.ctrl_dt:.2f} s    Cups placed {cups}/3    {'Stable pyramid' if success else ''}"
            if diverged_at is not None and k == len(qpos) - 1:
                caption = f"Simulation diverged at {diverged_at:.2f} s"
            draw.text((10, 26), caption, fill="white")
            frames.append(np.asarray(frame))
    return frames, {ERR_KEY: info[ERR_KEY][index].item() if diverged_at is None else None,
                    "cups_placed": status[-1][0], "success": status[-1][1], "diverged_at": diverged_at, "steps": len(frames) - 1}
