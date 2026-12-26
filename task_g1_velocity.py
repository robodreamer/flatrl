"""Unitree G1 velocity-tracking task math, based on Holosoma 79ba714 / XSoma f05c912.

The task math is implemented independently of the reference for comparison.

Terrain and scene construction are adapted from XSoMa, MIT licensed:
Copyright (c) 2026 Nico Bohlinger
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import dataclasses
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch

from common import refresh_subtree_mass


@dataclass
class Rew:
    tracking_lin_vel: float = 2.0
    tracking_ang_vel: float = 1.5
    ang_vel_xy: float = -1.0
    orientation: float = -10.0
    action_rate: float = -2.0
    feet_phase: float = 5.0
    pose: float = -0.5
    close_feet_xy: float = -10.0
    feet_ori: float = -5.0
    alive: float = 10.0


@dataclass
class DR:
    mass_scale: tuple = (0.9, 1.2)
    torso_added_mass: tuple = (-1.0, 3.0)
    torso_com: tuple = (-0.05, 0.05)
    friction: tuple = (0.5, 1.25)
    gain_scale: tuple = (0.9, 1.1)
    delay: tuple = (0, 1)


@dataclass
class Cfg:
    num_envs: int = 512
    seed: int = 0
    terrain_scale: float = 0.5
    terrain: str = 'mix'
    xml_path: str = dataclasses.field(default_factory=lambda: os.environ.get('FLATRL_G1_XML', ''))   # G1 MJCF (e.g. from the XSoMa / Menagerie assets)
    dr: str = 'train'
    fixed_delay: int = -1
    push: bool = True
    push_interval_lo: float = 5.0
    push_interval_hi: float = 10.0
    penalty_scale: float = -1.0
    observation_noise: bool = True
    eval_train_n: int = 8
    preset: str = 'fast_sac'
    rew: Rew = None

    def __post_init__(self):
        if self.rew is None:
            self.rew = Rew(alive=1.0 if self.preset == 'ppo' else 10.0)


TRAIN_DR = DR()
HOLDOUT_DR = {'mass_scale': ((0.8, 0.9), (1.2, 1.3)), 'torso_added_mass': (3., 5.),
              'torso_com': (-0.05, 0.05), 'friction': ((0.3, 0.5), (1.25, 1.5)),
              'gain_scale': ((0.8, 0.9), (1.1, 1.2)), 'delay': (0, 1)}
DT = 0.02
Q0 = [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0]
KP = [40.179238471, 99.098427777, 40.179238471, 99.098427777, 28.501246196, 28.501246196] * 2 + [40.179238471, 28.501246196, 28.501246196] + [14.250623098] * 5 + [16.778327481] * 2 + [14.250623098] * 5 + [16.778327481] * 2
KD = [2.557889765, 6.308801854, 2.557889765, 6.308801854, 1.814445687, 1.814445687] * 2 + [2.557889765, 1.814445687, 1.814445687] + [0.907222843] * 5 + [1.068141502] * 2 + [0.907222843] * 5 + [1.068141502] * 2
EFFORT = [88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25] * 5 + [5] * 2 + [25] * 5 + [5] * 2
POSE_W = [0.01, 1, 5, 0.01, 5, 5] * 2 + [50] * 17
PENALTIES = ('ang_vel_xy', 'orientation', 'action_rate', 'pose', 'close_feet_xy', 'feet_ori')


class Robot(NamedTuple):
    p: torch.Tensor
    R: torch.Tensor
    v: torch.Tensor
    w: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor
    foot_p: torch.Tensor
    feet_p: torch.Tensor
    feet_R: torch.Tensor


def const(x, ref):
    return torch.as_tensor(x, dtype=ref.dtype, device=ref.device)


def torques(q, qd, action, kp_scale, kd_scale):
    tau = kp_scale * const(KP, q) * (const(Q0, q) + 0.25 * action - q) - kd_scale * const(KD, q) * qd
    return torch.maximum(torch.minimum(tau, const(EFFORT, q)), -const(EFFORT, q))


def gait_phase(t, freq, offsets, cmd):
    phase = torch.fmod(t[:, None] * (2 * math.pi * DT) * freq[:, None] + offsets + math.pi, 2 * math.pi) - math.pi
    stand = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) < .01) & (cmd[:, 2].abs() < .01)
    return torch.where(stand[:, None], math.pi, phase)


def observations(robot, action, cmd, phase, pos_noise=None, vel_noise=None):
    dq = robot.q - const(Q0, robot.q)
    dn = dq if pos_noise is None else dq + pos_noise
    vn = robot.qd if vel_noise is None else robot.qd + vel_noise
    g = -robot.R[:, 2, :]
    vb = torch.einsum('nji,nj->ni', robot.R, robot.v)
    head = [action, 0.25 * robot.w]
    cmds = [cmd[:, 2:3], cmd[:, :2]]
    def rest(d, v): return [phase.cos(), d, 0.05 * v, g, phase.sin()]
    actor = torch.cat(head + cmds + rest(dn, vn), -1).clamp(-100, 100)
    critic = torch.cat(head + [2 * vb] + cmds + rest(dq, robot.qd), -1).clamp(-100, 100)
    return actor, critic


def reward_terms(robot, foot_heights, action, previous, cmd, phase):
    vb = torch.einsum('nji,nj->ni', robot.R, robot.v)
    g = -robot.R[:, 2, :]
    yaw = torch.atan2(robot.R[:, 1, 0], robot.R[:, 0, 0])
    dx = robot.feet_p[:, 0, 0] - robot.feet_p[:, 1, 0]
    dy = robot.feet_p[:, 0, 1] - robot.feet_p[:, 1, 1]
    lateral = (yaw.cos() * dy - yaw.sin() * dx).abs()
    gf = -robot.feet_R[:, :, 2, :]
    x = (phase + math.pi) / (2 * math.pi)
    bez = lambda t: t ** 3 + 3 * t ** 2 * (1 - t)
    target = torch.where(x <= .5, .09 * bez(2 * x), .09 - .09 * bez(2 * x - 1))
    return {
        'tracking_lin_vel': torch.exp(-((cmd[:, :2] - vb[:, :2]) ** 2).sum(-1) / .25),
        'tracking_ang_vel': torch.exp(-(cmd[:, 2] - robot.w[:, 2]) ** 2 / .25),
        'ang_vel_xy': (robot.w[:, :2] ** 2).sum(-1),
        'orientation': (g[:, :2] ** 2).sum(-1),
        'action_rate': ((previous - action) ** 2).sum(-1),
        'feet_phase': torch.exp(-((foot_heights - target) ** 2).sum(-1) / .008),
        'pose': (const(POSE_W, robot.q) * (robot.q - const(Q0, robot.q)) ** 2).sum(-1),
        'close_feet_xy': (lateral < .15).to(robot.q.dtype),
        'feet_ori': torch.linalg.vector_norm(gf[:, :, :2], dim=-1).sum(-1),
        'alive': torch.ones(robot.q.shape[0], dtype=robot.q.dtype, device=robot.q.device),
    }


def weighted(terms, cfg, penalty_scale):
    return {k: DT * getattr(cfg, k) * (penalty_scale if k in PENALTIES else 1.0) * v for k, v in terms.items()}


def make_terrain(scale, seed=42):
    """Generate the reference locomotion mix and tile origins in metres."""
    import numpy as np
    nr, nc = max(1, int(10 * scale)), max(1, int(20 * scale))
    tile, border = max(1, int(8 * scale)), 40 * scale
    hs, vs = .1, .005 * scale
    tp, b = int(tile / hs), max(1, int(border / hs))
    heights = np.zeros((nr * tp + 2 * b, nc * tp + 2 * b), np.int16)
    origins = np.zeros((nr, nc, 3), np.float32)
    rng = np.random.RandomState(seed)
    for i in range(nr):
        for j in range(nc):
            kind = rng.choice(['flat', 'rough', 'low_obstacles'], p=[.2, .6, .2])
            d = rng.choice([.5, .75, .9])
            z = np.zeros((tp, tp), np.int16)
            if kind == 'rough':
                z = rng.uniform(-.025 * d / .9 * 2 - .025, -.025, (tp, tp)) / vs
            elif kind == 'low_obstacles':
                sz = tp // 10
                xs, ys = rng.randint(0, tp - sz, 30), rng.randint(0, tp - sz, 30)
                for x, y in zip(xs, ys): z[x:x + sz, y:y + sz] = -.03 * d / .9 / vs
            heights[b + i * tp:b + (i + 1) * tp, b + j * tp:b + (j + 1) * tp] = np.asarray(z).astype(np.int16)
            lo, hi = int((tile / 2 - .5) / hs), int((tile / 2 + .5) / hs)
            origins[i, j] = [(i + .5) * tile, (j + .5) * tile, np.max(z[lo:hi, lo:hi]) * vs]
    return heights.astype(np.float32) * vs, origins, (-border, hs, tp, b)


def make_model(xml_path, scale=.5, terrain='mix'):
    """Build the collision-only G1 and terrain, following XSoMa's scene geometry."""
    if not xml_path or not Path(xml_path).is_file():
        raise FileNotFoundError(f'Set FLATRL_G1_XML or task.xml_path to the G1 MJCF file (got {xml_path!r})')
    import mujoco as mj
    s = mj.MjSpec(); s.copy_during_attach = True; s.option.timestep = .005
    height, origins, geom = make_terrain(scale) if terrain == 'mix' else (None, None, None)
    floors = []
    if height is None:
        floors.append(s.worldbody.add_geom(name='floor', type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05]))
    else:
        x0, hs, tp, b = geom
        nr, nc = origins.shape[:2]
        for i in range(nr):
            for j in range(nc):
                xa, ya = b + i * tp - (i == 0), b + j * tp - (j == 0)
                h = height[xa:b + (i + 1) * tp + 1, ya:b + (j + 1) * tp + 1]
                low, span = float(h.min()), max(float(h.max() - h.min()), 1e-6)
                rx, ry = (h.shape[0] - 1) * hs / 2, (h.shape[1] - 1) * hs / 2
                name = f'floor_{i}_{j}'
                s.add_hfield(name=name, nrow=h.shape[1], ncol=h.shape[0], size=[rx, ry, span, .1], userdata=((h - low) / span).T.ravel().tolist())
                floors.append(s.worldbody.add_geom(name=name, type=mj.mjtGeom.mjGEOM_HFIELD, hfieldname=name, pos=[x0 + xa * hs + rx, x0 + ya * hs + ry, low]))
        lo_x, hi_x, lo_y, hi_y = x0 + (b - 1) * hs, x0 + (b + nr * tp) * hs, x0 + (b - 1) * hs, x0 + (b + nc * tp) * hs
        end_x, end_y = x0 + (height.shape[0] - 1) * hs, x0 + (height.shape[1] - 1) * hs
        for name, (xa, xb, ya, yb) in {'left': (x0, lo_x, x0, end_y), 'right': (hi_x, end_x, x0, end_y), 'front': (lo_x, hi_x, x0, lo_y), 'back': (lo_x, hi_x, hi_y, end_y)}.items():
            floors.append(s.worldbody.add_geom(name='floor_border_' + name, type=mj.mjtGeom.mjGEOM_BOX, size=[(xb-xa)/2, (yb-ya)/2, .1], pos=[(xa+xb)/2, (ya+yb)/2, -.1]))
    for f in floors:
        f.friction, f.solimp, f.solref = [.7, .005, .001], [.99, .99, .01, .5, 2], [.001, 1]
        f.contype, f.conaffinity = 2, 1
    robot = mj.MjSpec.from_file(str(xml_path))
    for g in [g for g in robot.geoms if g.contype == 0 and g.conaffinity == 0]: robot.delete(g)
    for m in list(robot.meshes): robot.delete(m)
    for sensor in list(robot.sensors): robot.delete(sensor)
    soles = {p.geomname1 for p in robot.pairs}
    for p in list(robot.pairs): robot.delete(p)
    for g in robot.geoms:
        if g.name in soles:
            g.priority, g.condim = 1, 3
            g.friction, g.solref, g.solimp = [.8, .005, .0001], [.01, 1], [.9, .95, .001, .5, 2]
        if g.contype == 1 and g.conaffinity == 1: g.conaffinity = 2
    s.attach(robot, frame=s.worldbody.add_frame(), prefix='robot_')
    return s.compile(), height, origins, geom


class G1Velocity:
    """Batched MuJoCo Warp G1 environment."""
    action_dim = 29
    obs_dim = action_dim + 3 + 1 + 2 + 2 + action_dim + action_dim + 3 + 2
    priv_dim = obs_dim + 3

    def __init__(self, cfg, device):
        import os

        import mujoco_warp as mw
        import numpy as np
        import warp as wp
        if not str(device).startswith('cuda'):
            raise ValueError('g1_velocity requires a CUDA device for MuJoCo Warp')
        os.environ.setdefault('WARP_CACHE_PATH', os.path.expanduser(os.environ.get('FLATRL_WARP_CACHE', '~/.cache/flatrl/warp')))
        self.cfg, self.device, self.num_envs = cfg, device, cfg.num_envs
        if cfg.dr not in ('train', 'holdout', 'none'): raise ValueError(f'unknown dr set: {cfg.dr}')
        if cfg.preset not in ('ppo', 'fast_sac'): raise ValueError(f'unknown preset: {cfg.preset}')
        self.scale = (0.1 if cfg.preset == 'ppo' else 0.5) if cfg.penalty_scale < 0 else cfg.penalty_scale
        self.avg_len = 0.0
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        self.m, heights, origins, self.terrain_geom = make_model(cfg.xml_path, cfg.terrain_scale, cfg.terrain)
        self.heights = None if heights is None else torch.as_tensor(heights, device=device)
        if origins is None:
            self.origin = torch.zeros((cfg.num_envs, 3), device=device)
        else:
            rng = np.random.RandomState(42)
            rows = rng.randint(0, origins.shape[0], cfg.num_envs)
            cols = np.floor_divide(np.arange(cfg.num_envs), cfg.num_envs / origins.shape[1]).astype(int)
            self.origin = torch.as_tensor(origins[rows, cols], device=device)
        self.wp, self.mw = wp, mw
        wp.init()
        with wp.ScopedDevice(device):
            self.wm = mw.put_model(self.m)
            self.wd = mw.make_data(self.m, nworld=cfg.num_envs, nconmax=96, njmax=576)
            self.model_tensors = {}
            for field in ('body_mass', 'body_subtreemass', 'body_inertia', 'body_ipos', 'geom_friction'):
                a = getattr(self.wm, field)
                tensor = wp.to_torch(a).repeat((cfg.num_envs,) + (1,) * (wp.to_torch(a).ndim - 1)).contiguous()
                self.model_tensors[field] = tensor
                setattr(self.wm, field, wp.from_torch(tensor, dtype=a.dtype))
        self.qpos, self.qvel = wp.to_torch(self.wd.qpos), wp.to_torch(self.wd.qvel)
        self.ctrl = wp.to_torch(self.wd.ctrl)
        self.xpos, self.xmat = wp.to_torch(self.wd.xpos), wp.to_torch(self.wd.xmat)
        self.warm = wp.to_torch(self.wd.qacc_warmstart)
        self.foot_ids = [self.m.body('robot_' + side + '_foot_contact_point').id for side in ('left', 'right')]
        self.feet_ids = [self.m.body('robot_' + side + '_ankle_roll_link').id for side in ('left', 'right')]
        self.pelvis = self.m.body('robot_pelvis').id
        term_bodies = [i for i in range(self.m.nbody) if any(t in (self.m.body(i).name or '') for t in ('pelvis', 'hip_', 'shoulder_'))]
        slots = np.full(self.m.ngeom, -1, np.int64)
        for i in range(self.m.ngeom):
            if self.m.geom_bodyid[i] in term_bodies: slots[i] = self.m.geom_bodyid[i]
        self.term_slots = torch.as_tensor(slots, device=device)
        self.joint_range = torch.as_tensor(self.m.jnt_range[1:], dtype=torch.float32, device=device)
        self.motor_limit = torch.as_tensor(self.m.actuator_ctrlrange[:, 1], dtype=torch.float32, device=device)
        self.max_steps = 1001
        self._init_world()
        self.reset()

    def rand(self, *shape):
        return torch.rand(shape, device=self.device, generator=self.gen)

    def uniform(self, shape, lo, hi):
        return lo + (hi - lo) * self.rand(*shape)

    def _sample_range(self, shape, lo, hi, holdlo, holdhi):
        if self.cfg.dr == 'none': return torch.ones(shape, device=self.device)
        if self.cfg.dr == 'train': return self.uniform(shape, lo, hi)
        side = self.rand(*shape) < .5
        return torch.where(side, self.uniform(shape, holdlo, lo), self.uniform(shape, hi, holdhi))

    def _init_world(self):
        n = self.num_envs
        names = ['pelvis'] + [side + '_' + joint + '_link' for side in ('left', 'right') for joint in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee')]
        ids = [self.m.body('robot_' + x).id for x in names]
        torso = self.m.body('robot_torso_link').id
        mass, inertia, ipos, friction = [self.model_tensors[k] for k in ('body_mass', 'body_inertia', 'body_ipos', 'geom_friction')]
        scale = self._sample_range((n, len(ids)), .9, 1.2, .8, 1.3)
        mass[:, ids] *= scale; inertia[:, ids] *= scale[..., None]
        if self.cfg.dr == 'none': added = torch.zeros(n, device=self.device)
        elif self.cfg.dr == 'holdout': added = self.uniform((n,), 3., 5.)
        else: added = self.uniform((n,), -1., 3.)
        ratio = (mass[:, torso] + added) / mass[:, torso]
        mass[:, torso] += added; inertia[:, torso] *= ratio[:, None]
        if self.cfg.dr != 'none': ipos[:, torso] += self.uniform((n, 3), -.05, .05)
        mu = self._sample_range((n,), .5, 1.25, .3, 1.5)
        if self.cfg.dr == 'train': mu = .5 + .75 * ((mu - .5) / .75 * 64).floor().add(.5) / 64
        mask = torch.tensor([i not in [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in self.feet_ids and self.m.geom_contype[g] > 0] for i in range(self.m.ngeom)], device=self.device)
        if self.cfg.dr != 'none': friction[:, mask, 0] = mu[:, None]
        refresh_subtree_mass(mass, self.model_tensors['body_subtreemass'], self.m.body_parentid)
        self.params = {'mass_scale': scale, 'torso_added_mass': added, 'friction': mu,
                       'torso_com_offset': ipos[:, torso] - const(self.m.body_ipos[torso], ipos)}

    def _commands(self):
        cmd = self.uniform((self.num_envs, 3), -1., 1.)
        return torch.where(self.rand(self.num_envs, 1) <= .2, torch.zeros_like(cmd), cmd), self.uniform((self.num_envs,), .8, 1.2)

    def _reset_mask(self, mask):
        n = self.num_envs
        q = const(Q0, self.qpos) * self.uniform((n, 29), .5, 1.5)
        self.qpos[mask, :2] = (self.origin[:, :2] + self.uniform((n, 2), -1., 1.))[mask]
        self.qpos[mask, 2] = (self.origin[:, 2] + .8)[mask]
        self.qpos[mask, 3:7] = const([1, 0, 0, 0], self.qpos)
        self.qpos[mask, 7:] = q[mask]
        self.qvel[mask, :6] = self.uniform((n, 6), -.5, .5)[mask]
        self.qvel[mask, 6:] = 0; self.warm[mask] = 0
        self.kp[mask] = self._sample_range((n, 29), .9, 1.1, .8, 1.2)[mask]
        self.kd[mask] = self._sample_range((n, 29), .9, 1.1, .8, 1.2)[mask]
        delay = (self.rand(n) * 2).long() if self.cfg.fixed_delay < 0 else torch.full((n,), self.cfg.fixed_delay, device=self.device)
        self.delay[mask] = delay[mask]
        self.last[mask] = 0; self.last2[mask] = 0; self.t[mask] = 0; self.push_t[mask] = 0
        self.push_at[mask] = self.uniform((n,), self.cfg.push_interval_lo / DT, self.cfg.push_interval_hi / DT).long()[mask]
        cmd, freq = self._commands(); self.cmd[mask] = cmd[mask]; self.freq[mask] = freq[mask]
        left = self.uniform((n,), -math.pi, math.pi)
        self.offset[mask] = torch.stack([left, torch.fmod(left + 2 * math.pi, 2 * math.pi) - math.pi], -1)[mask]

    def _kinematics(self):
        with self.wp.ScopedDevice(self.device), self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream())):
            self.mw.kinematics(self.wm, self.wd)

    def robot(self):
        self._kinematics()
        return Robot(self.qpos[:, :3], self.xmat[:, self.pelvis], self.qvel[:, :3], self.qvel[:, 3:6], self.qpos[:, 7:], self.qvel[:, 6:], self.xpos[:, self.foot_ids], self.xpos[:, self.feet_ids], self.xmat[:, self.feet_ids])

    def height(self, xy):
        if self.heights is None: return torch.zeros_like(xy[..., 0])
        x0, hs, _, _ = self.terrain_geom
        fx, fy = (xy[..., 0] - x0) / hs, (xy[..., 1] - x0) / hs
        i = fx.floor().long().clamp(0, self.heights.shape[0] - 2)
        j = fy.floor().long().clamp(0, self.heights.shape[1] - 2)
        u, v = (fx - i).clamp(0, 1), (fy - j).clamp(0, 1)
        h00, h10, h01, h11 = self.heights[i,j], self.heights[i+1,j], self.heights[i,j+1], self.heights[i+1,j+1]
        return torch.where(u >= v, h00 + u * (h10-h00) + v * (h11-h10), h00 + v * (h01-h00) + u * (h11-h01))

    def observe(self):
        r = self.robot()
        pn = self.uniform((self.num_envs, 29), -.01, .01) if self.cfg.observation_noise else None
        vn = self.uniform((self.num_envs, 29), -.1, .1) if self.cfg.observation_noise else None
        o, p = observations(r, self.last, self.cmd, self.phase, pn, vn)
        return {'obs': o, 'priv': p}

    def reset(self):
        n, dev = self.num_envs, self.device
        self.last = torch.zeros((n, 29), device=dev); self.last2 = self.last.clone()
        self.kp = torch.ones_like(self.last); self.kd = torch.ones_like(self.last)
        self.cmd = torch.zeros((n, 3), device=dev); self.freq = torch.ones(n, device=dev)
        self.offset = torch.zeros((n, 2), device=dev); self.phase = self.offset.clone()
        self.t = torch.zeros(n, device=dev, dtype=torch.long); self.delay = self.t.clone()
        self.push_t = self.t.clone(); self.push_at = self.t.clone()
        self._reset_mask(torch.ones(n, device=dev, dtype=torch.bool))
        self.phase = gait_phase(self.t, self.freq, self.offset, self.cmd)
        return self.step(torch.zeros_like(self.last))[0]

    def expert_state(self, measured): return self.last

    def _contact(self):
        wp, d = self.wp, self.wd
        c = d.contact
        geom, world = wp.to_torch(c.geom).long(), wp.to_torch(c.worldid).long()
        adr = wp.to_torch(c.efc_address).long()
        valid = torch.arange(world.shape[0], device=self.device) < wp.to_torch(d.nacon)[0]
        slot = torch.maximum(self.term_slots[geom[:, 0].clamp(0)], self.term_slots[geom[:, 1].clamp(0)])
        valid &= (slot >= 0) & (world >= 0) & (world < self.num_envs)
        w = world.clamp(0, self.num_envs - 1)
        force = wp.to_torch(d.efc.force)[w[:, None], adr.clamp(0, d.njmax - 1)] * (adr >= 0)
        friction, frame = wp.to_torch(c.friction), wp.to_torch(c.frame)
        f = torch.stack((force.sum(-1), (force[:, 0]-force[:, 1])*friction[:, 0], (force[:, 2]-force[:, 3])*friction[:, 1]), -1)
        F = (frame * f[:, :, None]).sum(1) * valid[:, None]
        out = torch.zeros((self.num_envs * self.m.nbody, 3), device=self.device)
        out.index_add_(0, w * self.m.nbody + slot.clamp(0), F)
        return (out.reshape(self.num_envs, self.m.nbody, 3).norm(dim=-1) > 1).any(-1)

    def step(self, action):
        a = action.float(); delayed = torch.where((self.delay == 0)[:, None], a, torch.where((self.delay == 1)[:, None], self.last, self.last2)).clamp(-100, 100)
        peak = torch.zeros(self.num_envs, device=self.device); sat = torch.zeros_like(peak)
        with self.wp.ScopedDevice(self.device), self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream())):
            for _ in range(4):
                tau = torques(self.qpos[:, 7:], self.qvel[:, 6:], delayed, self.kp, self.kd)
                self.ctrl.copy_(tau)
                peak = torch.maximum(peak, torch.minimum(tau.abs(), self.motor_limit).amax(-1))
                sat += (tau.abs() >= self.motor_limit).float().mean(-1) / 4
                self.mw.step(self.wm, self.wd)
        fall = self._contact(); self.t += 1
        diverged = ~(torch.isfinite(self.qpos).all(-1) & torch.isfinite(self.qvel).all(-1)) | (self.qvel.abs() > 1000).any(-1)
        fall |= diverged
        robot = self.robot()
        terms = reward_terms(robot, robot.foot_p[:, :, 2] - self.height(robot.foot_p[:, :, :2]), a, self.last, self.cmd, self.phase)
        weighted_terms = weighted(terms, self.cfg.rew, self.scale)
        weighted_terms = {k: torch.where(diverged, 0., v) for k, v in weighted_terms.items()}
        reward = sum(weighted_terms.values())
        done = fall | (self.t > 1000)
        g = -robot.R[:, 2, :]
        vb = torch.einsum('nji,nj->ni', robot.R, robot.v)
        info = {'terms': weighted_terms, 'fall': fall, 'v_err': (self.cmd[:, :2] - vb[:, :2]).norm(dim=-1),
                'tilt': g[:, :2].norm(dim=-1) > .8, 'joint_limit': ((robot.q < self.joint_range[:, 0]) | (robot.q > self.joint_range[:, 1])).any(-1),
                'tau': peak, 'saturation': sat, 'action_rate': (a-self.last).norm(dim=-1), 'target': delayed,
                'stages': {'request': a, 'clipped': a.clamp(-100, 100), 'filtered': a.clamp(-100, 100),
                           'delivered': delayed, 'applied': torch.maximum(torch.minimum(tau, self.motor_limit), -self.motor_limit)}}
        self.last2.copy_(self.last); self.last.copy_(a)
        if self.cfg.penalty_scale < 0:
            finished = done.float(); count = finished.sum()
            mean_len = (self.t * finished).sum() / count.clamp(min=1)
            weight = (count / max(1, int(1000 * self.num_envs / 4096))).clamp(max=1)
            self.avg_len = torch.where(count > 0, self.avg_len * (1 - weight) + mean_len * weight, torch.as_tensor(self.avg_len, device=self.device))
            degree = .00025 if self.cfg.preset == 'ppo' else .001
            floor = 0.0 if self.cfg.preset == 'ppo' else .5
            factor = torch.where(self.avg_len < 150, 1 - degree, torch.where(self.avg_len > 750, 1 + degree, 1.0))
            self.scale = (torch.as_tensor(self.scale, device=self.device) * factor).clamp(floor, 1.)
        timeout = (self.t > 1000) & ~fall
        snap = (self.qpos.clone(), self.qvel.clone(), self.last.clone(), self.cmd.clone(), self.phase.clone()) if done.any() else None
        self._reset_mask(done)
        self.phase = gait_phase(self.t, self.freq, self.offset, self.cmd)
        cmd, freq = self._commands(); change = self.t.remainder(500) == 0
        self.cmd = torch.where(change[:, None], cmd, self.cmd); self.freq = torch.where(change, freq, self.freq)
        self.push_t += 1; push = (self.push_t == self.push_at) & self.cfg.push
        self.qvel[:, :2] = torch.where(push[:, None], self.uniform((self.num_envs, 2), -1., 1.), self.qvel[:, :2])
        self.push_t = torch.where(push, 0, self.push_t)
        self.push_at = torch.where(push, self.uniform((self.num_envs,), self.cfg.push_interval_lo / DT, self.cfg.push_interval_hi / DT).long(), self.push_at)
        if snap is not None:   # terminal critic obs: pre-reset physics, post-step last action / command / phase (as the next obs would be without the reset)
            cur = (self.qpos.clone(), self.qvel.clone(), self.last.clone(), self.cmd.clone(), self.phase.clone())
            m = done[:, None]
            self.qpos.copy_(torch.where(m, snap[0], self.qpos)); self.qvel.copy_(torch.where(m, snap[1], self.qvel))
            self.last.copy_(torch.where(m, snap[2], self.last)); self.cmd.copy_(torch.where(m, snap[3], self.cmd)); self.phase.copy_(torch.where(m, snap[4], self.phase))
            info['terminal_priv'] = self.observe()['priv']
            self.qpos.copy_(cur[0]); self.qvel.copy_(cur[1]); self.last.copy_(cur[2]); self.cmd.copy_(cur[3]); self.phase.copy_(cur[4]); self._kinematics()
        info['timeout'] = timeout
        return self.observe(), reward, done, info


def train_cfg(): return Cfg()


def prepare_cfg(cfg, overrides):
    if cfg.preset == 'ppo' and 'rew.alive' not in overrides: cfg.rew.alive = 1.0
    return cfg


def make_env(cfg, device): return G1Velocity(cfg, device)


class ZeroExpert:
    def act(self, state): return torch.zeros_like(state)


def make_expert(cfg, device): return ZeroExpert()


CONDITIONS = {
    'reference': {'dr': 'train', 'terrain': 'mix', 'terrain_scale': .5, 'fixed_delay': -1, 'push': True},
    'train_dr': {'dr': 'train', 'terrain': 'mix', 'terrain_scale': .5, 'fixed_delay': -1, 'push': True},
    'holdout_dr': {'dr': 'holdout', 'terrain': 'mix', 'terrain_scale': .5, 'fixed_delay': -1, 'push': True},
    'latency40': {'dr': 'train', 'terrain': 'mix', 'terrain_scale': .5, 'fixed_delay': 2, 'push': True},
    'push': {'dr': 'train', 'terrain': 'mix', 'terrain_scale': .5, 'fixed_delay': -1, 'push': True, 'push_interval_lo': 1., 'push_interval_hi': 1.},
}
ERR_KEY = 'v_rmse'
TRAIN_CONDITION = 'train_dr'


def evaluate(ctrl, base, cond, n=8, seed=123, device='cuda', stages=True):
    from dataclasses import replace

    from common import tail
    cfg = replace(base, **cond, num_envs=n, seed=seed, penalty_scale=1.0)
    env = G1Velocity(cfg, device); od = env.observe()
    initial_kp, initial_kd, initial_delay = env.kp.clone(), env.kd.clone(), env.delay.clone()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    fell = torch.zeros_like(alive); tilt = fell.clone(); joint = fell.clone()
    zeros = lambda: torch.zeros(n, device=device)
    v2, count, peak, sat, stepmax, commandmax = zeros(), zeros(), zeros(), zeros(), zeros(), zeros()
    terms_sum, rate_samples, saturation_samples, stage_sums = {}, [], [], {}
    for _ in range(env.max_steps):
        previous_cmd = env.cmd.clone()
        od, _, done, info = env.step(ctrl(od, env)); m = alive.float()
        commandmax = torch.maximum(commandmax, (alive & ~done) * (env.cmd - previous_cmd).norm(dim=-1))
        count += m; v2 += m * info['v_err'].square(); peak = torch.maximum(peak, m * info['tau'])
        sat += m * info['saturation']; stepmax = torch.maximum(stepmax, m * info['action_rate'])
        rate_samples.append(torch.where(alive, info['action_rate'], torch.nan))
        saturation_samples.append(torch.where(alive, info['saturation'], torch.nan))
        tilt |= alive & info['tilt']; joint |= alive & info['joint_limit']; fell |= alive & info['fall']
        if stages:
            for name, value in info['stages'].items():
                av = value.abs(); mask = alive[:, None].float()
                limit = env.motor_limit if name == 'applied' else 100.
                stats = stage_sums.setdefault(name, [torch.zeros((), device=device) for _ in range(4)])
                stats[0] += (av * mask).sum(); stats[1] = torch.maximum(stats[1], (av * mask).max())
                stats[2] += ((av >= limit) * mask).sum(); stats[3] += mask.sum() * av.shape[-1]
        for k, v in info['terms'].items(): terms_sum[k] = terms_sum.get(k, 0.) + (m * v).sum()
        alive &= ~done
        if not alive.any(): break
    vr = (v2 / count.clamp(min=1)).sqrt()
    worst = torch.where(fell, 1e6 + vr, vr).argmax().item()
    params = {k: v[worst].detach().cpu().tolist() for k, v in env.params.items()}
    params.update(kp_scale=initial_kp[worst].cpu().tolist(), kd_scale=initial_kd[worst].cpu().tolist(), latency_steps=int(initial_delay[worst]))
    rates = torch.stack(rate_samples); sats = torch.stack(saturation_samples)
    rates = rates[torch.isfinite(rates)]; sats = sats[torch.isfinite(sats)]
    out = {'n': n, 'seed': seed, 'success': (~fell & ~alive).float().mean().item(),
           'violation_rate': (tilt | joint).float().mean().item(), 'tilt_violation_rate': tilt.float().mean().item(),
           'joint_limit_violation_rate': joint.float().mean().item(),
           'violation_definitions': {'tilt': 'projected gravity xy norm > 0.8 at any step', 'joint_limit': 'any joint outside its MJCF range at any step', 'aggregation': 'fraction of episodes'},
           'v_rmse': tail(vr), 'peak_tau': tail(peak), 'sat_frac': tail(sat / count.clamp(min=1)), 'act_step_max': tail(stepmax),
           'command_step_max': tail(commandmax),
           'torque_saturation_p95': torch.quantile(sats, .95).item(), 'action_rate_p95': torch.quantile(rates, .95).item(),
           'reward_terms': {k: (v / count.sum().clamp(min=1)).item() for k, v in terms_sum.items()},
           'worst_episode': {'fell': bool(fell[worst]), 'v_rmse': vr[worst].item(), 'params': params}}
    if stages:
        out['stages'] = {k: {'mean_abs': (v[0] / v[3].clamp(min=1)).item(), 'max_abs': v[1].item(),
                             'sat_frac': (v[2] / v[3].clamp(min=1)).item()} for k, v in stage_sums.items()}
    return out


def eval_suite(ctrl, base, conds=None, n=8, seed=123, device='cuda', stages=True):
    result = {}
    for k in (conds or CONDITIONS):
        # Reference and train_dr share a distribution but use independent draws.
        condition_seed = seed + 1 if k == 'train_dr' else seed
        result[k] = evaluate(ctrl, base, CONDITIONS[k], n, condition_seed, device, stages)
    return result
