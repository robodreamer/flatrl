"""Unitree G1 velocity tracking on NablaEngine (differentiable physics), optional extra flatrl[nabla].

Same task math as task_g1_velocity.py (observations, reward terms, commands, gait clock, DR set, pushes, delay,
penalty curriculum), imported from it so the two stay in sync. What differs, and why:
- Physics: nablaengine.torch_ffi.step on the engine's packaged G1 (MuJoCo Menagerie G1 with the same PD gains, 5 ms
  substeps x 4, Newton solver) on flat ground; actuators are position servos (kp, kv per world) with forcerange set to
  the effort limits, so the engine computes tau = kp (q* - q) - kv qd, clamped, at every substep (as the reference does).
- Terminations: pelvis height drop > term_height or |g_xy| > term_tilt (no torso-contact force query); timeouts at 1000.
- Friction DR: per-world foot-pair friction (the engine's friction input), not floor-geom friction.
- Terrain: flat only (the engine build used here has no heightfield).
Every op on physics state is out of place, so a window of steps is differentiable end to end (qpos, qvel, ctrl).
"""
import json
import math
import os
from dataclasses import dataclass, replace

import torch

from task_g1_velocity import DT, EFFORT, KD, KP, POSE_W, Q0, Robot, const, gait_phase, observations, reward_terms, weighted  # noqa: F401
from task_g1_velocity import Rew as G1Rew

INSTALL_HINT = ("g1_velocity_nabla needs the optional extra: pip install 'flatrl[nabla]' (nablaengine[torch]) and the nvcc of a "
                "CUDA 12.x toolkit for the engine's one-time build (NVCC=... or nvcc on PATH)")
INERTIAL = ('pelvis', 'left_hip_pitch_link', 'left_hip_roll_link', 'left_hip_yaw_link', 'left_knee_link',
            'right_hip_pitch_link', 'right_hip_roll_link', 'right_hip_yaw_link', 'right_knee_link')
CASES = [[0.0, 0.0, 0.0], [-0.8, 0.0, 0.0], [-0.4, 0.0, 0.0], [0.2, 0.0, 0.0], [0.5, 0.0, 0.0], [0.8, 0.0, 0.0],
         [1.2, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, -0.4, 0.0], [0.0, 0.0, 0.8], [0.0, 0.0, -0.8], [0.0, 0.0, 1.2],
         [0.5, 0.0, 0.5], [0.8, 0.2, -0.4], [-0.4, -0.2, 0.4]]   # the 15 joystick-grid command cases (vx, vy, wz)
Z_STAND, FOOT_DOWN, LEFT, RIGHT, PELVIS = 0.755, -0.037, 7, 13, 1
_ENGINE = {}


@dataclass
class Rew(G1Rew):
    tracking_lin_l1: float = 0.0  # positive weight on negative planar error magnitude
    tracking_yaw_l1: float = 0.0  # positive weight on negative absolute yaw rate error


@dataclass
class Cfg:
    num_envs: int = 2048
    seed: int = 0
    dr: str = 'train'
    fixed_delay: int = -1
    push: bool = True
    push_interval_lo: float = 5.0
    push_interval_hi: float = 10.0
    train_push_interval: tuple = (0., 0.)  # optional training-only interval in seconds
    train_delay_max: int = -1              # optional training-only upper bound in control steps
    obs_history: int = 1
    penalty_scale: float = -1.0
    observation_noise: bool = True
    reset_noise: bool = True
    iterations: int = 10
    term_height: float = 0.25
    term_tilt: float = 0.8
    preset: str = 'fast_sac'
    eval_cmds: bool = False      # evaluation: hold the CASES (repeated eval_reps times) from a standing start
    eval_reps: int = 1
    eval_train_n: int = 1
    rew: Rew = None

    def __post_init__(self):
        if self.rew is None: self.rew = Rew(alive=1.0 if self.preset == 'ppo' else 10.0)


def engine():
    """Load the engine once per process (one library per process): model, params layout, defaults."""
    if _ENGINE: return _ENGINE
    try:
        import mujoco
        import nablaengine
        import numpy as np
        from nablaengine import params as nparams
        from nablaengine import torch_ffi
    except ImportError as e:
        raise ImportError(INSTALL_HINT) from e
    d = os.path.join(os.path.dirname(nablaengine.__file__), '_fixtures', 'mjlab')
    m = mujoco.MjModel.from_binary_path(os.path.join(d, 'g1_train.mjb'))
    fp = np.asarray(json.load(open(os.path.join(d, 'g1_meta.json')))['foot_pairs'])
    m.actuator_forcelimited[:] = 1; m.actuator_forcerange[:, 0] = -np.asarray(EFFORT); m.actuator_forcerange[:, 1] = EFFORT
    P = nparams.PhysicsParams(('body_inertial', 'torso_mass', 'torso_inertia', 'actuator_kp', 'actuator_kv'), inertial_bodies=INERTIAL, nu=m.nu)
    info = torch_ffi.init(model=m, foot_pairs=fp, com_body='torso_link', params=P)
    dfl = P.defaults(m, fp, 'torso_link')
    _ENGINE.update(ffi=torch_ffi, m=m, P=P, info=info, foot_pairs=fp, defaults=dfl, layout={k.replace('params.', ''): v for k, v in info['com_layout'].items()})
    return _ENGINE


def quat_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


class _CotClip(torch.autograd.Function):
    """Identity forward; backward clips each row's cotangent norm to kappa x the median row norm (rows with gradient)."""
    @staticmethod
    def forward(ctx, x, kappa): ctx.kappa = kappa; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        n = g.norm(dim=-1); live = n > 0
        if ctx.kappa <= 0 or not live.any(): return g, None
        thr = ctx.kappa * n[live].median()
        return g * (thr / (n + 1e-30)).clamp(max=1.0)[:, None], None


def cot_clip(x, kappa): return _CotClip.apply(x, kappa)


class G1VelocityNabla:
    """Batched, differentiable G1 velocity env on NablaEngine. Same API as G1Velocity (observe / step / reset)."""
    action_dim = 29
    obs_dim = action_dim + 3 + 1 + 2 + 2 + action_dim + action_dim + 3 + 2
    priv_dim = obs_dim + 3
    state_keys = ('qpos', 'qvel', 'warm', 'last', 'last2', 'cmd', 'freq', 'offset', 'phase', 't', 'delay', 'push_t', 'push_at',
                  'com', 'friction', 'mass_scale', 'added', 'com_off', 'kp', 'kd')

    def __init__(self, cfg, device):
        if not str(device).startswith('cuda'): raise ValueError('g1_velocity_nabla requires a CUDA device')
        if cfg.dr not in ('train', 'holdout', 'none'): raise ValueError(f'unknown dr set: {cfg.dr}')
        E = engine(); self.E, self.ffi, self.m = E, E['ffi'], E['m']
        self.cfg, self.device = cfg, device
        if cfg.obs_history < 1: raise ValueError('obs_history must be positive')
        self.obs_dim = type(self).obs_dim * cfg.obs_history
        if cfg.obs_history > 1:
            self.state_keys = (*self.state_keys, 'history')
        train_dr = not cfg.eval_cmds and cfg.dr == 'train'
        self.push_interval = cfg.train_push_interval if train_dr and any(cfg.train_push_interval) else (cfg.push_interval_lo, cfg.push_interval_hi)
        if train_dr and any(cfg.train_push_interval) and (len(self.push_interval) != 2 or not 0 < self.push_interval[0] <= self.push_interval[1]):
            raise ValueError('push interval must contain two positive, ordered times')
        if cfg.train_delay_max not in (-1, 0, 1, 2):
            raise ValueError('train_delay_max must be -1, 0, 1 or 2')
        self.delay_choices = cfg.train_delay_max + 1 if train_dr and cfg.train_delay_max >= 0 else 2
        self.cases = torch.tensor(CASES, device=device).repeat_interleave(cfg.eval_reps, 0) if cfg.eval_cmds else None
        self.num_envs = len(self.cases) if cfg.eval_cmds else cfg.num_envs
        self.scale = (0.1 if cfg.preset == 'ppo' else 0.5) if cfg.penalty_scale < 0 else cfg.penalty_scale
        self.avg_len = 0.0; self.max_steps = 1001; self.cot_kappa = 0.0
        self.gen = torch.Generator(device=device).manual_seed(cfg.seed)
        m = self.m
        self.lo = torch.tensor(m.actuator_ctrlrange[:, 0], dtype=torch.float32, device=device)
        self.hi = torch.tensor(m.actuator_ctrlrange[:, 1], dtype=torch.float32, device=device)
        self.joint_range = torch.tensor(m.jnt_range[1:], dtype=torch.float32, device=device)
        self.motor_limit = const(EFFORT, self.lo)
        import numpy as np
        dfl = {k: torch.tensor(np.asarray(v, np.float32), device=device) for k, v in E['defaults'].items()}
        self.dfl = dfl
        self.com0 = self.pack_params(torch.ones(1, len(INERTIAL), device=device), torch.zeros(1, device=device), torch.zeros(1, 3, device=device),
                                     torch.ones(1, 29, device=device), torch.ones(1, 29, device=device))
        self.reset()

    # ------------------------------------------------------------- packing
    def pack_params(self, mass_scale, added, com_offset, kp_scale, kd_scale):
        """(B, com_words) com input: COM offset of torso_link, then the PhysicsParams columns (layout from the engine)."""
        L, d, n = self.E['layout'], self.dfl, mass_scale.shape[0]
        cols = torch.zeros(n, self.E['info']['com_words'], device=self.device)
        bi = d['body_inertial'][None].repeat(n, 1, 1)
        bi[..., 0] *= mass_scale; bi[..., 1:4] *= mass_scale[..., None]
        tm = d['torso_mass'][None] + added[:, None]; ratio = tm / d['torso_mass'][None]
        put = {'com_offset': com_offset, 'torso_mass': tm, 'torso_inertia': d['torso_inertia'][None] * ratio, 'body_inertial': bi.reshape(n, -1),
               'actuator_kp': d['actuator_kp'][None] * kp_scale, 'actuator_kv': d['actuator_kv'][None] * kd_scale}
        for k, (a, w) in L.items(): cols[:, a:a + w] = put[k]
        return cols

    def ctrl(self, action):
        """Policy action -> joint-position setpoint of the servos (default pose + 0.25 a, inside ctrlrange)."""
        return torch.maximum(torch.minimum(const(Q0, action) + 0.25 * action, self.hi), self.lo)

    def action_of_ctrl(self, ctrl): return (ctrl - const(Q0, ctrl)) / 0.25

    def pack_state(self):
        return torch.cat([getattr(self, k).float().reshape(self.num_envs, -1) for k in self.state_keys], -1)

    def unpack_state(self, flat):
        i = 0
        for k in self.state_keys:
            ref = getattr(self, k); w = ref.reshape(self.num_envs, -1).shape[1]; x = flat[:, i:i + w].reshape(ref.shape); i += w
            setattr(self, k, x.round().to(ref.dtype) if not ref.dtype.is_floating_point else x.contiguous())
        self.params = {'mass_scale': self.mass_scale, 'torso_added_mass': self.added, 'friction': self.friction, 'torso_com_offset': self.com_off}
        self._kin = None

    # ------------------------------------------------------------- randomness
    def rand(self, *shape): return torch.rand(shape, device=self.device, generator=self.gen)

    def uniform(self, shape, lo, hi): return lo + (hi - lo) * self.rand(*shape)

    def _sample_range(self, shape, lo, hi, holdlo, holdhi):
        if self.cfg.dr == 'none': return torch.ones(shape, device=self.device)
        if self.cfg.dr == 'train': return self.uniform(shape, lo, hi)
        side = self.rand(*shape) < .5
        return torch.where(side, self.uniform(shape, holdlo, lo), self.uniform(shape, hi, holdhi))

    def _commands(self):
        n = self.num_envs
        if self.cases is not None: return self.cases.clone(), torch.ones(n, device=self.device)
        cmd = self.uniform((n, 3), -1., 1.)
        return torch.where(self.rand(n, 1) <= .2, torch.zeros_like(cmd), cmd), self.uniform((n,), .8, 1.2)

    def _world(self):
        """Episode DR: link mass scale, torso added mass and COM, foot friction (sampled once, as the reference)."""
        n, dr = self.num_envs, self.cfg.dr
        self.mass_scale = self._sample_range((n, len(INERTIAL)), .9, 1.2, .8, 1.3)
        self.added = torch.zeros(n, device=self.device) if dr == 'none' else (self.uniform((n,), 3., 5.) if dr == 'holdout' else self.uniform((n,), -1., 3.))
        self.com_off = torch.zeros(n, 3, device=self.device) if dr == 'none' else self.uniform((n, 3), -.05, .05)
        mu = self._sample_range((n,), .5, 1.25, .3, 1.5)
        if dr == 'train': mu = .5 + .75 * ((mu - .5) / .75 * 64).floor().add(.5) / 64
        self.friction = torch.full((n,), 0.8, device=self.device) if dr == 'none' else mu
        self.params = {'mass_scale': self.mass_scale, 'torso_added_mass': self.added, 'friction': self.friction, 'torso_com_offset': self.com_off}

    def _reset_states(self, mask):
        """Fresh episodes where mask: pose, velocity, gains, delay, command, gait offsets (out of place for autograd)."""
        n, dev, m1 = self.num_envs, self.device, mask[:, None]
        q = const(Q0, self.lo).expand(n, 29) * (self.uniform((n, 29), .5, 1.5) if self.cfg.reset_noise else 1.)
        xy = self.uniform((n, 2), -1., 1.) if self.cfg.reset_noise else torch.zeros(n, 2, device=dev)
        qpos = torch.cat([xy, torch.full((n, 1), .8, device=dev), const([1, 0, 0, 0], q).expand(n, 4), q], -1)
        qvel = torch.cat([self.uniform((n, 6), -.5, .5) if self.cfg.reset_noise else torch.zeros(n, 6, device=dev), torch.zeros(n, 29, device=dev)], -1)
        self.qpos = torch.where(m1, qpos, self.qpos); self.qvel = torch.where(m1, qvel, self.qvel); self.warm = torch.where(m1, 0., self.warm)
        kp = self._sample_range((n, 29), .9, 1.1, .8, 1.2); kd = self._sample_range((n, 29), .9, 1.1, .8, 1.2)
        self.kp = torch.where(m1, kp, self.kp); self.kd = torch.where(m1, kd, self.kd)
        com = self.pack_params(self.mass_scale, self.added, self.com_off, self.kp, self.kd)
        self.com = torch.where(m1, com, self.com)
        delay = (self.rand(n) * self.delay_choices).long() if self.cfg.fixed_delay < 0 else torch.full((n,), self.cfg.fixed_delay, device=dev)
        self.delay = torch.where(mask, delay, self.delay)
        self.last = torch.where(m1, 0., self.last); self.last2 = torch.where(m1, 0., self.last2)
        self.t = torch.where(mask, 0, self.t); self.push_t = torch.where(mask, 0, self.push_t)
        lo, hi = self.push_interval
        self.push_at = torch.where(mask, self.uniform((n,), lo / DT, hi / DT).long(), self.push_at)
        cmd, freq = self._commands(); self.cmd = torch.where(m1, cmd, self.cmd); self.freq = torch.where(mask, freq, self.freq)
        left = self.uniform((n,), -math.pi, math.pi)
        self.offset = torch.where(m1, torch.stack([left, torch.fmod(left + 2 * math.pi, 2 * math.pi) - math.pi], -1), self.offset)
        self._kin = None

    def reset(self):
        n, dev = self.num_envs, self.device
        z = lambda *s: torch.zeros(s, device=dev)
        self.qpos, self.qvel, self.warm = z(n, 36), z(n, 35), z(n, 35)
        self.last, self.last2, self.kp, self.kd = z(n, 29), z(n, 29), z(n, 29), z(n, 29)
        self.cmd, self.freq, self.offset = z(n, 3), z(n), z(n, 2)
        self.t = torch.zeros(n, device=dev, dtype=torch.long); self.delay, self.push_t, self.push_at = self.t.clone(), self.t.clone(), self.t.clone()
        self.com = self.com0.repeat(n, 1)
        if self.cfg.obs_history > 1:
            self.history = z(n, self.cfg.obs_history - 1, type(self).obs_dim)
        self._world(); self._reset_states(torch.ones(n, dtype=torch.bool, device=dev))
        self.phase = gait_phase(self.t, self.freq, self.offset, self.cmd)
        return self.observe()

    def detach(self):
        for k in ('qpos', 'qvel', 'warm', 'last', 'last2'): setattr(self, k, getattr(self, k).detach())
        if self.cfg.obs_history > 1: self.history = self.history.detach()
        self._kin = None if self._kin is None else tuple(x.detach() for x in self._kin)

    # ------------------------------------------------------------- physics
    def physics(self, qpos, qvel, warm, ctrl, remat=False):
        """One 20 ms control step (4 x 5 ms substeps) with the output state's kinematics; differentiable in qpos, qvel, ctrl."""
        fr, com = self.friction.contiguous(), self.com.contiguous()
        f = lambda a, b, c, u: self.ffi.step(a.contiguous(), b.contiguous(), c.contiguous(), u.contiguous(), fr, com, kinematics=True, iterations=self.cfg.iterations)
        if remat and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(f, qpos, qvel, warm.detach(), ctrl, use_reentrant=False)
        return f(qpos, qvel, warm.detach(), ctrl)

    def robot(self):
        if self._kin is None: self._kin = tuple(self.ffi.kinematics(self.qpos.contiguous(), self.qvel.contiguous(), self.com.contiguous()))[1:3]
        xpos, xquat = self._kin
        R = quat_mat(xquat[:, [PELVIS, LEFT, RIGHT]])
        feet_p = xpos[:, [LEFT, RIGHT]]; feet_R = R[:, 1:]
        foot_p = feet_p + FOOT_DOWN * feet_R[..., :, 2]
        return Robot(self.qpos[:, :3], R[:, 0], self.qvel[:, :3], self.qvel[:, 3:6], self.qpos[:, 7:], self.qvel[:, 6:], foot_p, feet_p, feet_R)

    def _observe_frame(self):
        r = self.robot()
        pn = self.uniform((self.num_envs, 29), -.01, .01) if self.cfg.observation_noise else None
        vn = self.uniform((self.num_envs, 29), -.1, .1) if self.cfg.observation_noise else None
        return observations(r, self.last, self.cmd, self.phase, pn, vn)

    def observe(self):
        o, p = self._observe_frame()
        if self.cfg.obs_history > 1:
            self._obs_frame = o
            o = torch.cat([o, self.history.flatten(1)], -1)
        return {'obs': o, 'priv': p}

    def hazards(self, robot):
        """Termination errors (pelvis drop below standing height, |g_xy|) with their thresholds, for smooth penalties."""
        return (Z_STAND - robot.p[:, 2], self.cfg.term_height), ((-robot.R[:, 2, :2]).norm(dim=-1), self.cfg.term_tilt)

    def step(self, action, remat=False):
        a = action if action.dtype == torch.float32 else action.float()
        if self.cot_kappa > 0 and a.requires_grad: a = cot_clip(a, self.cot_kappa)
        clipped = a.clamp(-100, 100)
        delayed = torch.where((self.delay == 0)[:, None], clipped, torch.where((self.delay == 1)[:, None], self.last, self.last2))
        target = self.ctrl(delayed)
        q0, qd0 = self.qpos[:, 7:], self.qvel[:, 6:]
        tau = (self.kp * const(KP, q0) * (target - q0) - self.kd * const(KD, q0) * qd0).detach()   # control-rate estimate for logging
        out = self.physics(self.qpos.contiguous(), self.qvel.contiguous(), self.warm, target.contiguous(), remat)
        self.qpos, self.qvel, self.warm = out[0], out[1], out[2].detach(); self._kin = (out[4], out[5]); self.t = self.t + 1
        robot = self.robot()
        (ez, hz), (et, ht) = self.hazards(robot)
        diverged = ~(torch.isfinite(self.qpos).all(-1) & torch.isfinite(self.qvel).all(-1)) | (self.qvel.abs() > 1000).any(-1)
        fall = ((ez > hz) | (et > ht) | diverged).detach()
        terms = reward_terms(robot, robot.foot_p[:, :, 2], a, self.last, self.cmd, self.phase)
        vb = torch.einsum('nji,nj->ni', robot.R, robot.v)
        v_err = (self.cmd[:, :2] - vb[:, :2]).norm(dim=-1)
        if self.cfg.rew.tracking_lin_l1:
            terms['tracking_lin_l1'] = -v_err
        if self.cfg.rew.tracking_yaw_l1:
            terms['tracking_yaw_l1'] = -(self.cmd[:, 2] - robot.w[:, 2]).abs()
        wt = {k: torch.where(diverged, 0., v) for k, v in weighted(terms, self.cfg.rew, self.scale).items()}
        reward = sum(wt.values())
        done = fall | (self.t > 1000)
        applied = torch.maximum(torch.minimum(tau, self.motor_limit), -self.motor_limit)
        info = {'terms': wt, 'fall': fall, 'v_err': v_err.detach(), 'tilt': (et > .8).detach(),
                'joint_limit': ((robot.q < self.joint_range[:, 0]) | (robot.q > self.joint_range[:, 1])).any(-1).detach(),
                'tau': applied.abs().amax(-1), 'saturation': (tau.abs() >= self.motor_limit).float().mean(-1), 'action_rate': (a - self.last).norm(dim=-1).detach(),
                'target': target, 'hazards': ((ez, hz), (et, ht)), 'diverged': diverged,
                'stages': {'request': a.detach(), 'clipped': clipped.detach(), 'filtered': target.detach(), 'delivered': delayed.detach(), 'applied': applied}}
        self.last2, self.last = self.last, a
        if self.cfg.penalty_scale < 0:
            finished = done.float(); count = finished.sum()
            mean_len = (self.t * finished).sum() / count.clamp(min=1)
            weight = (count / max(1, int(1000 * self.num_envs / 4096))).clamp(max=1)
            self.avg_len = torch.where(count > 0, self.avg_len * (1 - weight) + mean_len * weight, torch.as_tensor(self.avg_len, device=self.device))
            degree, floor = (.00025, 0.0) if self.cfg.preset == 'ppo' else (.001, .5)
            factor = torch.where(self.avg_len < 150, 1 - degree, torch.where(self.avg_len > 750, 1 + degree, 1.0))
            self.scale = (torch.as_tensor(self.scale, device=self.device) * factor).clamp(floor, 1.)
        info['timeout'] = (self.t > 1000) & ~fall
        info['terminal_priv'] = self._observe_frame()[1] if done.any() else None   # pre-reset state, post-step action
        if self.cfg.obs_history > 1:
            history = torch.cat([self._obs_frame[:, None], self.history[:, :-1]], 1)
            self.history = torch.where(done[:, None, None], 0., history)
        self._reset_states(done)
        self.phase = gait_phase(self.t, self.freq, self.offset, self.cmd)
        if self.cases is None:
            cmd, freq = self._commands(); change = self.t.remainder(500) == 0
            self.cmd = torch.where(change[:, None], cmd, self.cmd); self.freq = torch.where(change, freq, self.freq)
        self.push_t = self.push_t + 1; push = (self.push_t == self.push_at) & self.cfg.push
        self.qvel = torch.cat([torch.where(push[:, None], self.uniform((self.num_envs, 2), -1., 1.), self.qvel[:, :2]), self.qvel[:, 2:]], -1)
        if push.any(): self._kin = None
        self.push_t = torch.where(push, 0, self.push_t)
        lo, hi = self.push_interval
        self.push_at = torch.where(push, self.uniform((self.num_envs,), lo / DT, hi / DT).long(), self.push_at)
        return self.observe(), reward, done, info

    def expert_state(self, measured): return self.last


def train_cfg(): return Cfg()


def prepare_cfg(cfg, overrides):
    if cfg.preset == 'ppo' and 'rew.alive' not in overrides: cfg.rew.alive = 1.0
    return cfg


def make_env(cfg, device): return G1VelocityNabla(cfg, device)


class ZeroExpert:
    def act(self, state): return torch.zeros_like(state)


def make_expert(cfg, device): return ZeroExpert()


CONDITIONS = {   # the 15 command cases, 10 s each from a standing start
    'grid_nodr': {'dr': 'none', 'push': False, 'observation_noise': False, 'fixed_delay': 0, 'eval_reps': 1},
    'grid_dr': {'dr': 'train', 'push': True, 'observation_noise': True, 'fixed_delay': -1, 'eval_reps': 16},
    'holdout_dr': {'dr': 'holdout', 'push': True, 'observation_noise': True, 'fixed_delay': -1, 'eval_reps': 16},
}
ERR_KEY = 'v_rmse'
TRAIN_CONDITION = 'grid_dr'
EVAL_EXTRA = ('grid_nodr',)
EVAL_STEPS, EVAL_SETTLE = 500, 100


@torch.no_grad()
def evaluate(ctrl, base, cond, n=8, seed=123, device='cuda', stages=True):
    """Joystick grid: every case held 10 s from standing; realized velocity (heading frame, mean over the steps after
    the 2 s settle while upright) vs the command, falls, and the flatrl tail ledger. n is ignored (eval_reps sets it)."""
    from common import tail
    cfg = replace(base, **cond, seed=seed, penalty_scale=1.0, eval_cmds=True, reset_noise=False)
    env = G1VelocityNabla(cfg, device); od = env.observe(); N = env.num_envs
    alive = torch.ones(N, dtype=torch.bool, device=device); fell = ~alive; tilt = fell.clone(); joint = fell.clone()
    zeros = lambda *s: torch.zeros((N,) + s, device=device)
    vsum, cnt, v2, peak, sat, stepmax, steps = zeros(3), zeros(), zeros(), zeros(), zeros(), zeros(), zeros()
    terms_sum, stage_sums = {}, {}
    for k in range(EVAL_STEPS):
        od, _, done, info = env.step(ctrl(od, env)); m = alive.float()
        steps += m; v2 += m * info['v_err'].square(); peak = torch.maximum(peak, m * info['tau']); sat += m * info['saturation']
        stepmax = torch.maximum(stepmax, m * info['action_rate'])
        tilt |= alive & info['tilt']; joint |= alive & info['joint_limit']; fell |= alive & info['fall']; alive &= ~info['fall']
        if k >= EVAL_SETTLE:
            r = env.robot(); yaw = torch.atan2(r.R[:, 1, 0], r.R[:, 0, 0])
            vx = yaw.cos() * r.v[:, 0] + yaw.sin() * r.v[:, 1]; vy = -yaw.sin() * r.v[:, 0] + yaw.cos() * r.v[:, 1]
            wz = torch.einsum('nij,nj->ni', r.R, r.w)[:, 2]
            a = alive.float(); vsum += a[:, None] * torch.stack([vx, vy, wz], -1); cnt += a
        for kk, v in info['terms'].items(): terms_sum[kk] = terms_sum.get(kk, 0.) + (m * v).sum()
        if stages:
            for name, value in info['stages'].items():
                av = value.abs(); mask = m[:, None]; limit = env.motor_limit if name == 'applied' else 100.
                s = stage_sums.setdefault(name, [torch.zeros((), device=device) for _ in range(4)])
                s[0] += (av * mask).sum(); s[1] = torch.maximum(s[1], (av * mask).max()); s[2] += ((av >= limit) * mask).sum(); s[3] += mask.sum() * av.shape[-1]
    real = vsum / cnt.clamp(min=1)[:, None]
    lin = torch.where(fell, torch.inf, (real[:, :2] - env.cases[:, :2]).norm(dim=-1)); yaw_e = torch.where(fell, torch.inf, (real[:, 2] - env.cases[:, 2]).abs())
    vr = (v2 / steps.clamp(min=1)).sqrt(); worst = torch.where(fell, 1e6 + vr, vr).argmax().item()
    fin = torch.isfinite(lin)
    per_case = [{'cmd': CASES[i], 'falls': int(fell.view(len(CASES), -1)[i].sum()), 'lin_err_med': lin.view(len(CASES), -1)[i].median().item()} for i in range(len(CASES))]
    out = {'n': N, 'seed': seed, 'success': (~fell).float().mean().item(), 'violation_rate': (tilt | joint).float().mean().item(),
           'tilt_violation_rate': tilt.float().mean().item(), 'joint_limit_violation_rate': joint.float().mean().item(),
           'v_rmse': tail(vr), 'peak_tau': tail(peak), 'sat_frac': tail(sat / steps.clamp(min=1)), 'act_step_max': tail(stepmax),
           'reward_terms': {k: (v / steps.sum().clamp(min=1)).item() for k, v in terms_sum.items()},
           'worst_episode': {'fell': bool(fell[worst]), 'v_rmse': vr[worst].item(), 'params': {k: v[worst].detach().cpu().tolist() for k, v in env.params.items()}},
           'falls': int(fell.sum()), 'episodes': N, 'median_lin_err': lin.median().item(), 'mean_lin_err_upright': lin[fin].mean().item() if fin.any() else math.nan,
           'median_yaw_err': yaw_e.median().item(), 'lin_err_p95': torch.quantile(torch.where(fin, lin, 1e3), .95).item(), 'per_case': per_case,
           'extra': {'falls': int(fell.sum()), 'episodes': N, 'median_lin_err': min(lin.median().item(), 1e3), 'median_yaw_err': min(yaw_e.median().item(), 1e3)}}
    if stages: out['action_stages'] = {k: {'mean_abs': (s[0] / s[3].clamp(min=1)).item(), 'max_abs': s[1].item(), 'sat_frac': (s[2] / s[3].clamp(min=1)).item()} for k, s in stage_sums.items()}
    return out


def eval_suite(ctrl, base, conds=None, n=8, seed=123, device='cuda', stages=True):
    return {c: evaluate(ctrl, base, CONDITIONS[c], n, seed, device, stages) for c in (conds or CONDITIONS)}
