"""TASK: planar wheeled inverted pendulum (toy stage). ONE FILE holds everything about this task:
config, DR sets, physics, action chain, observations, reward terms, eval conditions, eval ledger, expert hook.

Sections (grep for '# ==='): CONFIG | DOMAIN RANDOMIZATION | ENV (physics, action chain, obs, reward) | EVAL | EXPERT | VIEW (MJCF, scripted scenarios).

Adding a reward term  -> Rew field + one line in WheeledPendulum._reward.            (this file only)
Adding a DR parameter -> DR field + one line in DRS + use self.par[name]. (this file only)
Adding an obs term    -> WheeledPendulum._frame and frame_dim.                       (this file only)
Env contract used by algorithms: num_envs, obs_dim, priv_dim, act_dim=1, device, reset()->{obs,priv}, step(a)->(od, rew, done, info),
expert_state(measured), detach(), obs(). A MuJoCo-Warp/mjlab task file implements the same contract (see docs/design.md, section 7).
"""
import copy
from dataclasses import dataclass, field
from typing import Optional

import torch

from common import StageLog, apply_overrides, tail


# =============================================================== CONFIG
@dataclass
class Sim:
    dt: float = 0.005; decimation: int = 4; episode_s: float = 10.0
    M: float = 10.0; l: float = 0.4; Ib: float = 0.4; mw: float = 1.0; r: float = 0.1; Iw: float = 0.005
    b_x: float = 0.5; b_j: float = 0.05; g: float = 9.81; fall_angle: float = 0.8

@dataclass
class Act:                      # the action chain: request -> clip -> rate limit -> latency -> torque-speed envelope -> applied
    tau_max: float = 8.0
    rate_limit: float = 2.0     # max |delta| of the normalized command per control step; 2.0 = off (parity with the internal prototype)
    w_free: float = 0.0         # envelope: torque limit falls linearly to 0 at this wheel speed (rad/s); 0 = off

@dataclass
class Rew:                      # weights only; terms are defined in WheeledPendulum._reward
    vel: float = 1.0; pos: float = 0.5; tilt: float = 0.3; thd: float = 0.005; act: float = 0.05; dact: float = 0.1; fall: float = 10.0

@dataclass
class Cmd:
    v_max: float = 1.0; zero_prob: float = 0.2; resample_s: tuple = (2.0, 4.0)

@dataclass
class Push:
    on: bool = False; force: tuple = (0.0, 60.0); interval_s: tuple = (1.5, 3.0); dur_s: float = 0.2

@dataclass
class Init:
    theta: float = 0.1; thetadot: float = 0.3; xdot: float = 0.3

@dataclass
class Obs:
    hist: int = 3; noise_scale: float = 1.0; xerr_clip: float = 0.5

@dataclass
class Fix:                      # eval-time pins; None = sampled by the DR set
    mass: Optional[float] = None; com: Optional[float] = None; motor: Optional[float] = None
    fric: Optional[float] = None; latency: Optional[int] = None

@dataclass
class Cfg:
    sim: Sim = field(default_factory=Sim); act: Act = field(default_factory=Act); rew: Rew = field(default_factory=Rew)
    cmd: Cmd = field(default_factory=Cmd); push: Push = field(default_factory=Push); init: Init = field(default_factory=Init)
    obs: Obs = field(default_factory=Obs); fix: Fix = field(default_factory=Fix)
    dr: str = "none"            # name in DRS
    num_envs: int = 4096
    seed: int = 0

def train_cfg():
    c = Cfg(); c.dr = "train"; c.push.on = True
    return c

# =============================================================== DOMAIN RANDOMIZATION
@dataclass
class DR:                       # named per-episode state, each separately sampled; ranges are hypotheses, report tails
    mass: tuple = (1.0, 1.0); com: tuple = (1.0, 1.0); motor: tuple = (1.0, 1.0); fric: tuple = (1.0, 1.0); latency: tuple = (0, 0)

DRS = {
    "none": DR(),
    "train": DR(mass=(0.7, 1.4), com=(0.8, 1.25), motor=(0.7, 1.15), fric=(0.5, 2.0), latency=(0, 2)),
    # held-out combination: never trained on, scores the result (shifted, partly beyond train ranges). Toy values, not calibrated.
    "holdout": DR(mass=(1.2, 1.7), com=(0.7, 1.4), motor=(0.6, 1.0), fric=(1.5, 2.5), latency=(1, 3)),
}
PAR_NAMES = ("mass", "com", "motor", "fric")
NOISE_STD = torch.tensor([0.02, 0.01, 0.05, 0.05]); OBS_SCALE = torch.tensor([2.0, 2.0, 1.0, 0.3, 1.0, 1.0]); MAX_LAT = 4

# =============================================================== ENV
class WheeledPendulum:
    def __init__(self, cfg: Cfg, device="cuda"):
        self.cfg = c = cfg; self.device = dev = torch.device(device); self.num_envs = N = c.num_envs
        self.gen = torch.Generator(device=dev); self.gen.manual_seed(c.seed)
        self.frame_dim = 6; self.obs_dim = self.frame_dim * c.obs.hist; self.priv_dim = self.obs_dim + 4 + len(PAR_NAMES) + 1 + 1;   # true err, DR params, latency, push force self.act_dim = 1
        self.ctrl_dt = c.sim.dt * c.sim.decimation; self.max_steps = int(round(c.sim.episode_s / self.ctrl_dt))
        self.noise_std = NOISE_STD.to(dev) * c.obs.noise_scale; self.obs_scale = OBS_SCALE.to(dev)
        z = lambda *s: torch.zeros(*s, device=dev)
        self.s = z(N, 4); self.x_ref = z(N); self.v_ref = z(N); self.cmd_timer = z(N)
        self.push_timer = z(N); self.push_next = z(N); self.F = z(N); self.abuf = z(N, MAX_LAT + 1); self.prev_a = z(N); self.t = z(N)
        self.hist = z(N, c.obs.hist, 6); self.meas = z(N, 4)
        self.par = {k: torch.ones(N, device=dev) for k in PAR_NAMES}
        self.lat = torch.zeros(N, dtype=torch.long, device=dev); self.all = torch.ones(N, dtype=torch.bool, device=dev)

    def _u(self, lo, hi):
        return lo + (hi - lo) * torch.rand(self.num_envs, device=self.device, generator=self.gen)

    def _n(self, *shape):
        return torch.randn(*shape, device=self.device, generator=self.gen)

    def _fresh(self):
        c, dr, N = self.cfg, DRS[self.cfg.dr], self.num_envs
        par = {k: (torch.full((N,), float(getattr(c.fix, k)), device=self.device) if getattr(c.fix, k) is not None else self._u(*getattr(dr, k))) for k in PAR_NAMES}
        if c.fix.latency is not None: lat = torch.full((N,), int(c.fix.latency), dtype=torch.long, device=self.device)
        else: lat = (dr.latency[0] + self._u(0, 1) * (dr.latency[1] - dr.latency[0] + 1)).floor().long().clamp(max=dr.latency[1])
        i = c.init
        s = torch.stack([torch.zeros(N, device=self.device), self._u(-i.theta, i.theta), self._u(-i.xdot, i.xdot), self._u(-i.thetadot, i.thetadot)], -1)
        v = self._u(-c.cmd.v_max, c.cmd.v_max)
        v = torch.where(self._u(0, 1) < c.cmd.zero_prob, torch.zeros_like(v), v)
        return par, lat, s, v, self._u(*c.cmd.resample_s)

    def _apply_reset(self, m):
        par, lat, s, v, ct = self._fresh(); m1 = m[:, None]; zero = torch.zeros_like(self.x_ref)
        self.par = {k: torch.where(m, par[k], self.par[k]) for k in PAR_NAMES}; self.lat = torch.where(m, lat, self.lat)
        self.s = torch.where(m1, s, self.s); self.v_ref = torch.where(m, v, self.v_ref); self.cmd_timer = torch.where(m, ct, self.cmd_timer)
        for k in ("x_ref", "prev_a", "t", "F", "push_timer"): setattr(self, k, torch.where(m, zero, getattr(self, k)))
        self.push_next = torch.where(m, self._u(*self.cfg.push.interval_s), self.push_next)
        self.abuf = torch.where(m1, torch.zeros_like(self.abuf), self.abuf)
        self.meas = torch.where(m1, self.true_err() + self.noise_std * self._n(self.num_envs, 4), self.meas)
        f = torch.cat([self.meas, self.v_ref[:, None], self.prev_a[:, None]], -1)
        self.hist = torch.where(m[:, None, None], f[:, None, :].expand_as(self.hist), self.hist)

    def reset(self):
        self._apply_reset(self.all)
        return self.obs()

    def true_err(self):
        x, th, xd, thd = self.s.unbind(-1)
        return torch.stack([torch.clamp(x - self.x_ref, -self.cfg.obs.xerr_clip, self.cfg.obs.xerr_clip), th, xd - self.v_ref, thd], -1)

    def _frame(self):          # one noisy, deployable measurement frame: [x_err, th, xd_err, thd, v_ref, prev_cmd]
        self.meas = self.true_err() + self.noise_std * self._n(self.num_envs, 4)
        return torch.cat([self.meas, self.v_ref[:, None], self.prev_a[:, None]], -1)

    def expert_state(self, measured: bool):
        return self.meas if measured else self.true_err()

    def obs(self):
        o = (self.hist * self.obs_scale).reshape(self.num_envs, -1)
        params = torch.cat([torch.stack([self.par[k] - 1 for k in PAR_NAMES], -1), (self.lat.float() / 2)[:, None]], -1)
        return {"obs": o, "priv": torch.cat([o, self.true_err() * self.obs_scale[:4], params, (self.F / 60.0)[:, None]], -1)}

    def detach(self):
        for k in ("s", "abuf", "prev_a", "hist", "meas"): setattr(self, k, getattr(self, k).detach())

    def _accel(self, s, tau, Fext):
        c = self.cfg.sim; x, th, xd, thd = s.unbind(-1); p = self.par
        M = c.M * p["mass"]; l = c.l * p["com"]; Ib = c.Ib * p["mass"] * p["com"] ** 2
        cth, sth = torch.cos(th), torch.sin(th)
        m11 = M + c.mw + c.Iw / c.r ** 2; m12 = M * l * cth; m22 = Ib + M * l * l
        tj = -c.b_j * (xd / c.r - thd)
        f1 = tau / c.r + M * l * sth * thd ** 2 - c.b_x * p["fric"] * xd + Fext + tj / c.r
        f2 = -tau + M * c.g * l * sth + Fext * l * cth - tj
        det = m11 * m22 - m12 ** 2
        return (m22 * f1 - m12 * f2) / det, (m11 * f2 - m12 * f1) / det

    def _reward(self, e, filt, fall):
        """Named reward terms (all (N,)). Component means are reported by eval; total = sum(weight * term)."""
        xe, th, ve, thd = e.unbind(-1)
        return {"vel": torch.exp(-ve ** 2 / 0.1), "pos": torch.exp(-xe ** 2 / 0.05), "tilt": torch.exp(-th ** 2 / 0.02),
                "thd": -thd ** 2, "act": -filt ** 2, "dact": -(filt - self.prev_a) ** 2, "fall": -fall.float()}

    def step(self, request, squash=False):
        """request: (N,) normalized policy request. squash=True: already in [-1,1], skip the clip (keeps gradients for APG)."""
        c = self.cfg; A = c.act
        request = request.reshape(-1)
        clipped = request if squash else torch.clamp(request, -1.0, 1.0)
        filt = clipped if A.rate_limit >= 2.0 else self.prev_a + torch.clamp(clipped - self.prev_a, -A.rate_limit, A.rate_limit)
        self.abuf = torch.cat([filt[:, None], self.abuf[:, :-1]], 1)
        delivered = torch.gather(self.abuf, 1, self.lat[:, None]).squeeze(1)
        tau = delivered * A.tau_max * self.par["motor"]
        if A.w_free > 0:
            lim = A.tau_max * self.par["motor"] * torch.clamp(1 - (self.s[:, 2] / c.sim.r).abs() / A.w_free, 0.0, 1.0)
            tau = torch.maximum(torch.minimum(tau, lim), -lim)
        if c.push.on:
            self.push_next = self.push_next - self.ctrl_dt; start = self.push_next <= 0
            sign = torch.where(self._u(0, 1) < 0.5, -1.0, 1.0)
            self.F = torch.where(start, self._u(*c.push.force) * sign, self.F)
            self.push_timer = torch.where(start, torch.full_like(self.push_timer, c.push.dur_s), self.push_timer)
            self.push_next = torch.where(start, self._u(*c.push.interval_s), self.push_next)
        s = self.s
        for _ in range(c.sim.decimation):
            xdd, thdd = self._accel(s, tau, self.F)
            xd = s[:, 2] + c.sim.dt * xdd; thd = s[:, 3] + c.sim.dt * thdd
            s = torch.stack([s[:, 0] + c.sim.dt * xd, s[:, 1] + c.sim.dt * thd, xd, thd], -1)
        self.s = s
        if c.push.on:
            self.push_timer = self.push_timer - self.ctrl_dt
            self.F = torch.where(self.push_timer > 0, self.F, torch.zeros_like(self.F))
        self.x_ref = self.x_ref + self.v_ref * self.ctrl_dt
        self.cmd_timer = self.cmd_timer - self.ctrl_dt
        v = self._u(-c.cmd.v_max, c.cmd.v_max); v = torch.where(self._u(0, 1) < c.cmd.zero_prob, torch.zeros_like(v), v)
        rs = self.cmd_timer <= 0
        self.v_ref = torch.where(rs, v, self.v_ref); self.cmd_timer = torch.where(rs, self._u(*c.cmd.resample_s), self.cmd_timer)
        self.t = self.t + 1
        e = self.true_err(); th = e[:, 1]
        fall = th.abs() > c.sim.fall_angle; timeout = self.t >= self.max_steps
        terms = self._reward(e, filt, fall)
        W = c.rew
        dense = sum(getattr(W, k) * terms[k] for k in terms if k != "fall")
        rew = dense + W.fall * terms["fall"]
        info = {"fall": fall, "timeout": timeout & ~fall, "v_err": e[:, 2], "tau": tau, "terms": terms, "rew_dense": dense,
                "fall_soft": torch.sigmoid((th.abs() - c.sim.fall_angle) / 0.05),     # smooth surrogate for APG straight-through
                "quad_cost": (e ** 2 * torch.tensor([5.0, 10.0, 2.0, 0.5], device=self.device)).sum(-1) + 0.5 * filt ** 2,
                "stages": {"request": request, "clipped": clipped, "filtered": filt, "delivered": delivered, "applied": tau / (A.tau_max)},
                "dcmd": (filt - self.prev_a).abs()}
        self.prev_a = filt
        done = fall | timeout
        self.hist = torch.cat([self._frame()[:, None, :], self.hist[:, :-1]], 1)
        self._apply_reset(done)
        return self.obs(), rew, done, info

def make_env(cfg, device):
    return WheeledPendulum(cfg, device)

# =============================================================== EVAL
CONDITIONS = {
    "nominal": {},
    "param_shift": {"fix.mass": 1.5, "fix.com": 1.2, "fix.motor": 0.7, "fix.fric": 2.0},
    "latency_40ms": {"fix.latency": 2, "obs.noise_scale": 2.0},
    "pushes_40_80N": {"push.on": True, "push.force": (40.0, 80.0)},
    "ood_init": {"init.theta": 0.5, "init.thetadot": 2.0, "init.xdot": 1.0},
    "train_dist": {"dr": "train", "push.on": True},
    "holdout_dr": {"dr": "holdout", "push.on": True},
    "torque_speed": {"act.w_free": 25.0},
}
PARITY = {"cond": {"obs.noise_scale": 0.0, "cmd.v_max": 0.0, "cmd.zero_prob": 1.0, "init.theta": 0.0, "init.thetadot": 0.0, "init.xdot": 0.0},
          "steps": 150, "vref": 0.5, "vref_k": 20, "F": 60.0, "F_k": [50, 60]}      # torch reference trace for the browser-sim parity check (rl.py export)
ERR_KEY = "v_rmse"      # ledger metric rl.py reports as the err tail
V_RMSE_LIMIT = 0.6      # m/s; falling or exceeding this tracking RMSE = violation. Hypothesis: ~ the LQR expert's nominal p95 (0.56), so "violation" means worse than the expert tail

def condition_cfg(base: Cfg, cond: dict, n: int, seed: int):
    c = copy.deepcopy(base); c.dr = "none"; c.push = Push(); c.fix = Fix(); c.init = Init(); c.num_envs = n; c.seed = seed
    return apply_overrides(c, cond)

@torch.no_grad()
def evaluate(ctrl, base: Cfg, cond: dict, n=2048, seed=123, device="cuda", stages=True):
    """Episode ledger for one condition. ctrl(od, env) -> (N,) request. Same seed => every controller sees the same episodes."""
    env = WheeledPendulum(condition_cfg(base, cond, n, seed), device); od = env.reset(); par0 = {k: v.clone() for k, v in env.par.items()}; lat0 = env.lat.clone()
    alive = torch.ones(n, dtype=torch.bool, device=env.device); fell = torch.zeros_like(alive); z = lambda: torch.zeros(n, device=env.device)
    cost, v2, tau_abs, steps, peak, sat, dmax = z(), z(), z(), z(), z(), z(), z()
    terms_sum = {}; sl = StageLog()
    for _ in range(env.max_steps):
        od, r, d, info = env.step(ctrl(od, env)); m = alive.float(); a = info["stages"]["filtered"]
        cost += m * info["quad_cost"]; v2 += m * info["v_err"] ** 2; tau_abs += m * info["tau"].abs(); steps += m
        peak = torch.maximum(peak, alive * info["tau"].abs()); sat += m * (a.abs() >= 0.999); dmax = torch.maximum(dmax, alive * info["dcmd"])
        for k, v in info["terms"].items(): terms_sum[k] = terms_sum.get(k, 0.0) + (m * v).sum()
        if stages:
            for k, v in info["stages"].items(): sl.add(k, v, alive)
        fell |= alive & info["fall"]; alive &= ~d
    ok = ~fell; vr = (v2 / steps).sqrt(); viol = fell | (vr > V_RMSE_LIMIT); w = int(torch.where(fell, torch.full_like(vr, 1e9), vr).argmax())
    led = {"n": n, "success": ok.float().mean().item(), "violation_rate": viol.float().mean().item(),
           "v_rmse": tail(vr, ok), "peak_tau": tail(peak, ok), "sat_frac": tail(sat / steps, ok), "act_step_max": tail(dmax, ok),
           "cost": tail(cost / steps, ok), "tau_abs": tail(tau_abs / steps, ok),
           "reward_terms": {k: (v / steps.sum().clamp(min=1)).item() for k, v in terms_sum.items()},
           "worst_episode": {"fell": bool(fell[w]), "v_rmse": vr[w].item(), "params": {**{k: par0[k][w].item() for k in PAR_NAMES}, "latency": int(lat0[w])}}}
    if stages: led["stages"] = sl.summary()
    return led

def eval_suite(ctrl, base, conds=None, n=2048, seed=123, device="cuda", stages=True):
    return {k: evaluate(ctrl, base, CONDITIONS[k], n, seed, device, stages) for k in (conds or CONDITIONS)}

# =============================================================== EXPERT
def make_expert(cfg, device):
    from expert_lqr import LQRExpert
    return LQRExpert(cfg, device)

# =============================================================== VIEW (MJCF for rendering / web viewer, scripted scenarios for videos)
def mjcf(cfg: Cfg) -> str:
    """MuJoCo model of the same wheeled pendulum. DOFs x (slider) and pitch (hinge) match WheeledPendulum._accel: wheel inertia as slider armature Iw/r^2,
    motor torque and joint friction on a fixed tendon (x/r - pitch). The 'wheel' hinge is visual only (set to x/r when replaying).
    Videos replay the torch states kinematically (physics source of truth = this file's WheeledPendulum); the MJCF dynamics are a parity target for stage 3."""
    s, a = cfg.sim, cfg.act
    return f"""<mujoco model="flatrl_wip">
  <option timestep="{s.dt}" gravity="0 0 {-s.g}"><flag contact="disable"/></option>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient=".35 .35 .35" diffuse=".6 .6 .6"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".86 .88 .91" rgb2=".72 .75 .80" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance=".05"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".95 .97 1" rgb2=".78 .84 .92" width="512" height="512"/>
  </asset>
  <worldbody>
    <light pos="0 -2 4" dir="0 .4 -1" diffuse=".7 .7 .7"/>
    <geom name="floor" type="plane" size="0 0 .05" material="grid" contype="0" conaffinity="0"/>
    <body name="target" mocap="true" pos="0 0 0">
      <geom type="cylinder" fromto="0 0.25 0 0 0.25 0.9" size=".008" rgba=".1 .6 .25 .9" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.06 0.25 0.85" size=".06 .005 .04" rgba=".1 .6 .25 .9" contype="0" conaffinity="0"/>
    </body>
    <body name="base" pos="0 0 {s.r}">
      <joint name="x" type="slide" axis="1 0 0" damping="{s.b_x}" armature="{s.Iw / s.r ** 2}"/>
      <inertial pos="0 0 0" mass="{s.mw}" diaginertia="1e-3 1e-3 1e-3"/>
      <camera name="side" pos="0 -2.4 0.45" xyaxes="1 0 0 0 0.1 1" mode="trackcom"/>
      <body name="wheel">
        <joint name="wheel" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="1e-4" diaginertia="1e-6 1e-6 1e-6"/>
        <geom type="cylinder" fromto="0 -.04 0 0 .04 0" size="{s.r}" rgba=".15 .15 .17 1" contype="0" conaffinity="0"/>
        <geom type="box" size="{0.9 * s.r} .042 .008" rgba=".9 .55 .1 1" contype="0" conaffinity="0"/>
        <geom type="box" size=".008 .042 {0.9 * s.r}" rgba=".9 .55 .1 1" contype="0" conaffinity="0"/>
      </body>
      <body name="body">
        <joint name="pitch" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 {s.l}" mass="{s.M}" diaginertia="{s.Ib} {s.Ib} {s.Ib}"/>
        <geom type="capsule" fromto="0 -.07 0 0 -.07 {2 * s.l}" size=".022" rgba=".25 .45 .85 1" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="0 .07 0 0 .07 {2 * s.l}" size=".022" rgba=".25 .45 .85 1" contype="0" conaffinity="0"/>
        <geom type="box" pos="0 0 {2 * s.l}" size=".07 .1 .05" rgba=".2 .38 .75 1" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="0 0 {s.l}" size=".05" rgba=".95 .3 .25 1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <tendon><fixed name="drive" damping="{s.b_j}"><joint joint="x" coef="{1 / s.r}"/><joint joint="pitch" coef="-1"/></fixed></tendon>
  <actuator><motor name="wheel_motor" tendon="drive" ctrlrange="{-a.tau_max} {a.tau_max}" ctrllimited="true"/></actuator>
</mujoco>"""


def qpos(env: "WheeledPendulum", i=0):
    """MJCF qpos (x, wheel, pitch) and target x for env i."""
    x, th = env.s[i, 0].item(), env.s[i, 1].item()
    return [x, x / env.cfg.sim.r, th], env.x_ref[i].item()


# Scripted scenarios: identical perturbation sequence for every controller (expert vs policy side by side). Times in s, forces in N at the COM.
SCENARIOS = {
    "push_latency": {"cond": {"fix.latency": 2, "obs.noise_scale": 2.0}, "episode_s": 12.0,
                     "v_ref": [(0.0, 0.0), (1.0, 0.8), (4.0, -0.6), (7.0, 0.0)], "push": [(2.5, 50.0, 0.2), (5.5, -60.0, 0.2), (8.5, 70.0, 0.2), (10.5, -80.0, 0.2)]},
    "push_shift": {"cond": {"fix.mass": 1.5, "fix.com": 1.2, "fix.motor": 0.7, "fix.fric": 2.0}, "episode_s": 12.0,
                   "v_ref": [(0.0, 0.0), (1.0, 0.8), (4.0, -0.6), (7.0, 0.0)], "push": [(2.5, 50.0, 0.2), (5.5, -60.0, 0.2), (8.5, 70.0, 0.2), (10.5, -80.0, 0.2)]},
    "nominal": {"cond": {}, "episode_s": 10.0, "v_ref": [(0.0, 0.0), (1.0, 1.0), (4.0, -1.0), (7.0, 0.0)], "push": []},
}


def scenario_env(base: Cfg, name: str, device, seed=7):
    sc = SCENARIOS[name]; c = condition_cfg(base, {**sc["cond"], "init.theta": 0.0, "init.thetadot": 0.0, "init.xdot": 0.0}, 1, seed)
    c.sim.episode_s = sc["episode_s"]; return WheeledPendulum(c, device)


def script(env: "WheeledPendulum", t: float, name: str):
    """Call before env.step at time t: pins the velocity command and the external push to the scenario's schedule."""
    sc = SCENARIOS[name]; v = [v for (t0, v) in sc["v_ref"] if t >= t0 - 1e-9][-1]
    f = sum(F for (t0, F, d) in sc["push"] if t0 <= t < t0 + d)
    env.v_ref.fill_(v); env.cmd_timer.fill_(1e9); env.F.fill_(f)
    return {"v_ref": v, "push": f}
