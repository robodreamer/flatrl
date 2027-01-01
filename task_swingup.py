"""TASK: wheeled pendulum SWING-UP (harder toy, v0.2). ONE FILE holds everything about this task (a copy of task_wheeled_pendulum.py, not a subclass).

Same plant equations as the balance task, but a light body that starts HANGING (theta ~ pi), a weak motor (direct motor torque < gravity torque,
so the body cannot be lifted directly and must be pumped), a finite track (|x| > track = crash), no fall termination (the body may rotate freely),
and a sparse, terminal-heavy reward: +1 per step only while upright, a bonus at timeout if upright, a crash penalty, a small action cost.
Success = no crash and upright for the final hold_s seconds. The expert (expert_swingup.py) is energy pumping + an LQR catch near upright.
Why harder: the reward is sparse (random exploration rarely reaches upright), the expert is a nonlinear switch (distillation can matter),
and latency/parameter shift break the catch. Policy gradients through the sparse reward are zero, so APG trains on the smooth surrogate
info["rew_dense"] (0.5 (1 + cos theta) exp(-x^2) - action cost) and is scored on the same sparse success as every other controller.

Sections (grep for '# ==='): CONFIG | DOMAIN RANDOMIZATION | ENV | EVAL | EXPERT | VIEW. Env contract identical to task_wheeled_pendulum.py.
"""
import copy
import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from actuator_realism import ActuatorRealism, ActuatorRealismCfg
from common import StageLog, apply_overrides, tail
from supervisor import SupervisedController, SupervisorCfg, supervise_residual


# =============================================================== CONFIG
@dataclass
class Sim:
    dt: float = 0.005; decimation: int = 4; episode_s: float = 10.0
    M: float = 1.0; l: float = 0.3; Ib: float = 0.01; mw: float = 1.0; r: float = 0.1; Iw: float = 0.005
    b_x: float = 0.5; b_j: float = 0.002; g: float = 9.81; fall_angle: float = 1e9      # no fall termination (kept for the shared MJCF/render code)
    track: float = 2.0; up_angle: float = 0.25; up_rate: float = 2.0; hold_s: float = 2.0

@dataclass
class Act:
    tau_max: float = 2.2        # direct torque 2.2 Nm < gravity torque M g l = 2.94 Nm: the body must be pumped up
    rate_limit: float = 2.0
    w_free: float = 0.0

@dataclass
class Rew:                      # weights only; terms in SwingUp._reward
    up: float = 1.0; final: float = 50.0; act: float = 0.01; crash: float = 20.0

@dataclass
class Cmd:                      # station keeping at x = 0 (kept for the shared contract; v_ref stays 0)
    v_max: float = 0.0; zero_prob: float = 1.0; resample_s: tuple = (100.0, 100.0)

@dataclass
class Push:
    on: bool = False; force: tuple = (0.0, 4.0); interval_s: tuple = (1.5, 3.0); dur_s: float = 0.2

@dataclass
class Init:
    theta0: float = math.pi; theta: float = 0.3; thetadot: float = 0.5; x: float = 0.2

@dataclass
class Obs:
    hist: int = 3; noise_scale: float = 1.0; xerr_clip: float = 2.5

@dataclass
class Fix:
    mass: Optional[float] = None; com: Optional[float] = None; motor: Optional[float] = None
    fric: Optional[float] = None; latency: Optional[int] = None

@dataclass
class Cfg:
    sim: Sim = field(default_factory=Sim); act: Act = field(default_factory=Act); rew: Rew = field(default_factory=Rew)
    cmd: Cmd = field(default_factory=Cmd); push: Push = field(default_factory=Push); init: Init = field(default_factory=Init)
    obs: Obs = field(default_factory=Obs); fix: Fix = field(default_factory=Fix)
    dr: str = "none"
    num_envs: int = 4096
    seed: int = 0
    supervisor: SupervisorCfg = field(default_factory=SupervisorCfg)
    realism: ActuatorRealismCfg = field(default_factory=ActuatorRealismCfg)

def train_cfg():
    c = Cfg(); c.dr = "train"; c.push.on = True
    return c

# =============================================================== DOMAIN RANDOMIZATION
@dataclass
class DR:
    mass: tuple = (1.0, 1.0); com: tuple = (1.0, 1.0); motor: tuple = (1.0, 1.0); fric: tuple = (1.0, 1.0); latency: tuple = (0, 0)

DRS = {
    "none": DR(),
    "train": DR(mass=(0.8, 1.25), com=(0.9, 1.1), motor=(0.8, 1.1), fric=(0.5, 2.0), latency=(0, 2)),
    "holdout": DR(mass=(1.15, 1.4), com=(0.85, 1.15), motor=(0.7, 0.9), fric=(1.5, 2.5), latency=(1, 3)),     # toy values, not calibrated
}
PAR_NAMES = ("mass", "com", "motor", "fric")
NOISE_STD = torch.tensor([0.01, 0.01, 0.05, 0.05]); OBS_SCALE = torch.tensor([0.5, 1.0, 1.0, 0.5, 0.2, 1.0]); PRIV_SCALE = torch.tensor([0.5, 1.0, 0.5, 0.2]); MAX_LAT = 4
ERR_KEY = "t_up"        # ledger metric used as the 'err' tail by rl.py: time to first upright (s); never-upright episodes count as episode_s


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))

# =============================================================== ENV
class SwingUp:
    def __init__(self, cfg: Cfg, device="cuda"):
        self.cfg = c = cfg; self.device = dev = torch.device(device); self.num_envs = N = c.num_envs
        self.gen = torch.Generator(device=dev); self.gen.manual_seed(c.seed)
        self.frame_dim = 6; self.obs_dim = self.frame_dim * c.obs.hist; self.priv_dim = self.obs_dim + 4 + len(PAR_NAMES) + 1 + 1; self.act_dim = 1
        self.ctrl_dt = c.sim.dt * c.sim.decimation; self.max_steps = int(round(c.sim.episode_s / self.ctrl_dt))
        self.noise_std = NOISE_STD.to(dev) * c.obs.noise_scale; self.obs_scale = OBS_SCALE.to(dev); self.priv_scale = PRIV_SCALE.to(dev)
        z = lambda *s: torch.zeros(*s, device=dev)
        self.s = z(N, 4); self.x_ref = z(N); self.v_ref = z(N); self.cmd_timer = z(N)
        self.push_timer = z(N); self.push_next = z(N); self.F = z(N); self.abuf = z(N, MAX_LAT + 1); self.prev_a = z(N); self.t = z(N)
        self.hist = z(N, c.obs.hist, 6); self.meas = z(N, 4)
        self.par = {k: torch.ones(N, device=dev) for k in PAR_NAMES}
        self.lat = torch.zeros(N, dtype=torch.long, device=dev); self.all = torch.ones(N, dtype=torch.bool, device=dev)

        if c.supervisor.enabled:
            self.peak_cos = torch.full_like(self.t, -1.)
            self.ever_upright_enough = torch.zeros_like(self.all)

        if c.realism.enabled:
            self.realism_tau_max = torch.full((N, 1), c.act.tau_max, device=dev)
            gen = torch.Generator(device=dev).manual_seed(c.seed + 1)
            self.realism = ActuatorRealism(c.realism, N, 1, self.ctrl_dt, dev, gen, self.realism_tau_max)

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
        s = torch.stack([self._u(-i.x, i.x), i.theta0 + self._u(-i.theta, i.theta), torch.zeros(N, device=self.device), self._u(-i.thetadot, i.thetadot)], -1)
        return par, lat, s

    def _apply_reset(self, m):
        par, lat, s = self._fresh(); m1 = m[:, None]; zero = torch.zeros_like(self.x_ref)
        self.par = {k: torch.where(m, par[k], self.par[k]) for k in PAR_NAMES}; self.lat = torch.where(m, lat, self.lat)
        self.s = torch.where(m1, s, self.s)
        if self.cfg.supervisor.enabled:
            self.peak_cos.masked_fill_(m, -1.)
            self.ever_upright_enough.masked_fill_(m, False)
        for k in ("x_ref", "v_ref", "prev_a", "t", "F", "push_timer"): setattr(self, k, torch.where(m, zero, getattr(self, k)))
        self.push_next = torch.where(m, self._u(*self.cfg.push.interval_s), self.push_next)
        self.abuf = torch.where(m1, torch.zeros_like(self.abuf), self.abuf)
        self.meas = torch.where(m1, self.true_err() + self.noise_std * self._n(self.num_envs, 4), self.meas)
        if self.cfg.realism.enabled:
            self.realism_tau_max.copy_((self.cfg.act.tau_max * self.par["motor"])[:, None])
            self.realism.reset(m)
            self.realism.prime_sensor(self.meas, m)
        f = self._frame_from_meas()
        self.hist = torch.where(m[:, None, None], f[:, None, :].expand_as(self.hist), self.hist)

    def reset(self):
        self._apply_reset(self.all)
        return self.obs()

    def true_err(self):
        x, th, xd, thd = self.s.unbind(-1)
        return torch.stack([torch.clamp(x - self.x_ref, -self.cfg.obs.xerr_clip, self.cfg.obs.xerr_clip), wrap(th), xd - self.v_ref, thd], -1)

    def _frame_from_meas(self):     # [x_err, sin th, cos th, xd, thd, prev_cmd]: angle as sin/cos so the full circle is continuous
        m = self.meas
        return torch.stack([m[:, 0], torch.sin(m[:, 1]), torch.cos(m[:, 1]), m[:, 2], m[:, 3], self.prev_a], -1)

    def _frame(self):
        self.meas = self.true_err() + self.noise_std * self._n(self.num_envs, 4)
        if self.cfg.realism.enabled:
            self.meas = self.realism.delay_sensor(self.meas)
        return self._frame_from_meas()

    @torch.no_grad()
    def supervisor_risk(self):
        x, theta, xd, thd = self.s.unbind(-1)
        boundary_risk = torch.maximum(x.abs() / 1.55, xd.abs() / 5.5)
        if not self.cfg.supervisor.enabled:
            return boundary_risk
        self.peak_cos.copy_(torch.maximum(self.peak_cos, theta.cos()))
        not_upright = (wrap(theta).abs() > .35) | (thd.abs() > 2.5)
        self.ever_upright_enough |= ~not_upright
        stalled = (self.t * self.ctrl_dt >= 4.5) & ~self.ever_upright_enough & (self.peak_cos <= -.5)
        return torch.maximum(boundary_risk, stalled.float())

    def expert_state(self, measured: bool):
        return self.meas if measured else self.true_err()

    def obs(self):
        o = (self.hist * self.obs_scale).reshape(self.num_envs, -1)
        params = torch.cat([torch.stack([self.par[k] - 1 for k in PAR_NAMES], -1), (self.lat.float() / 2)[:, None]], -1)
        return {"obs": o, "priv": torch.cat([o, self.true_err() * self.priv_scale, params, (self.F / 5.0)[:, None]], -1)}

    def detach(self):
        for k in ("s", "abuf", "prev_a", "hist", "meas"): setattr(self, k, getattr(self, k).detach())

        if self.cfg.realism.enabled:
            self.realism.detach()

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

    def upright(self, e):
        return (torch.cos(e[:, 1]) > math.cos(self.cfg.sim.up_angle)) & (e[:, 3].abs() < self.cfg.sim.up_rate)

    def _reward(self, e, filt, crash, timeout):
        up = self.upright(e)
        return {"up": up.float(), "final": (up & timeout).float(), "act": -filt ** 2, "crash": -crash.float()}

    def step(self, request, squash=False):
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
        if c.realism.enabled:
            pre_realism = tau / A.tau_max
            delayed_tau = self.realism.delay_action(tau)
            peak_tau = torch.zeros_like(tau)
        for _ in range(c.sim.decimation):
            if c.realism.enabled:
                x, th, xd, thd = s.unbind(-1)
                tau, _ = self.realism.apply_torque(delayed_tau, x / c.sim.r - th, xd / c.sim.r - thd, dt=c.sim.dt)
                peak_tau = torch.maximum(peak_tau, tau.abs())
            xdd, thdd = self._accel(s, tau, self.F)
            xd = s[:, 2] + c.sim.dt * xdd; thd = s[:, 3] + c.sim.dt * thdd
            s = torch.stack([s[:, 0] + c.sim.dt * xd, s[:, 1] + c.sim.dt * thd, xd, thd], -1)
        self.s = s
        if c.push.on:
            self.push_timer = self.push_timer - self.ctrl_dt
            self.F = torch.where(self.push_timer > 0, self.F, torch.zeros_like(self.F))
        self.t = self.t + 1
        e = self.true_err(); x = s[:, 0]
        crash = x.abs() > c.sim.track; timeout = (self.t >= self.max_steps) & ~crash
        terms = self._reward(e, filt, crash, timeout); W = c.rew
        rew = sum(getattr(W, k) * terms[k] for k in terms)
        smooth = 0.5 * (1 + torch.cos(s[:, 1])) * torch.exp(-x ** 2) - W.act * filt ** 2           # differentiable surrogate for APG only
        info = {"fall": crash, "timeout": timeout, "v_err": e[:, 2], "tau": tau, "terms": terms, "rew_dense": smooth, "up": self.upright(e),
                "fall_soft": torch.sigmoid((x.abs() - c.sim.track) / 0.05), "x": x,
                "stages": {"request": request, "clipped": clipped, "filtered": filt, "delivered": delivered, "applied": tau / A.tau_max},
                "dcmd": (filt - self.prev_a).abs()}
        if c.realism.enabled:
            info["stages"].update(applied=pre_realism, delivered=tau / A.tau_max)
            info["peak_tau"] = peak_tau
        self.prev_a = filt
        done = crash | timeout
        self.hist = torch.cat([self._frame()[:, None, :], self.hist[:, :-1]], 1)
        self._apply_reset(done)
        return self.obs(), rew, done, info

def make_env(cfg, device):
    return SwingUp(cfg, device)

# =============================================================== EVAL
CONDITIONS = {
    "nominal": {},
    "param_shift": {"fix.mass": 1.25, "fix.com": 1.1, "fix.motor": 0.8, "fix.fric": 2.0},
    "latency_40ms": {"fix.latency": 2, "obs.noise_scale": 2.0},
    "pushes_2_5N": {"push.on": True, "push.force": (2.0, 5.0)},
    "ood_init": {"init.theta": 1.5, "init.thetadot": 2.0, "init.x": 0.8},
    "train_dist": {"dr": "train", "push.on": True},
    "holdout_dr": {"dr": "holdout", "push.on": True},
}
PARITY = {"cond": {"obs.noise_scale": 0.0, "init.theta0": math.pi - 0.1, "init.theta": 0.0, "init.thetadot": 0.0, "init.x": 0.0},
          "steps": 150, "vref": 0.0, "vref_k": 0, "F": 3.0, "F_k": [50, 60]}       # torch reference trace for the browser-sim parity check (rl.py export)
X_SAFE = 1.5            # m; peak |x| beyond this (still inside the 2 m track) counts as a violation

def condition_cfg(base: Cfg, cond: dict, n: int, seed: int):
    c = copy.deepcopy(base); c.dr = "none"; c.push = Push(); c.fix = Fix(); c.init = Init(); c.num_envs = n; c.seed = seed
    return apply_overrides(c, cond)

@torch.no_grad()
def evaluate(ctrl, base: Cfg, cond: dict, n=2048, seed=123, device="cuda", stages=True):
    """Episode ledger for one condition (one full episode per env). Success = no crash and upright for the last hold_s seconds."""
    env = SwingUp(condition_cfg(base, cond, n, seed), device); od = env.reset(); par0 = {k: v.clone() for k, v in env.par.items()}; lat0 = env.lat.clone()
    ctrl = supervise_residual(ctrl, env, make_expert)
    supervised = isinstance(ctrl, SupervisedController)
    alive = torch.ones(n, dtype=torch.bool, device=env.device); crashed = torch.zeros_like(alive); z = lambda: torch.zeros(n, device=env.device)
    streak, t_up, xpk, steps, peak, sat, dmax = z(), torch.full((n,), float(env.cfg.sim.episode_s), device=env.device), z(), z(), z(), z(), z()
    terms_sum = {}; sl = StageLog(); hold = int(round(env.cfg.sim.hold_s / env.ctrl_dt))
    for k in range(env.max_steps):
        command = ctrl(od, env, alive=alive) if supervised else ctrl(od, env)
        od, r, d, info = env.step(command); m = alive.float(); a = info["stages"]["filtered"]
        up = info["up"] & alive
        streak = torch.where(up, streak + 1, torch.where(alive, torch.zeros_like(streak), streak))
        t_up = torch.where(up & (t_up >= env.cfg.sim.episode_s), torch.full_like(t_up, (k + 1) * env.ctrl_dt), t_up)
        xpk = torch.maximum(xpk, alive * info["x"].abs()); steps += m
        peak = torch.maximum(peak, alive * info.get("peak_tau", info["tau"].abs())); sat += m * (a.abs() >= 0.999); dmax = torch.maximum(dmax, alive * info["dcmd"])
        for kk, v in info["terms"].items(): terms_sum[kk] = terms_sum.get(kk, 0.0) + (m * v).sum()
        if stages:
            for kk, v in info["stages"].items(): sl.add(kk, v, alive)
            for kk, v in (ctrl.residual_stages.items() if supervised else ()):
                sl.add(kk, v.reshape(n), alive, getattr(ctrl, "residual_bound", 0.) or .999)
        crashed |= alive & info["fall"]; alive &= ~d
    ok = ~crashed & (streak >= hold); viol = ~ok | (xpk > X_SAFE)
    w = int(torch.where(ok, torch.zeros_like(t_up), 1e3 + t_up).argmax())
    led = {"n": n, "success": ok.float().mean().item(), "violation_rate": viol.float().mean().item(), "crash_rate": crashed.float().mean().item(),
           "t_up": tail(t_up), "x_peak": tail(xpk), "peak_tau": tail(peak), "sat_frac": tail(sat / steps), "act_step_max": tail(dmax),
           "reward_terms": {k: (v / steps.sum().clamp(min=1)).item() for k, v in terms_sum.items()},
           "worst_episode": {"fell": bool(crashed[w]), "success": bool(ok[w]), "t_up": t_up[w].item(), "x_peak": xpk[w].item(),
                             "params": {**{k: par0[k][w].item() for k in PAR_NAMES}, "latency": int(lat0[w])}}}
    if stages: led["stages"] = sl.summary()
    if supervised: led["supervisor"] = ctrl.summary()
    return led

def eval_suite(ctrl, base, conds=None, n=2048, seed=123, device="cuda", stages=True):
    return {k: evaluate(ctrl, base, CONDITIONS[k], n, seed, device, stages) for k in (conds or CONDITIONS)}

# =============================================================== EXPERT
def make_expert(cfg, device):
    from expert_swingup import SwingUpExpert
    return SwingUpExpert(cfg, device)

# =============================================================== VIEW (MJCF for rendering, scripted scenarios for videos)
def mjcf(cfg: Cfg) -> str:
    """MuJoCo model of the same wheeled pendulum. DOFs x (slider) and pitch (hinge) match SwingUp._accel: wheel inertia as slider armature Iw/r^2,
    motor torque and joint friction on a fixed tendon (x/r - pitch). The 'wheel' hinge is visual only (set to x/r when replaying).
    Videos replay the torch states kinematically (physics source of truth = this file's SwingUp); the MJCF dynamics are a parity target for stage 3."""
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
    <geom type="box" pos="0 0 {axle_z(cfg) - s.r - 0.012}" size="{s.track + 0.15} .06 .012" rgba=".42 .44 .5 1" contype="0" conaffinity="0"/>
    <geom type="box" pos="{s.track + 0.12} 0 {axle_z(cfg) - s.r + 0.05}" size=".03 .07 .06" rgba=".8 .2 .2 1" contype="0" conaffinity="0"/>
    <geom type="box" pos="{-s.track - 0.12} 0 {axle_z(cfg) - s.r + 0.05}" size=".03 .07 .06" rgba=".8 .2 .2 1" contype="0" conaffinity="0"/>
    <body name="target" mocap="true" pos="0 0 0">
      <geom type="cylinder" fromto="0 0.25 0 0 0.25 0.9" size=".008" rgba=".1 .6 .25 .9" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.06 0.25 0.85" size=".06 .005 .04" rgba=".1 .6 .25 .9" contype="0" conaffinity="0"/>
    </body>
    <body name="base" pos="0 0 {axle_z(cfg)}">
      <joint name="x" type="slide" axis="1 0 0" damping="{s.b_x}" armature="{s.Iw / s.r ** 2}"/>
      <inertial pos="0 0 0" mass="{s.mw}" diaginertia="1e-3 1e-3 1e-3"/>
      <camera name="side" pos="0 -2.6 0.0" xyaxes="1 0 0 0 0 1" mode="trackcom"/>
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


def axle_z(cfg: Cfg) -> float:
    """Axle height in the MJCF: the cart rides an elevated rail so the hanging body clears the floor (rl.py uses it for the push arrow)."""
    return cfg.sim.r + 2 * cfg.sim.l + 0.2


def qpos(env: "SwingUp", i=0):
    x, th = env.s[i, 0].item(), env.s[i, 1].item()
    return [x, x / env.cfg.sim.r, th], env.x_ref[i].item()


SCENARIOS = {       # start hanging 0.1 rad off the bottom; identical pushes for every controller once it should be up
    "swingup_latency": {"cond": {"fix.latency": 2, "obs.noise_scale": 2.0}, "episode_s": 10.0, "v_ref": [(0.0, 0.0)], "push": [(6.0, 3.0, 0.2), (8.0, -4.0, 0.2)]},
    "swingup_shift": {"cond": {"fix.mass": 1.25, "fix.com": 1.1, "fix.motor": 0.8, "fix.fric": 2.0}, "episode_s": 10.0, "v_ref": [(0.0, 0.0)], "push": [(6.0, 3.0, 0.2), (8.0, -4.0, 0.2)]},
    "swingup_nominal": {"cond": {}, "episode_s": 8.0, "v_ref": [(0.0, 0.0)], "push": []},
}


def scenario_env(base: Cfg, name: str, device, seed=7):
    sc = SCENARIOS[name]; c = condition_cfg(base, {**sc["cond"], "init.theta0": math.pi - 0.1, "init.theta": 0.0, "init.thetadot": 0.0, "init.x": 0.0}, 1, seed)
    c.sim.episode_s = sc["episode_s"]; return SwingUp(c, device)


def script(env: "SwingUp", t: float, name: str):
    sc = SCENARIOS[name]; f = sum(F for (t0, F, d) in sc["push"] if t0 <= t < t0 + d)
    env.F.fill_(f)
    return {"v_ref": 0.0, "push": f}
