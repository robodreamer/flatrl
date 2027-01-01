"""Calibrated actuator dynamics and independently randomized per-world latency."""
from dataclasses import dataclass, field, fields

import torch


@dataclass
class ActuatorCalibration:
    tau_0: float = 0.0          # zero uses the task's actuator limit
    w_no_load: float = 0.0      # zero disables motoring derating
    regen_limit_scale: float = 1.0
    tau_coulomb: float = 0.0
    tau_stiction: float = 0.0
    v_stribeck: float = 0.1
    v_smooth: float = 0.01
    b_viscous: float = 0.0
    backlash_half: float = 0.0
    compliance_k: float = 0.0   # zero models a rigid transmission
    compliance_d: float = 0.0
    action_latency_steps: int = 0
    sensor_latency_steps: int = 0


@dataclass
class ActuatorDRCfg:
    tau_0: tuple = (1.0, 1.0)
    w_no_load: tuple = (1.0, 1.0)
    regen_limit_scale: tuple = (1.0, 1.0)
    tau_coulomb: tuple = (1.0, 1.0)
    tau_stiction: tuple = (1.0, 1.0)
    v_stribeck: tuple = (1.0, 1.0)
    v_smooth: tuple = (1.0, 1.0)
    b_viscous: tuple = (1.0, 1.0)
    backlash_half: tuple = (1.0, 1.0)
    compliance_k: tuple = (1.0, 1.0)
    compliance_d: tuple = (1.0, 1.0)
    action_latency_steps: tuple = (0, 0)   # inclusive offsets from calibrated delay
    sensor_latency_steps: tuple = (0, 0)


@dataclass
class ActuatorRealismCfg:
    enabled: bool = False
    randomize: bool = False
    cal: ActuatorCalibration = field(default_factory=ActuatorCalibration)
    dr: ActuatorDRCfg = field(default_factory=ActuatorDRCfg)


class ActuatorRealism:
    def __init__(self, cfg, num_envs, dof, dt, device, gen=None, base_tau_max=None):
        self.cfg = cfg
        if not cfg.enabled:
            return
        self.num_envs, self.dof, self.dt, self.device, self.gen = num_envs, dof, dt, device, gen
        self.base_tau_max = torch.as_tensor(float("inf") if base_tau_max is None else base_tau_max, device=device)
        if self.base_tau_max.shape == (num_envs,) and num_envs != dof:
            self.base_tau_max = self.base_tau_max[:, None]
        self.world = torch.arange(num_envs, device=device)
        self.all = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.params = {}
        self.buffers, self.cursor, self.width = {}, {}, {}
        for kind in ("action", "sensor"):
            name = f"{kind}_latency_steps"
            lo, hi = getattr(cfg.dr, name) if cfg.randomize else (0, 0)
            nominal = getattr(cfg.cal, name)
            if nominal + lo < 0 or hi < lo:
                raise ValueError(f"invalid {name} range")
            self.width[kind] = nominal + hi + 1
        self.backlash_pos = torch.zeros((num_envs, dof), device=device)
        self.deflection = torch.zeros_like(self.backlash_pos)
        self.deflection_vel = torch.zeros_like(self.backlash_pos)
        self.prev_target = torch.zeros_like(self.backlash_pos)
        self.fresh = self.all.clone()
        self.reset()

    def reset(self, mask=None):
        if not self.cfg.enabled:
            return
        c = self.cfg
        rows = self.world if mask is None else self.world[mask]
        count = rows.numel()
        if count == 0:
            return
        mask = self.all if mask is None else mask
        for f in fields(c.cal):
            name = f.name
            nominal = getattr(c.cal, name)
            if name.endswith("_latency_steps"):
                lo, hi = getattr(c.dr, name) if c.randomize else (0, 0)
                value = (nominal + torch.randint(lo, hi + 1, (count,), device=self.device, generator=self.gen)
                         if lo != hi else torch.full((count,), nominal + lo, dtype=torch.long, device=self.device))
                if name not in self.params:
                    self.params[name] = torch.zeros_like(self.world)
            else:
                base = self.base_tau_max if name == "tau_0" and nominal == 0 else nominal
                lo, hi = getattr(c.dr, name) if c.randomize else (1., 1.)
                scale = (lo + (hi - lo) * torch.rand((count, 1), device=self.device, generator=self.gen)
                         if lo != hi else lo)
                value = torch.broadcast_to(torch.as_tensor(base, device=self.device), (self.num_envs, self.dof))[rows] * scale
                if name not in self.params:
                    self.params[name] = torch.zeros_like(self.backlash_pos)
            self.params[name] = self.params[name].index_copy(0, rows, value.to(self.params[name]))
        for name in ("backlash_pos", "deflection", "deflection_vel", "prev_target"):
            setattr(self, name, torch.where(mask[:, None], 0., getattr(self, name)))
        self.fresh = self.fresh | mask
        for kind, buffer in self.buffers.items():
            self.buffers[kind] = torch.where(mask[:, None, None], 0., buffer)

    def prime_sensor(self, sensor, mask):
        """Fill reset worlds with their first measurement without advancing other worlds."""
        if not self.cfg.enabled or self.width["sensor"] == 1:
            return
        buffer = self.buffers.get("sensor")
        if buffer is None:
            buffer = sensor.new_zeros((self.num_envs, self.width["sensor"], sensor.shape[-1]))
        self.buffers["sensor"] = torch.where(mask[:, None, None], sensor[:, None, :], buffer)

    def _delay(self, kind, value):
        if not self.cfg.enabled or self.width[kind] == 1:
            return value
        flat = value.reshape(self.num_envs, -1)
        width = self.width[kind]
        buffer = self.buffers.get(kind)
        if buffer is None:
            buffer = flat.new_zeros((self.num_envs, width, flat.shape[-1]))
        cursor = self.cursor.get(kind, 0)
        buffer = buffer.index_copy(1, self.world.new_tensor([cursor]), flat[:, None, :])
        self.buffers[kind] = buffer
        self.cursor[kind] = (cursor + 1) % width
        delay = self.params[f"{kind}_latency_steps"]
        return buffer[self.world, (cursor - delay) % width].reshape_as(value)

    def delay_action(self, action):
        return self._delay("action", action)

    def delay_sensor(self, sensor):
        return self._delay("sensor", sensor)

    def _torque_limit(self, tau, qd):
        p = self.params
        w = p["w_no_load"]
        factor = (1 - qd.abs() / torch.where(w > 0, w, 1.)).clamp_min(0.)
        factor = torch.where((tau * qd > 0) & (w > 0), factor, torch.where(tau * qd < 0, p["regen_limit_scale"], 1.))
        return torch.where(factor == 0, 0., factor * p["tau_0"])

    def _friction(self, qd):
        p = self.params
        stribeck = torch.exp(-(qd / p["v_stribeck"].clamp_min(1e-8)).square())
        return (p["tau_coulomb"] + p["tau_stiction"] * stribeck) * torch.tanh(qd / p["v_smooth"].clamp_min(1e-8)) + p["b_viscous"] * qd

    def _compliance(self, tau, dt):
        k, d = self.params["compliance_k"], self.params["compliance_d"]
        # Implicit integration of d * deflection_vel + k * deflection = tau.
        next_deflection = (dt * tau + d * self.deflection) / (dt * k + d).clamp_min(1e-12)
        next_deflection = torch.where(k > 0, next_deflection, 0.)
        self.deflection_vel = (next_deflection - self.deflection) / dt
        self.deflection = next_deflection
        return torch.where(k > 0, k * self.deflection, tau)

    def _diagnostics(self, limit, friction):
        return {"torque_limit": limit, "friction": friction, "backlash_pos": self.backlash_pos,
                "deflection": self.deflection, "deflection_vel": self.deflection_vel}

    def apply_torque(self, tau_cmd, q, qd, dt=None):
        if not self.cfg.enabled:
            return tau_cmd, {}
        dt = self.dt if dt is None else dt
        shape = tau_cmd.shape
        tau_cmd, qd = tau_cmd.reshape_as(self.backlash_pos), qd.reshape_as(self.backlash_pos)
        limit = self._torque_limit(tau_cmd, qd)
        motor = tau_cmd.clamp(-limit, limit)
        half = self.params["backlash_half"]
        stall = self.params["tau_0"]
        # Approximate free motor travel during lash take-up from the normalized drive.
        speed = torch.where(self.params["w_no_load"] > 0, self.params["w_no_load"], 1.)
        drive = motor / torch.where(torch.isfinite(stall) & (stall > 0), stall, 1.)
        gap = self.backlash_pos + dt * (speed * drive.clamp(-1., 1.) - qd)
        self.backlash_pos = gap.clamp(-half, half)
        engaged = (gap * motor.sign() >= half) | (half == 0)
        transmitted = self._compliance(torch.where(engaged, motor, 0.), dt)
        friction = self._friction(qd)
        return (transmitted - friction).reshape(shape), self._diagnostics(limit, friction)

    def apply_position_target(self, q_target, q, qd, tau_est=None, dt=None):
        if not self.cfg.enabled:
            return q_target, torch.zeros_like(q_target), {}
        dt = self.dt if dt is None else dt
        shape = q_target.shape
        q_target, q, qd = (value.reshape_as(self.backlash_pos) for value in (q_target, q, qd))
        half = self.params["backlash_half"]
        previous = torch.where(self.fresh[:, None], q, self.prev_target)
        self.backlash_pos = (self.backlash_pos + (q_target - previous)).clamp(-half, half)
        self.prev_target = q_target.clone()
        self.fresh = torch.zeros_like(self.fresh)
        effective = q_target - self.backlash_pos
        # A position servo can supply a torque estimate evaluated at the corrected target.
        servo = callable(tau_est)
        estimate = tau_est(effective.reshape(shape)) if servo else tau_est
        if estimate is not None:
            estimate = estimate.reshape_as(effective)
            self._compliance(estimate, dt)
            effective = effective - self.deflection
            if servo:
                estimate = tau_est(effective.reshape(shape)).reshape_as(effective)
        else:
            estimate = torch.zeros_like(q_target)
        limit = self._torque_limit(estimate, qd)
        friction = self._friction(qd)
        oppose = estimate.clamp(-limit, limit) - estimate - friction
        return effective.reshape(shape), oppose.reshape(shape), self._diagnostics(limit, friction)

    def detach(self):
        if self.cfg.enabled:
            for name in ("backlash_pos", "deflection", "deflection_vel", "prev_target"):
                setattr(self, name, getattr(self, name).detach())
            self.buffers = {kind: buffer.detach() for kind, buffer in self.buffers.items()}
