"""Batched fallback and hand-back for residual-over-expert controllers."""
import math
from dataclasses import dataclass

import torch

RL_ACTIVE = 0
FALLBACK_HOLD = 1
SETTLE_CHECK = 2
HAND_BACK_RAMP = 3


@dataclass
class SupervisorCfg:
    enabled: bool = False
    trip_thresh: float = 1.0
    clear_thresh: float = 0.6
    min_hold_s: float = 0.25
    settle_s: float = 0.20
    ramp_s: float = 0.25
    ramp_mode: str = "cosine"
    trip_ramp_s: float = 0.0
    max_stale_steps: int = 0
    max_residual_sat_steps: int = 0
    sat_thresh: float = 0.99
    residual_filter_alpha: float = 1.0


class FallbackSupervisor:
    def __init__(self, cfg, num_envs, action_dim, dt, device, align_fn=None):
        self.cfg, self.align_fn = cfg, align_fn
        if cfg.clear_thresh >= cfg.trip_thresh:
            raise ValueError("clear_thresh must be less than trip_thresh")
        if cfg.ramp_mode not in ("cosine", "linear"):
            raise ValueError("ramp_mode must be cosine or linear")
        if not 0 <= cfg.residual_filter_alpha <= 1:
            raise ValueError("residual_filter_alpha must be in [0, 1]")
        self.hold_needed = max(1, math.ceil(cfg.min_hold_s / dt))
        self.settle_needed = max(1, math.ceil(cfg.settle_s / dt))
        self.ramp_needed = max(1, math.ceil(cfg.ramp_s / dt))
        self.trip_ramp_needed = math.ceil(cfg.trip_ramp_s / dt)
        self.state = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.authority = torch.ones(num_envs, device=device)
        self.prev_filtered = torch.zeros((num_envs, action_dim), device=device)
        for name in ("hold_steps", "settle_steps", "ramp_steps", "sat_steps", "trip_count", "handover_count", "samples", "fallback_samples"):
            setattr(self, name, torch.zeros_like(self.state))
        self.trip_start = torch.zeros_like(self.authority)
        self.trip_ramp_steps = torch.zeros_like(self.state)
        self.authority_sum = torch.zeros(num_envs, dtype=torch.float64, device=device)
        self.trip_reasons = {name: torch.zeros_like(self.state) for name in
                             ("non_finite", "stale_action", "residual_saturation", "safety_risk")}

    def reset(self, mask=None):
        mask = slice(None) if mask is None else mask
        for name in ("state", "hold_steps", "settle_steps", "ramp_steps", "sat_steps", "prev_filtered", "trip_count",
                     "handover_count", "samples", "fallback_samples", "authority_sum", "trip_start", "trip_ramp_steps"):
            getattr(self, name)[mask] = 0
        self.authority[mask] = 1
        for count in self.trip_reasons.values():
            count[mask] = 0

    def step(self, residual_request, expert_action, risk, *, bound=0.0, stale_steps=None, alive=None):
        cfg = self.cfg
        shape = residual_request.shape
        request = residual_request.reshape_as(self.prev_filtered)
        expert = expert_action.reshape_as(request)
        if alive is None:
            alive = torch.ones_like(self.state, dtype=torch.bool)
        if cfg.enabled:
            risk = risk.reshape_as(self.authority)
            finite_residual = torch.isfinite(request).all(-1)
            finite_expert = torch.isfinite(expert).all(-1)
            finite_risk = torch.isfinite(risk)
            request = torch.where(finite_residual[:, None], request, 0.)
            expert = torch.where(torch.isfinite(expert), expert, 0.)
        filtered = request.clamp(-bound, bound) if bound else request
        if cfg.enabled:
            saturated = finite_residual & (request.abs() >= cfg.sat_thresh * (bound or 1.)).any(-1)
            self.sat_steps.copy_(torch.where(alive, (self.sat_steps + 1) * saturated, self.sat_steps))
            stale = (stale_steps.reshape_as(self.state) > cfg.max_stale_steps
                     if cfg.max_stale_steps > 0 and stale_steps is not None else torch.zeros_like(alive))
            reasons = {
                "non_finite": ~(finite_residual & finite_expert & finite_risk),
                "stale_action": stale,
                "residual_saturation": (cfg.max_residual_sat_steps > 0) & (self.sat_steps >= cfg.max_residual_sat_steps),
                "safety_risk": finite_risk & (risk >= cfg.trip_thresh),
            }
            fault = alive & (reasons["non_finite"] | stale | reasons["residual_saturation"] | reasons["safety_risk"])
            aligned = self._advance(alive, fault, reasons, risk)
            if cfg.residual_filter_alpha != 1:
                filtered = torch.lerp(self.prev_filtered.to(filtered), filtered, cfg.residual_filter_alpha)
            filtered = torch.where(aligned[:, None], 0., filtered)
            filtered = torch.where(finite_residual[:, None], filtered, 0.)
            self.prev_filtered = torch.where(alive[:, None], filtered, self.prev_filtered)
            self.authority_sum += torch.where(alive, self.authority, 0.)
            self.samples += alive
            self.fallback_samples += alive & (self.state != RL_ACTIVE)

        applied = torch.where(alive[:, None], filtered * self.authority[:, None], 0.)
        return (expert + applied).reshape(expert_action.shape), {
            "residual_request": request.reshape(shape),
            "residual_filtered": filtered.reshape(shape),
            "residual_applied": applied.reshape(shape),
            "supervisor_authority": self.authority.clone(),
            "fallback_active": self.state != RL_ACTIVE,
        }

    def _advance(self, alive, fault, reasons, risk):
        holding = alive & (self.state == FALLBACK_HOLD)
        settling = alive & (self.state == SETTLE_CHECK)
        ramping = alive & (self.state == HAND_BACK_RAMP)
        trip = fault & ~holding
        self.trip_count += trip
        for name, count in self.trip_reasons.items():
            count += trip & reasons[name]

        immediate = reasons["non_finite"] | reasons["stale_action"]
        self.trip_start.copy_(torch.where(trip, self.authority, self.trip_start))
        self.trip_start.masked_fill_((trip & ramping) | (fault & immediate), 0.)
        self.trip_ramp_steps.copy_(torch.where(trip, 1, self.trip_ramp_steps + holding))
        if self.trip_ramp_needed > 0:
            falling = self.trip_start * (1 - self.trip_ramp_steps / self.trip_ramp_needed).clamp_min(0.)
            self.authority.copy_(torch.where(trip | holding, falling, self.authority))
        else:
            self.authority.masked_fill_(trip, 0.)
        self.state.masked_fill_(trip, FALLBACK_HOLD)
        self.hold_steps.copy_(torch.where(fault, 0, self.hold_steps + (holding & (self.authority == 0))))
        start_settle = holding & ~fault & (self.hold_steps >= self.hold_needed)
        self.state.masked_fill_(start_settle, SETTLE_CHECK)
        self.settle_steps.copy_(torch.where(settling, (self.settle_steps + 1) * (~fault & (risk <= self.cfg.clear_thresh)),
                                            self.settle_steps))
        self.settle_steps.masked_fill_(start_settle | trip, 0)

        aligned = settling & ~fault & (self.settle_steps >= self.settle_needed)
        self.state.masked_fill_(aligned, HAND_BACK_RAMP)
        if self.align_fn is not None and aligned.any():
            self.align_fn(aligned)
        self.prev_filtered.masked_fill_(aligned[:, None], 0.)
        self.ramp_steps.copy_(torch.where(aligned | trip, 0, self.ramp_steps + (ramping & ~fault)))
        progress = (self.ramp_steps / self.ramp_needed).clamp_max(1.)
        alpha = 0.5 * (1 - torch.cos(math.pi * progress)) if self.cfg.ramp_mode == "cosine" else progress
        self.authority.copy_(torch.where(ramping & ~fault, alpha, self.authority))
        complete = ramping & ~fault & (self.ramp_steps >= self.ramp_needed)
        self.state.masked_fill_(complete, RL_ACTIVE)
        self.handover_count += complete
        return aligned

    def summary(self):
        samples = self.samples.sum().clamp_min(1)
        return {
            "authority_mean": (self.authority_sum.sum() / samples).item(),
            "fallback_active_rate": (self.fallback_samples.sum().double() / samples).item(),
            "trip_count": self.trip_count.sum().item(),
            "handover_count": self.handover_count.sum().item(),
            "trip_reasons": {name: count.sum().item() for name, count in self.trip_reasons.items()},
        }


class SupervisedController:
    """Use residual_action(od) when exposed, or accept a raw residual callable (od, env)."""

    residual = True

    def __init__(self, ctrl, expert, cfg, risk_fn, dt, align_fn=None, stale_steps_fn=None):
        self.ctrl, self.expert, self.cfg, self.risk_fn = ctrl, expert, cfg, risk_fn
        self.dt, self.align_fn, self.stale_steps_fn = dt, align_fn, stale_steps_fn
        self.residual_bound = getattr(ctrl, "residual_bound", 0.)
        self.reset()

    def reset(self):
        self.env = self.supervisor = None
        self.residual_stages = {}

    @torch.no_grad()
    def __call__(self, od, env, *, alive=None):
        expert = self.expert.act(env.expert_state(measured=True))
        if self.env is not env:
            self.env = env
            self.supervisor = FallbackSupervisor(self.cfg, env.num_envs, expert.numel() // env.num_envs, self.dt, expert.device, self.align_fn)
        raw = getattr(self.ctrl, "residual_action", None)
        request = raw(od) if raw is not None else self.ctrl(od, env)
        stale = self.stale_steps_fn(env) if self.stale_steps_fn is not None else None
        command, stages = self.supervisor.step(request, expert, self.risk_fn(env), bound=self.residual_bound, stale_steps=stale, alive=alive)
        self.residual_stages = {name: stages[name] for name in ("residual_request", "residual_filtered", "residual_applied")}
        return command

    def summary(self):
        if self.supervisor is None:
            return {"authority_mean": 0., "fallback_active_rate": 0., "trip_count": 0, "handover_count": 0,
                    "trip_reasons": dict.fromkeys(("non_finite", "stale_action", "residual_saturation", "safety_risk"), 0)}
        return self.supervisor.summary()


def supervise_residual(ctrl, env, make_expert):
    cfg = getattr(env.cfg, "supervisor", None)
    if cfg and cfg.enabled and not isinstance(ctrl, SupervisedController) and getattr(ctrl, "residual", hasattr(ctrl, "residual_action")):
        return SupervisedController(ctrl, make_expert(env.cfg, env.device), cfg, lambda e: e.supervisor_risk(), env.ctrl_dt)
    return ctrl
