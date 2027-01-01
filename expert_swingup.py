"""Swing-up expert for task_swingup.py: energy pumping far from upright, LQR catch near upright (stateless switch on the wrapped angle).
Expert contract: act(z) -> normalized action in [-1, 1]; z = task.expert_state(...) = [x_err, wrapped theta, xd_err, thetadot].
Pumping law: u = sat(k_e * (E* - E) * sign(thetadot * dthetadd/dtau)) - k_x x - k_v xd, with E the pendulum energy (0 upright, -2 M g l hanging)
and dthetadd/dtau from the nominal mass matrix (the motor acts on the body directly and through the wheel).
Stateless on purpose: BC/DAgger labels must be a function of the state. A hysteresis supervisor is a v0.3 item (docs/playbook.md)."""
import torch

from expert_lqr import LQRExpert


class SwingUpExpert:
    def __init__(self, cfg, device="cuda", k_e=1.0, k_x=0.25, k_v=0.25, catch=0.5, Q=(1.0, 30.0, 1.0, 2.0), R=0.1):
        s = cfg.sim
        self.lqr = LQRExpert(cfg, device, Q=Q, R=R)
        self.J = s.Ib + s.M * s.l ** 2; self.Mgl = s.M * s.g * s.l; self.m11 = s.M + s.mw + s.Iw / s.r ** 2; self.Mlr = s.M * s.l / s.r
        self.k_e, self.k_x, self.k_v, self.catch = k_e, k_x, k_v, catch
        self.K_np = self.lqr.K_np                       # exported to the browser viewer

    def act(self, z):
        x, th, xd, thd = z.unbind(-1)
        E = 0.5 * self.J * thd ** 2 + self.Mgl * (torch.cos(th) - 1)
        sens = -(self.m11 + self.Mlr * torch.cos(th))              # sign of d(thetadot_dot)/d(tau) up to a positive factor
        pump = torch.clamp(self.k_e * (-E), -1.0, 1.0) * torch.sign(thd * sens)
        u_s = torch.clamp(pump - self.k_x * x - self.k_v * xd, -1.0, 1.0)
        return torch.where(th.abs() < self.catch, self.lqr.act(z), u_s)
