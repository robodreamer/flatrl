"""LQR expert on the discrete linearization of the nominal control-step map (ported from the internal prototype, unchanged maths).
Expert contract: act(z) -> normalized action in [-1, 1]; cost(z, a) and value(z) optional. z = task.expert_state(...).
Swap in MPC / a whole-body QP by writing another file with the same three methods."""
import numpy as np
import torch


def nominal_linearization(cfg):
    s = cfg.sim
    def f(z, u):
        x, th, xd, thd = z
        for _ in range(s.decimation):
            cs, sn = np.cos(th), np.sin(th)
            m11 = s.M + s.mw + s.Iw / s.r ** 2; m12 = s.M * s.l * cs; m22 = s.Ib + s.M * s.l ** 2
            tj = -s.b_j * (xd / s.r - thd)
            f1 = u / s.r + s.M * s.l * sn * thd ** 2 - s.b_x * xd + tj / s.r
            f2 = -u + s.M * s.g * s.l * sn - tj
            det = m11 * m22 - m12 ** 2
            xdd = (m22 * f1 - m12 * f2) / det; thdd = (m11 * f2 - m12 * f1) / det
            xd += s.dt * xdd; thd += s.dt * thdd; x += s.dt * xd; th += s.dt * thd
        return np.array([x, th, xd, thd])
    eps = 1e-6; A = np.zeros((4, 4)); B = np.zeros((4, 1))
    for i in range(4):
        dz = np.zeros(4); dz[i] = eps
        A[:, i] = (f(dz.copy(), 0.0) - f(-dz, 0.0)) / (2 * eps)
    B[:, 0] = (f(np.zeros(4), eps) - f(np.zeros(4), -eps)) / (2 * eps)
    return A, B


def dlqr(A, B, Q, R, iters=20000):
    P = Q.copy()
    for _ in range(iters):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(Pn - P)) < 1e-10: P = Pn; break
        P = Pn
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A), P


class LQRExpert:
    def __init__(self, cfg, device="cuda", Q=(5.0, 10.0, 2.0, 0.5), R=0.5 / 64.0):
        self.tau_max = cfg.act.tau_max
        A, B = nominal_linearization(cfg)
        self.Qd, self.Rd = np.diag(Q), np.array([[R]])
        K, P = dlqr(A, B, self.Qd, self.Rd)
        self.K_np, self.eig = K, np.abs(np.linalg.eigvals(A - B @ K))
        self.K = torch.tensor(K, dtype=torch.float32, device=device)
        self.P = torch.tensor(P, dtype=torch.float32, device=device)
        self.Q = torch.tensor(Q, dtype=torch.float32, device=device)

    def act(self, z):
        return torch.clamp(-(z @ self.K.T).squeeze(-1) / self.tau_max, -1.0, 1.0)

    def cost(self, z, a):
        return (z ** 2 * self.Q).sum(-1) + self.Rd[0, 0] * (a * self.tau_max) ** 2

    def value(self, z):
        return ((z @ self.P) * z).sum(-1)
