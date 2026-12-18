"""Shared tracking problem and Monte Carlo evaluation (Appendix I)."""

from dataclasses import dataclass

import numpy as np


HORIZON = 7.5
INITIAL_STATE = np.array([2.0, 1.0, 0.0, 0.0])
Q = np.diag([8.0, 8.0, 1.5, 1.5])
R = 0.05 * np.eye(2)
LAMBDAS = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


@dataclass
class FigureEightReference:
    """Desired position and its time derivatives (Eq. 58)."""

    a: float = 1.5
    b: float = 1.0
    omega: float = 1.0

    def state_ref(self, t: float) -> np.ndarray:
        w = self.omega
        s, c = np.sin(w * t), np.cos(w * t)
        return np.array([self.a * s, self.b * s * c, self.a * w * c, self.b * w * (c**2 - s**2)])

    def u_ff(self, t: float) -> np.ndarray:
        w = self.omega
        ax = -self.a * w**2 * np.sin(w * t)
        ay = -2.0 * self.b * w**2 * np.sin(2.0 * w * t)
        return np.array([ax, ay])


@dataclass
class NominalTracker:
    """Proportional-derivative tracking with feedforward acceleration (Eq. 62)."""

    ref: FigureEightReference
    kp: float = 2.0
    kd: float = 1.0

    def gain_matrix(self) -> np.ndarray:
        return np.array([
            [self.kp, 0.0, self.kd, 0.0],
            [0.0, self.kp, 0.0, self.kd],
        ])

    def affine_term(self, t: float) -> np.ndarray:
        xref = self.ref.state_ref(t)
        return self.ref.u_ff(t) + self.kp * xref[:2] + self.kd * xref[2:]

    def control(self, t: float, x: np.ndarray) -> np.ndarray:
        return -self.gain_matrix() @ x + self.affine_term(t)


@dataclass
class DoubleIntegrator2D:
    """Euler–Maruyama dynamics with state (px, py, vx, vy) and control (ax, ay)."""

    dt: float = 0.05
    sigma_p: float = 0.05
    sigma_v: float = 0.20

    def matrices(self):
        dt = self.dt
        A = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        B = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [dt, 0.0],
            [0.0, dt],
        ])
        return A, B

    def noise_sample(self, rng: np.random.Generator, batch_shape=()) -> np.ndarray:
        scales = np.array([self.sigma_p, self.sigma_p, self.sigma_v, self.sigma_v])
        return rng.standard_normal((*batch_shape, 4)) * scales * np.sqrt(self.dt)

    def rollout(self, x0, controller, horizon_steps, rng):
        A, B = self.matrices()
        xs = [x0.copy()]
        us = []
        for k in range(horizon_steps):
            t = k * self.dt
            x = xs[-1]
            u = controller(k, t, x)
            xs.append(A @ x + B @ u + self.noise_sample(rng))
            us.append(u)
        return np.array(xs), np.array(us)


def evaluate_rollout(env, ref, reference_control, xs, us, Q_track, R_task):
    """Use left-endpoint sums for the running metrics in Eqs. 59–61."""

    W = (1.0 / env.sigma_v**2) * np.eye(2)
    task = 0.0
    effort = 0.0
    mismatch = np.empty(len(us))
    for k, u in enumerate(us):
        t = k * env.dt
        x = xs[k]
        error = x - ref.state_ref(t)
        delta = u - reference_control(k, t, x)
        task += (error @ Q_track @ error + u @ R_task @ u) * env.dt
        effort += (u @ u) * env.dt
        mismatch[k] = delta @ W @ delta

    return task, mismatch.sum() * env.dt, effort, mismatch


def monte_carlo_metrics(
    env, ref, reference_control, controller, Q_track, R_task,
    x0, horizon_steps, n_rollouts, seed,
):
    """Report means and standard deviations, and retain the first rollout."""

    rng = np.random.default_rng(seed)
    metrics = np.empty((n_rollouts, 3))
    for i in range(n_rollouts):
        rollout_rng = np.random.default_rng(int(rng.integers(0, 10_000_000)))
        xs, us = env.rollout(x0, controller, horizon_steps, rollout_rng)
        task, dev, effort, mismatch = evaluate_rollout(
            env, ref, reference_control, xs, us, Q_track, R_task
        )
        metrics[i] = task, dev, effort
        if i == 0:
            sample_rollout = {"xs": xs, "us": us, "mismatch_ts": mismatch}

    task_mean, dev_mean, effort_mean = metrics.mean(axis=0)
    task_std, dev_std, effort_std = metrics.std(axis=0)
    return {
        "task_mean": task_mean,
        "task_std": task_std,
        "dev_mean": dev_mean,
        "dev_std": dev_std,
        "effort_mean": effort_mean,
        "effort_std": effort_std,
        "sample_rollout": sample_rollout,
    }


def make_nominal_controller(nominal: NominalTracker):
    def controller(k, t, x):
        return nominal.control(t, x)

    return controller
