import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ============================================================
# Utilities
# ============================================================

def symmetrize(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


# ============================================================
# Reference trajectory and nominal controller
# ============================================================

@dataclass
class EllipseReference:
    a: float = 1.5
    b: float = 1.0
    omega: float = 0.6

    def state_ref(self, t: float) -> np.ndarray:
        px = self.a * np.cos(self.omega * t)
        py = self.b * np.sin(self.omega * t)
        vx = -self.a * self.omega * np.sin(self.omega * t)
        vy =  self.b * self.omega * np.cos(self.omega * t)
        return np.array([px, py, vx, vy])

    def u_ff(self, t: float) -> np.ndarray:
        ax = -self.a * (self.omega ** 2) * np.cos(self.omega * t)
        ay = -self.b * (self.omega ** 2) * np.sin(self.omega * t)
        return np.array([ax, ay])


@dataclass
class FigureEightReference:
    """
    Figure-eight trajectory:
        px(t) = a sin(omega t)
        py(t) = b sin(omega t) cos(omega t) = (b/2) sin(2 omega t)
    """
    a: float = 1.5
    b: float = 1.0
    omega: float = 0.6

    def state_ref(self, t: float) -> np.ndarray:
        w = self.omega
        s = np.sin(w * t)
        c = np.cos(w * t)

        px = self.a * s
        py = self.b * s * c

        vx = self.a * w * c
        vy = self.b * w * (c**2 - s**2)  # = b w cos(2wt)

        return np.array([px, py, vx, vy])

    def u_ff(self, t: float) -> np.ndarray:
        w = self.omega
        s = np.sin(w * t)
        c = np.cos(w * t)

        ax = -self.a * (w**2) * s
        ay = -2.0 * self.b * (w**2) * np.sin(2.0 * w * t)

        return np.array([ax, ay])


@dataclass
class NominalTracker:
    ref: FigureEightReference
    kp: float = 4.0
    kd: float = 2.5

    def gain_matrix(self) -> np.ndarray:
        # u_ref = -K x + k_t
        return np.array([
            [self.kp, 0.0, self.kd, 0.0],
            [0.0, self.kp, 0.0, self.kd],
        ])

    def affine_term(self, t: float) -> np.ndarray:
        xref = self.ref.state_ref(t)
        pref = xref[:2]
        vref = xref[2:]
        uff = self.ref.u_ff(t)
        return uff + self.kp * pref + self.kd * vref

    def control(self, t: float, x: np.ndarray) -> np.ndarray:
        K = self.gain_matrix()
        k = self.affine_term(t)
        return -K @ x + k


# ============================================================
# Discrete-time stochastic double integrator
# ============================================================

@dataclass
class DoubleIntegrator2D:
    dt: float = 0.05
    sigma_p: float = 0.00
    sigma_v: float = 0.20

    def matrices(self):
        dt = self.dt
        A = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        B = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [dt,  0.0],
            [0.0, dt ],
        ])
        return A, B

    def noise_sample(self, rng: np.random.Generator) -> np.ndarray:
        dt = self.dt
        wp = rng.standard_normal(2) * self.sigma_p * np.sqrt(dt)
        wv = rng.standard_normal(2) * self.sigma_v * np.sqrt(dt)
        return np.array([wp[0], wp[1], wv[0], wv[1]])

    def rollout(self, x0, controller, horizon_steps, rng):
        A, B = self.matrices()
        xs = [x0.copy()]
        us = []

        for k in range(horizon_steps):
            t = k * self.dt
            x = xs[-1]
            u = controller(k, t, x)
            w = self.noise_sample(rng)
            x_next = A @ x + B @ u + w
            us.append(u)
            xs.append(x_next)

        return np.array(xs), np.array(us)


# ============================================================
# TRSOC finite-horizon exact solver (discrete-time affine LQ)
# ============================================================

class TRSOCFiniteHorizonSolver:
    """
    Solves:
        min E[ sum_{k=0}^{N-1} l_k(x_k,u_k) + l_N(x_N) ]
    with
        x_{k+1} = A x_k + B u_k + w_k
    and stage cost
        (x-xref)^T Q (x-xref) + u^T R u + (lambda/2)(u-u_ref)^T W (u-u_ref)
    where
        u_ref = -Kref x + kref_k

    The optimal controller is affine:
        u_k = -F_k x_k - f_k
    """

    def __init__(
        self,
        env: DoubleIntegrator2D,
        nominal: NominalTracker,
        Q: np.ndarray,
        R: np.ndarray,
        Qf: np.ndarray,
        lam: float,
    ):
        self.env = env
        self.nominal = nominal
        self.Q = Q
        self.R = R
        self.Qf = Qf
        self.lam = lam

        self.A, self.B = env.matrices()

        sv = env.sigma_v
        self.W = (1.0 / (sv ** 2)) * np.eye(2)

    def solve(self, horizon_steps: int):
        n = 4
        m = 2
        A, B = self.A, self.B
        Q, R, Qf = self.Q, self.R, self.Qf
        lam, W = self.lam, self.W

        # Value function:
        # V_k(x) = x^T P_k x + 2 q_k^T x + r_k
        P = [np.zeros((n, n)) for _ in range(horizon_steps + 1)]
        q = [np.zeros(n) for _ in range(horizon_steps + 1)]
        r = [0.0 for _ in range(horizon_steps + 1)]

        # terminal cost
        tN = horizon_steps * self.env.dt
        xref_N = self.nominal.ref.state_ref(tN)
        P[horizon_steps] = Qf
        q[horizon_steps] = -Qf @ xref_N
        r[horizon_steps] = float(xref_N.T @ Qf @ xref_N)

        F_list = [np.zeros((m, n)) for _ in range(horizon_steps)]
        f_list = [np.zeros(m) for _ in range(horizon_steps)]

        Kref = self.nominal.gain_matrix()

        for k in reversed(range(horizon_steps)):
            t = k * self.env.dt
            xref = self.nominal.ref.state_ref(t)
            kref = self.nominal.affine_term(t)

            Lxx = Q + 0.5 * lam * (Kref.T @ W @ Kref)
            Lxu = 0.5 * lam * (Kref.T @ W)
            Luu = R + 0.5 * lam * W
            lx = -Q @ xref - 0.5 * lam * (Kref.T @ W @ kref)
            lu = -0.5 * lam * (W @ kref)
            l0 = float(xref.T @ Q @ xref + 0.5 * lam * kref.T @ W @ kref)

            Pn = P[k + 1]
            qn = q[k + 1]
            rn = r[k + 1]

            G = symmetrize(Luu + B.T @ Pn @ B)
            H = Lxu.T + B.T @ Pn @ A
            h = lu + B.T @ qn

            Ginv = np.linalg.inv(G)

            Fk = Ginv @ H
            fk = Ginv @ h

            # u* = -F x - f
            F_list[k] = Fk
            f_list[k] = fk

            Pk = Lxx + A.T @ Pn @ A - H.T @ Ginv @ H
            qk = lx + A.T @ qn - H.T @ Ginv @ h
            rk = l0 + rn - float(h.T @ Ginv @ h)

            P[k] = symmetrize(Pk)
            q[k] = qk
            r[k] = rk

        return F_list, f_list


# ============================================================
# Cost / metric evaluation
# ============================================================

def evaluate_rollout_metrics(
    env: DoubleIntegrator2D,
    nominal: NominalTracker,
    xs: np.ndarray,
    us: np.ndarray,
    Q_track: np.ndarray,
    R_task: np.ndarray,
):
    """
    xs shape: (N+1, 4)
    us shape: (N, 2)
    Returns:
        task_cost, deviation_cost, control_effort, mismatch_ts
    """
    N = us.shape[0]
    dt = env.dt
    W = (1.0 / (env.sigma_v ** 2)) * np.eye(2)

    task = 0.0
    dev = 0.0
    effort = 0.0
    mismatch_ts = []

    for k in range(N):
        t = k * dt
        x = xs[k]
        u = us[k]

        xref = nominal.ref.state_ref(t)
        uref = nominal.control(t, x)

        e = x - xref
        d = u - uref

        task += (e.T @ Q_track @ e + u.T @ R_task @ u) * dt
        dev += (d.T @ W @ d) * dt
        effort += (u.T @ u) * dt
        mismatch_ts.append(float(d.T @ W @ d))

    return float(task), float(dev), float(effort), np.array(mismatch_ts)


def monte_carlo_metrics(
    env: DoubleIntegrator2D,
    nominal: NominalTracker,
    controller_from_policy,
    Q_track: np.ndarray,
    R_task: np.ndarray,
    x0: np.ndarray,
    horizon_steps: int,
    n_rollouts: int,
    seed: int,
):
    rng = np.random.default_rng(seed)

    task_vals = []
    dev_vals = []
    effort_vals = []
    saved = None

    for i in range(n_rollouts):
        local_seed = int(rng.integers(0, 10_000_000))
        rr = np.random.default_rng(local_seed)

        def ctrl(k, t, x):
            return controller_from_policy(k, t, x)

        xs, us = env.rollout(x0, ctrl, horizon_steps, rr)
        task, dev, effort, mismatch_ts = evaluate_rollout_metrics(
            env, nominal, xs, us, Q_track, R_task
        )

        task_vals.append(task)
        dev_vals.append(dev)
        effort_vals.append(effort)

        if i == 0:
            saved = {
                "xs": xs,
                "us": us,
                "mismatch_ts": mismatch_ts,
            }

    return {
        "task_mean": float(np.mean(task_vals)),
        "task_std": float(np.std(task_vals)),
        "dev_mean": float(np.mean(dev_vals)),
        "dev_std": float(np.std(dev_vals)),
        "effort_mean": float(np.mean(effort_vals)),
        "effort_std": float(np.std(effort_vals)),
        "sample_rollout": saved,
    }


# ============================================================
# Build controller from solved policy
# ============================================================

def make_trsoc_controller(F_list, f_list):
    def controller(k, t, x):
        return -F_list[k] @ x - f_list[k]
    return controller


def make_nominal_controller(nominal: NominalTracker):
    def controller(k, t, x):
        return nominal.control(t, x)
    return controller


# ============================================================
# Main experiment 1
# ============================================================

def run_experiment_1():
    env = DoubleIntegrator2D(dt=0.05, sigma_p=0.05, sigma_v=0.20)
    # ref = EllipseReference(a=1.5, b=1.0, omega=1.0)
    ref = FigureEightReference(a=1.5, b=1.0, omega=1.2)
    nominal = NominalTracker(ref=ref, kp=3.0, kd=1.5)

    T = 7
    N = int(T / env.dt)

    x0 = np.array([2.0, 1.0, 0.0, 0.0])

    # evaluation metric
    Q_track = np.diag([8.0, 8.0, 1.5, 1.5])
    R_task = 0.05 * np.eye(2)

    # optimization metric
    Q_opt = Q_track.copy()
    Qf = 15.0 * Q_track.copy()

    lambdas = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

    results = []

    # nominal baseline
    nominal_metrics = monte_carlo_metrics(
        env=env,
        nominal=nominal,
        controller_from_policy=make_nominal_controller(nominal),
        Q_track=Q_track,
        R_task=R_task,
        x0=x0,
        horizon_steps=N,
        n_rollouts=100,
        seed=123,
    )

    results.append({
        "label": "nominal",
        "lambda": np.nan,
        **nominal_metrics,
        "controller": make_nominal_controller(nominal),
    })

    # lambda sweep
    for lam in lambdas:
        solver = TRSOCFiniteHorizonSolver(
            env=env,
            nominal=nominal,
            Q=Q_opt,
            R=R_task,
            Qf=Qf,
            lam=lam,
        )
        F_list, f_list = solver.solve(horizon_steps=N)
        ctrl = make_trsoc_controller(F_list, f_list)

        metrics = monte_carlo_metrics(
            env=env,
            nominal=nominal,
            controller_from_policy=ctrl,
            Q_track=Q_track,
            R_task=R_task,
            x0=x0,
            horizon_steps=N,
            n_rollouts=100,
            seed=456 + int(1000 * lam),
        )

        results.append({
            "label": f"lambda={lam:g}",
            "lambda": lam,
            **metrics,
            "controller": ctrl,
        })

    return env, nominal, ref, x0, T, N, results


# ============================================================
# Plotting
# ============================================================

def plot_pareto(results):
    plt.figure(figsize=(6.0, 4.5))
    for r in results:
        if r["label"] == "nominal":
            plt.scatter(r["dev_mean"], r["task_mean"], s=100, marker="s", label="nominal")
        else:
            plt.scatter(r["dev_mean"], r["task_mean"], s=80)
            plt.annotate(r["label"], (r["dev_mean"], r["task_mean"]), fontsize=8)

    xs = [r["dev_mean"] for r in results if r["label"] != "nominal"]
    ys = [r["task_mean"] for r in results if r["label"] != "nominal"]
    order = np.argsort(xs)
    plt.plot(np.array(xs)[order], np.array(ys)[order], linewidth=1.5)

    plt.xlabel("Deviation metric")
    plt.ylabel("Task cost")
    plt.title("Experiment 1: performance–deviation tradeoff")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()


def plot_lambda_sweep(results):
    filtered = [r for r in results if r["label"] != "nominal"]
    lams = np.array([r["lambda"] for r in filtered])
    task = np.array([r["task_mean"] for r in filtered])
    dev = np.array([r["dev_mean"] for r in filtered])

    fig, ax1 = plt.subplots(figsize=(6.0, 4.5))
    ax1.semilogx(lams, task, "o-", label="task cost")
    ax1.set_xlabel(r"$\lambda$")
    ax1.set_ylabel("Task cost")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.semilogx(lams, dev, "s--", label="deviation")
    ax2.set_ylabel("Deviation metric")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title(r"Experiment 1: $\lambda$-sweep")
    plt.tight_layout()


def plot_trajectory_overlay(env, nominal, ref, x0, N, results):
    plt.figure(figsize=(6.0, 5.5))

    tref = np.arange(N + 1) * env.dt
    xref = np.array([ref.state_ref(t) for t in tref])
    plt.plot(xref[:, 0], xref[:, 1], linewidth=2.5, label="desired trajectory")

    wanted = ["nominal", "lambda=0", "lambda=0.1"]

    for r in results:
        if r["label"] in wanted:
            rr = np.random.default_rng(999)
            xs, us = env.rollout(x0, r["controller"], N, rr)
            plt.plot(xs[:, 0], xs[:, 1], linewidth=2.0, label=r["label"])

    plt.xlabel(r"$p_x$")
    plt.ylabel(r"$p_y$")
    plt.title("Trajectory interpolation across policies")
    plt.axis("equal")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()


def plot_control_and_mismatch(env, nominal, x0, N, results):
    wanted = ["nominal", "lambda=0", "lambda=0.1", "lambda=10"]
    t = np.arange(N) * env.dt

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)

    for r in results:
        if r["label"] in wanted:
            rr = np.random.default_rng(999)
            xs, us = env.rollout(x0, r["controller"], N, rr)
            _, _, _, mismatch_ts = evaluate_rollout_metrics(
                env,
                nominal,
                xs,
                us,
                Q_track=np.diag([8.0, 8.0, 1.5, 1.5]),
                R_task=0.05 * np.eye(2),
            )

            u_norm = np.linalg.norm(us, axis=1)
            axes[0].plot(t, u_norm, linewidth=1.8, label=r["label"])
            axes[1].plot(t, mismatch_ts, linewidth=1.8, label=r["label"])

    axes[0].set_ylabel(r"$\|u_t\|$")
    axes[0].set_title("Control magnitude")
    axes[0].grid(alpha=0.3)

    axes[1].set_ylabel("Mismatch")
    axes[1].set_xlabel("time")
    axes[1].set_title(r"$\|\Sigma^{-1}(f-f_0)\|^2$ surrogate")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    env, nominal, ref, x0, T, N, results = run_experiment_1()

    print("=== Experiment 1 summary (figure-eight reference) ===")
    for r in results:
        print(
            f"{r['label']:>12s} | "
            f"task = {r['task_mean']:.3f} ± {r['task_std']:.3f} | "
            f"dev = {r['dev_mean']:.3f} ± {r['dev_std']:.3f} | "
            f"effort = {r['effort_mean']:.3f} ± {r['effort_std']:.3f}"
        )

    plot_pareto(results)
    plot_lambda_sweep(results)
    plot_trajectory_overlay(env, nominal, ref, x0, N, results)
    plot_control_and_mismatch(env, nominal, x0, N, results)
    plt.show()