import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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
        vy = self.b * self.omega * np.cos(self.omega * t)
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
        vy = self.b * w * (c**2 - s**2)

        return np.array([px, py, vx, vy])

    def u_ff(self, t: float) -> np.ndarray:
        w = self.omega
        s = np.sin(w * t)

        ax = -self.a * (w**2) * s
        ay = -2.0 * self.b * (w**2) * np.sin(2.0 * w * t)

        return np.array([ax, ay])


@dataclass
class NominalTracker:
    ref: FigureEightReference
    kp: float = 4.0
    kd: float = 2.5

    def gain_matrix(self) -> np.ndarray:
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

        P = [np.zeros((n, n)) for _ in range(horizon_steps + 1)]
        q = [np.zeros(n) for _ in range(horizon_steps + 1)]
        r = [0.0 for _ in range(horizon_steps + 1)]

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
# CSV writers
# ============================================================

def save_summary_csv(results, path: Path):
    fieldnames = [
        "label",
        "lambda",
        "task_mean",
        "task_std",
        "dev_mean",
        "dev_std",
        "effort_mean",
        "effort_std",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "label": r["label"],
                "lambda": "" if np.isnan(r["lambda"]) else r["lambda"],
                "task_mean": r["task_mean"],
                "task_std": r["task_std"],
                "dev_mean": r["dev_mean"],
                "dev_std": r["dev_std"],
                "effort_mean": r["effort_mean"],
                "effort_std": r["effort_std"],
            })


def save_reference_csv(env, ref, N: int, path: Path):
    fieldnames = ["k", "t", "px_ref", "py_ref", "vx_ref", "vy_ref"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for k in range(N + 1):
            t = k * env.dt
            xref = ref.state_ref(t)
            writer.writerow({
                "k": k,
                "t": t,
                "px_ref": xref[0],
                "py_ref": xref[1],
                "vx_ref": xref[2],
                "vy_ref": xref[3],
            })


def save_rollouts_csv(results, env, nominal, x0, N: int, path: Path):
    fieldnames = [
        "label", "lambda", "k", "t",
        "px", "py", "vx", "vy",
        "ux", "uy", "u_norm",
        "mismatch",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in results:
            xs = r["sample_rollout"]["xs"]
            us = r["sample_rollout"]["us"]
            mismatch_ts = r["sample_rollout"]["mismatch_ts"]

            for k in range(N):
                t = k * env.dt
                x = xs[k]
                u = us[k]
                writer.writerow({
                    "label": r["label"],
                    "lambda": "" if np.isnan(r["lambda"]) else r["lambda"],
                    "k": k,
                    "t": t,
                    "px": x[0],
                    "py": x[1],
                    "vx": x[2],
                    "vy": x[3],
                    "ux": u[0],
                    "uy": u[1],
                    "u_norm": float(np.linalg.norm(u)),
                    "mismatch": mismatch_ts[k],
                })

            x_last = xs[N]
            writer.writerow({
                "label": r["label"],
                "lambda": "" if np.isnan(r["lambda"]) else r["lambda"],
                "k": N,
                "t": N * env.dt,
                "px": x_last[0],
                "py": x_last[1],
                "vx": x_last[2],
                "vy": x_last[3],
                "ux": "",
                "uy": "",
                "u_norm": "",
                "mismatch": "",
            })


# ============================================================
# Main experiment 1
# ============================================================

def run_experiment_1():
    env = DoubleIntegrator2D(dt=0.05, sigma_p=0.05, sigma_v=0.20)
    ref = FigureEightReference(a=1.5, b=1.0, omega=1.0)
    nominal = NominalTracker(ref=ref, kp=2.0, kd=1.0)

    T = 7.5
    N = int(T / env.dt)

    x0 = np.array([2.0, 1.0, 0.0, 0.0])

    Q_track = np.diag([8.0, 8.0, 1.5, 1.5])
    R_task = 0.05 * np.eye(2)

    Q_opt = Q_track.copy()
    Qf = 15.0 * Q_track.copy()

    lambdas = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    results = []

    nominal_ctrl = make_nominal_controller(nominal)
    nominal_metrics = monte_carlo_metrics(
        env=env,
        nominal=nominal,
        controller_from_policy=nominal_ctrl,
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
    })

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
        })

    return env, nominal, ref, x0, T, N, results


def main():
    out_dir = Path("experiment_1_csv")
    out_dir.mkdir(parents=True, exist_ok=True)

    env, nominal, ref, x0, T, N, results = run_experiment_1()

    save_summary_csv(results, out_dir / "summary.csv")
    save_reference_csv(env, ref, N, out_dir / "reference.csv")
    save_rollouts_csv(results, env, nominal, x0, N, out_dir / "rollouts.csv")

    print("=== Experiment 1 summary (figure-eight reference) ===")
    for r in results:
        print(
            f"{r['label']:>12s} | "
            f"task = {r['task_mean']:.3f} ± {r['task_std']:.3f} | "
            f"dev = {r['dev_mean']:.3f} ± {r['dev_std']:.3f} | "
            f"effort = {r['effort_mean']:.3f} ± {r['effort_std']:.3f}"
        )

    print(f"\nSaved CSV files to: {out_dir.resolve()}")
    print(f"  - {out_dir / 'summary.csv'}")
    print(f"  - {out_dir / 'reference.csv'}")
    print(f"  - {out_dir / 'rollouts.csv'}")


if __name__ == "__main__":
    main()
