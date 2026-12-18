"""Known-reference TRSOC solved by finite-horizon affine LQ dynamic programming."""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from . import experiment_io, simulation
else:
    import experiment_io
    import simulation


class TRSOCFiniteHorizonSolver:
    """Solve the discrete affine LQ problem in Eq. 63.

    The unscaled per-step cost adds (lambda/2) * ||u - u_ref||^2_W to
    the task cost, with u_ref = -K_ref @ x + k_ref and W = I / sigma_v^2.
    The returned gains implement u_k = -F_k @ x_k - f_k.
    """

    def __init__(self, env, nominal, Q, R, Qf, lam):
        self.env = env
        self.nominal = nominal
        self.Q = Q
        self.R = R
        self.Qf = Qf
        self.lam = lam

    def solve(self, horizon_steps: int):
        A, B = self.env.matrices()
        Q, R, Qf = self.Q, self.R, self.Qf
        K_ref = self.nominal.gain_matrix()
        penalty = (0.5 * self.lam / self.env.sigma_v**2) * np.eye(B.shape[1])

        Lxx = Q + K_ref.T @ penalty @ K_ref
        Lxu = K_ref.T @ penalty
        Luu = R + penalty

        # Only the quadratic and linear value terms affect the optimal gains.
        P = Qf
        q = -Qf @ self.nominal.ref.state_ref(horizon_steps * self.env.dt)
        gains = []
        offsets = []

        for k in reversed(range(horizon_steps)):
            t = k * self.env.dt
            x_ref = self.nominal.ref.state_ref(t)
            k_ref = self.nominal.affine_term(t)
            lx = -Q @ x_ref - Lxu @ k_ref
            lu = -penalty @ k_ref

            G = Luu + B.T @ P @ B
            G = 0.5 * (G + G.T)
            H = Lxu.T + B.T @ P @ A
            h = lu + B.T @ q
            F = np.linalg.solve(G, H)
            f = np.linalg.solve(G, h)

            P = Lxx + A.T @ P @ A - H.T @ F
            P = 0.5 * (P + P.T)
            q = lx + A.T @ q - H.T @ f
            gains.append(F)
            offsets.append(f)

        return gains[::-1], offsets[::-1]


def make_trsoc_controller(gains, offsets):
    def controller(k, t, x):
        return -gains[k] @ x - offsets[k]

    return controller


def run_experiment_1():
    env = simulation.DoubleIntegrator2D()
    ref = simulation.FigureEightReference()
    nominal = simulation.NominalTracker(ref)
    T = simulation.HORIZON
    N = int(T / env.dt)
    x0 = simulation.INITIAL_STATE.copy()
    Q, R = simulation.Q, simulation.R
    nominal_control = simulation.make_nominal_controller(nominal)

    def evaluate(controller, seed):
        return simulation.monte_carlo_metrics(
            env, ref, nominal_control, controller, Q, R, x0, N, n_rollouts=100, seed=seed
        )

    results = [{"label": "nominal", "lambda": np.nan, **evaluate(nominal_control, 123)}]
    for lam in simulation.LAMBDAS:
        solver = TRSOCFiniteHorizonSolver(env, nominal, Q, R, Qf=15.0 * Q, lam=lam)
        controller = make_trsoc_controller(*solver.solve(N))
        metrics = evaluate(controller, seed=456 + int(1000 * lam))
        results.append({"label": f"lambda={lam:g}", "lambda": lam, **metrics})

    return env, nominal, ref, x0, T, N, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiment_1_csv"),
        help="Directory for the CSV files (defaults to experiment_1_csv).",
    )
    args = parser.parse_args()
    env, _, ref, _, _, N, results = run_experiment_1()
    experiment_io.write_results(args.output_dir, results, env, ref, N)
    experiment_io.print_summary(results, args.output_dir)


if __name__ == "__main__":
    main()
