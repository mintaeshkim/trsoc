"""Learn reference dynamics from offline transitions and optimize affine TRSOC policies."""

import argparse
import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from . import experiment_io, simulation
else:
    import experiment_io
    import simulation


SEED = 7
DTYPE = torch.float32
DEVICE = "cpu"
LOGGER = logging.getLogger(__name__)


def collect_offline_data(env, nominal, horizon_steps, n_trajs, seed):
    """Collect time-stamped state transitions under the nominal tracker."""

    rng = np.random.default_rng(seed)
    controller = simulation.make_nominal_controller(nominal)
    states, next_states = [], []
    for _ in range(n_trajs):
        x0 = rng.uniform([-2.0, -1.5, -0.6, -0.6], [2.0, 1.5, 0.6, 0.6])
        rollout_rng = np.random.default_rng(int(rng.integers(0, 10_000_000)))
        xs, _ = env.rollout(x0, controller, horizon_steps, rollout_rng)
        states.append(xs[:-1])
        next_states.append(xs[1:])

    times = np.tile(np.arange(horizon_steps) * env.dt, n_trajs)
    return np.concatenate(states), times, np.concatenate(next_states)


class ReferenceDriftMLP(nn.Module):
    """Estimate reference acceleration from state and periodic time features."""

    def __init__(self, input_dim=8, hidden_dim=32, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features):
        return self.net(features)


def time_state_features(t, x, omega):
    wt = omega * t.unsqueeze(-1)
    return torch.cat(
        [x, torch.sin(wt), torch.cos(wt), torch.sin(2.0 * wt), torch.cos(2.0 * wt)],
        dim=-1,
    )


def train_reference_drift_model(
    states, times, next_states, env, omega,
    epochs=500, batch_size=256, lr=1e-3, weight_decay=1e-5,
):
    """Fit the acceleration MLP to (v_next - v) / dt and select by validation MSE."""

    features = time_state_features(
        torch.as_tensor(times, dtype=DTYPE, device=DEVICE),
        torch.as_tensor(states, dtype=DTYPE, device=DEVICE),
        omega,
    )
    acceleration = (next_states[:, 2:] - states[:, 2:]) / env.dt
    targets = torch.as_tensor(acceleration, dtype=DTYPE, device=DEVICE)

    indices = np.random.RandomState(SEED).permutation(len(states))
    split = int(0.8 * len(states))
    train_indices, val_indices = indices[:split], indices[split:]
    x_train, y_train = features[train_indices], targets[train_indices]
    x_val, y_val = features[val_indices], targets[val_indices]

    model = ReferenceDriftMLP().to(device=DEVICE, dtype=DTYPE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = None
    best_val = float("inf")
    stale = 0

    for _ in range(epochs):
        model.train()
        shuffled = torch.randperm(len(x_train), device=DEVICE)
        for batch in shuffled.split(batch_size):
            loss = (model(x_train[batch]) - y_train[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = (model(x_val) - y_val).square().mean().item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale == 50:
                break

    if best_state is None:
        raise RuntimeError("Reference training did not produce a finite validation loss.")
    model.load_state_dict(best_state)
    return model, best_val


class TimeVaryingAffinePolicy(nn.Module):
    """Apply the time-indexed feedback u_k = K_k @ x_k + b_k."""

    def __init__(self, horizon_steps, state_dim=4, action_dim=2):
        super().__init__()
        self.K = nn.Parameter(torch.zeros(horizon_steps, action_dim, state_dim, dtype=DTYPE))
        self.b = nn.Parameter(torch.zeros(horizon_steps, action_dim, dtype=DTYPE))

    def action(self, k, x):
        return torch.einsum("as,bs->ba", self.K[k], x) + self.b[k]


def reference_state_torch(ref, t):
    w = ref.omega
    s, c = torch.sin(w * t), torch.cos(w * t)
    return torch.stack([ref.a * s, ref.b * s * c, ref.a * w * c, ref.b * w * (c**2 - s**2)], dim=-1)


def trsoc_loss_mc(env, ref, ref_model, policy, x0_batch, noise_batch, Q_track, R_task, lam):
    """Differentiate through Euler–Maruyama rollouts for the objective in Eq. 64."""

    A, B = (torch.as_tensor(matrix, dtype=DTYPE, device=DEVICE) for matrix in env.matrices())
    W = (1.0 / env.sigma_v**2) * torch.eye(2, dtype=DTYPE, device=DEVICE)
    batch_size, N, _ = noise_batch.shape
    x = x0_batch
    total_task = torch.zeros(batch_size, dtype=DTYPE, device=DEVICE)
    total_dev = torch.zeros_like(total_task)

    for k in range(N):
        t = torch.full((batch_size,), k * env.dt, dtype=DTYPE, device=DEVICE)
        x_ref = reference_state_torch(ref, t)
        u = policy.action(k, x)
        u_ref = ref_model(time_state_features(t, x, ref.omega))

        error = x - x_ref
        delta = u - u_ref
        task = (
            torch.einsum("bi,ij,bj->b", error, Q_track, error)
            + torch.einsum("bi,ij,bj->b", u, R_task, u)
        )
        dev = torch.einsum("bi,ij,bj->b", delta, W, delta)
        total_task = total_task + env.dt * task
        total_dev = total_dev + env.dt * dev
        x = x @ A.T + u @ B.T + noise_batch[:, k, :]

    return (total_task + 0.5 * lam * total_dev).mean()


def sample_noise_batch(env, batch_size, horizon_steps, seed):
    rng = np.random.default_rng(seed)
    samples = env.noise_sample(rng, (batch_size, horizon_steps))
    return torch.as_tensor(samples, dtype=DTYPE, device=DEVICE)


def optimize_trsoc_policy(
    env, ref, ref_model, x0, horizon_steps, Q_track, R_task, lam,
    iters=700, batch_size=64, lr=5e-2,
):
    policy = TimeVaryingAffinePolicy(horizon_steps).to(DEVICE)
    with torch.no_grad():
        feedforward = np.array([ref.u_ff(k * env.dt) for k in range(horizon_steps)])
        policy.b.copy_(torch.as_tensor(feedforward, dtype=DTYPE, device=DEVICE))

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    x0_batch = torch.as_tensor(x0, dtype=DTYPE, device=DEVICE).expand(batch_size, -1)
    Q = torch.as_tensor(Q_track, dtype=DTYPE, device=DEVICE)
    R = torch.as_tensor(R_task, dtype=DTYPE, device=DEVICE)
    best_state = None
    best_loss = float("inf")

    for it in range(iters):
        noise = sample_noise_batch(env, batch_size, horizon_steps, seed=SEED + 1000 + it)
        loss = trsoc_loss_mc(env, ref, ref_model, policy, x0_batch, noise, Q, R, lam)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()

        # Retain the post-update checkpoint using this iteration's sampled loss.
        sampled_loss = loss.item()
        if sampled_loss < best_loss:
            best_loss = sampled_loss
            best_state = deepcopy(policy.state_dict())

    if best_state is None:
        raise RuntimeError(f"Policy optimization did not produce a finite loss for lambda={lam:g}.")
    policy.load_state_dict(best_state)
    return policy


def make_policy_controller(policy):
    def controller(k, t, x):
        with torch.no_grad():
            state = torch.as_tensor(x[None, :], dtype=DTYPE, device=DEVICE)
            return policy.action(k, state)[0].numpy()

    return controller


def make_learned_reference_controller(model, omega):
    def controller(k, t, x):
        with torch.no_grad():
            state = torch.as_tensor(x[None, :], dtype=DTYPE, device=DEVICE)
            time = torch.tensor([t], dtype=DTYPE, device=DEVICE)
            return model(time_state_features(time, state, omega))[0].numpy()

    return controller


def save_fit_quality_csv(env, ref, nominal, model, horizon_steps, path):
    """Compare accelerations on the desired tracking trajectory (Fig. 4)."""

    learned = make_learned_reference_controller(model, ref.omega)
    rows = []
    for k in range(horizon_steps):
        t = k * env.dt
        x_ref = ref.state_ref(t)
        rows.append((k, t, *nominal.control(t, x_ref), *learned(k, t, x_ref)))
    experiment_io.write_csv(path, ("k", "t", "true_ax", "true_ay", "pred_ax", "pred_ay"), rows)


def run_experiment(quick=False):
    torch.manual_seed(SEED)
    env = simulation.DoubleIntegrator2D()
    ref = simulation.FigureEightReference()
    nominal = simulation.NominalTracker(ref)
    T = simulation.HORIZON
    N = int(T / env.dt)
    x0 = simulation.INITIAL_STATE.copy()
    Q, R = simulation.Q, simulation.R

    n_trajs, epochs, iterations, n_rollouts = (12, 3, 5, 4) if quick else (120, 500, 700, 100)
    data = collect_offline_data(env, nominal, N, n_trajs=n_trajs, seed=111)
    LOGGER.info("Fitting reference acceleration to %d transitions", len(data[0]))
    ref_model, val_mse = train_reference_drift_model(*data, env, ref.omega, epochs=epochs)
    ref_model.eval().requires_grad_(False)
    ref_model.zero_grad(set_to_none=True)

    nominal_control = simulation.make_nominal_controller(nominal)
    learned_control = make_learned_reference_controller(ref_model, ref.omega)

    def evaluate(controller, seed):
        return simulation.monte_carlo_metrics(
            env, ref, learned_control, controller, Q, R, x0, N, n_rollouts, seed
        )

    results = [
        {"label": "nominal_data_gen", "lambda": np.nan, **evaluate(nominal_control, 222)},
        {"label": "learned_ref", "lambda": np.nan, **evaluate(learned_control, 333)},
    ]
    for lam in simulation.LAMBDAS:
        LOGGER.info("Optimizing and evaluating lambda=%g", lam)
        policy = optimize_trsoc_policy(env, ref, ref_model, x0, N, Q, R, lam, iters=iterations)
        metrics = evaluate(make_policy_controller(policy), seed=444 + int(1000 * lam))
        results.append({"label": f"lambda={lam:g}", "lambda": lam, **metrics})

    return env, ref, nominal, ref_model, x0, T, N, results, val_mse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        help="Directory for the CSV files (defaults to experiment_2_csv or experiment_2_quick).",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Use fewer data rollouts, training steps and evaluations."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    default_dir = "experiment_2_quick" if args.quick else "experiment_2_csv"
    output_dir = args.output_dir or Path(default_dir)

    env, ref, nominal, model, x0, T, N, results, val_mse = run_experiment(quick=args.quick)
    experiment_io.write_results(output_dir, results, env, ref, N)
    save_fit_quality_csv(env, ref, nominal, model, N, output_dir / "fit_quality.csv")
    (output_dir / "meta.txt").write_text(
        f"validation_mse,{val_mse}\nT,{T}\nN,{N}\nx0,{x0.tolist()}\n", encoding="utf-8"
    )
    print(f"Reference validation MSE = {val_mse:.6f}")
    experiment_io.print_summary(results, output_dir)


if __name__ == "__main__":
    main()
