import math
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


# ============================================================
# Reproducibility / device
# ============================================================

SEED = 7
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cpu"
DTYPE = torch.float32


# ============================================================
# Reference tracking target
# ============================================================

@dataclass
class FigureEightReference:
    a: float = 1.5
    b: float = 1.0
    omega: float = 1.0

    def state_ref(self, t: float) -> np.ndarray:
        w = self.omega
        s = np.sin(w * t)
        c = np.cos(w * t)

        px = self.a * s
        py = self.b * s * c
        vx = self.a * w * c
        vy = self.b * w * (c**2 - s**2)

        return np.array([px, py, vx, vy], dtype=np.float64)

    def u_ff(self, t: float) -> np.ndarray:
        w = self.omega
        s = np.sin(w * t)

        ax = -self.a * (w**2) * s
        ay = -2.0 * self.b * (w**2) * np.sin(2.0 * w * t)

        return np.array([ax, ay], dtype=np.float64)


# ============================================================
# Nominal controller (used only to generate offline data)
# ============================================================

@dataclass
class NominalTracker:
    ref: FigureEightReference
    kp: float = 2.0
    kd: float = 1.0

    def control(self, t: float, x: np.ndarray) -> np.ndarray:
        xref = self.ref.state_ref(t)
        p = x[:2]
        v = x[2:]
        pref = xref[:2]
        vref = xref[2:]
        uff = self.ref.u_ff(t)
        u = uff - self.kp * (p - pref) - self.kd * (v - vref)
        return u.astype(np.float64)


# ============================================================
# Stochastic double integrator
# ============================================================

@dataclass
class DoubleIntegrator2D:
    dt: float = 0.05
    sigma_p: float = 0.05
    sigma_v: float = 0.20

    def matrices_np(self):
        dt = self.dt
        A = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        B = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [dt,  0.0],
            [0.0, dt ],
        ], dtype=np.float64)
        return A, B

    def matrices_torch(self):
        A, B = self.matrices_np()
        return (
            torch.tensor(A, dtype=DTYPE, device=DEVICE),
            torch.tensor(B, dtype=DTYPE, device=DEVICE),
        )

    def noise_sample_np(self, rng: np.random.Generator) -> np.ndarray:
        dt = self.dt
        wp = rng.standard_normal(2) * self.sigma_p * np.sqrt(dt)
        wv = rng.standard_normal(2) * self.sigma_v * np.sqrt(dt)
        return np.array([wp[0], wp[1], wv[0], wv[1]], dtype=np.float64)

    def rollout_np(self, x0, controller, horizon_steps, rng):
        A, B = self.matrices_np()
        xs = [x0.copy()]
        us = []

        for k in range(horizon_steps):
            t = k * self.dt
            x = xs[-1]
            u = controller(k, t, x)
            w = self.noise_sample_np(rng)
            x_next = A @ x + B @ u + w
            xs.append(x_next)
            us.append(u)

        return np.array(xs), np.array(us)


# ============================================================
# Offline data generation
# ============================================================

def collect_offline_data(env, nominal, horizon_steps, n_trajs, seed):
    """
    Collects transitions from the nominal controller.
    Returns transition tuples (t_k, x_k, x_{k+1}) for learning the reference drift.
    """
    rng = np.random.default_rng(seed)

    X = []
    Tvals = []
    Xnext = []

    for _ in range(n_trajs):
        x0 = np.array([
            rng.uniform(-2.0, 2.0),
            rng.uniform(-1.5, 1.5),
            rng.uniform(-0.6, 0.6),
            rng.uniform(-0.6, 0.6),
        ], dtype=np.float64)

        rr = np.random.default_rng(int(rng.integers(0, 10_000_000)))
        xs, us = env.rollout_np(x0, lambda k, t, x: nominal.control(t, x), horizon_steps, rr)

        for k in range(horizon_steps):
            X.append(xs[k])
            Tvals.append(k * env.dt)
            Xnext.append(xs[k + 1])

    return (
        np.asarray(X, dtype=np.float64),
        np.asarray(Tvals, dtype=np.float64),
        np.asarray(Xnext, dtype=np.float64),
    )


# ============================================================
# Learned reference drift model
#   We learn the unknown acceleration component a0(t,x)
#   and define:
#       f0_hat(t,x) = [v ; a0_hat(t,x)]
# ============================================================

class ReferenceDriftMLP(nn.Module):
    """
    Approximates the unknown acceleration component a0(t,x) in
        f0_hat(t,x) = [v ; a0_hat(t,x)].
    Input features:
        [p_x, p_y, v_x, v_y, sin(wt), cos(wt), sin(2wt), cos(2wt)]
    Output:
        a0_hat(t,x) in R^2
    """
    def __init__(self, input_dim=8, hidden_dim=32, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z):
        return self.net(z)


def make_time_state_features_torch(t_scalar: torch.Tensor, x: torch.Tensor, omega: float):
    if t_scalar.ndim == x.ndim - 1:
        t_scalar = t_scalar.unsqueeze(-1)
    wt = omega * t_scalar
    return torch.cat(
        [
            x,
            torch.sin(wt),
            torch.cos(wt),
            torch.sin(2.0 * wt),
            torch.cos(2.0 * wt),
        ],
        dim=-1,
    )


def make_time_state_features_np(t_scalar: float, x: np.ndarray, omega: float):
    wt = omega * t_scalar
    return np.concatenate([
        x,
        np.array([
            np.sin(wt),
            np.cos(wt),
            np.sin(2.0 * wt),
            np.cos(2.0 * wt),
        ], dtype=np.float64),
    ])


def train_reference_drift_model(X, Tvals, Xnext, env, omega, epochs=500, batch_size=256, lr=1e-3, weight_decay=1e-5):
    """
    Learns the unknown acceleration component of the reference drift.

    For the double integrator:
        x_{k+1} - x_k ≈ f0(t_k, x_k) dt + noise
    and the nontrivial part is the acceleration block:
        a0(t_k, x_k) ≈ (v_{k+1} - v_k) / dt
    """
    dt = env.dt

    # Target = unknown acceleration drift component
    Y = (Xnext[:, 2:] - X[:, 2:]) / dt

    n = X.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)

    n_train = int(0.8 * n)
    tr_idx = idx[:n_train]
    va_idx = idx[n_train:]

    Xtr = torch.tensor(X[tr_idx], dtype=DTYPE, device=DEVICE)
    Ttr = torch.tensor(Tvals[tr_idx], dtype=DTYPE, device=DEVICE)
    Ytr = torch.tensor(Y[tr_idx], dtype=DTYPE, device=DEVICE)

    Xva = torch.tensor(X[va_idx], dtype=DTYPE, device=DEVICE)
    Tva = torch.tensor(Tvals[va_idx], dtype=DTYPE, device=DEVICE)
    Yva = torch.tensor(Y[va_idx], dtype=DTYPE, device=DEVICE)

    model = ReferenceDriftMLP(input_dim=8, hidden_dim=32, output_dim=2).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_val = float("inf")
    patience = 50
    stale = 0

    for _ in range(epochs):
        model.train()

        perm = torch.randperm(Xtr.shape[0], device=DEVICE)
        Xtr_e = Xtr[perm]
        Ttr_e = Ttr[perm]
        Ytr_e = Ytr[perm]

        for i in range(0, Xtr.shape[0], batch_size):
            xb = Xtr_e[i:i + batch_size]
            tb = Ttr_e[i:i + batch_size]
            yb = Ytr_e[i:i + batch_size]

            feats = make_time_state_features_torch(tb, xb, omega)
            pred = model(feats)
            loss = torch.mean((pred - yb) ** 2)

            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            feats_va = make_time_state_features_torch(Tva, Xva, omega)
            pred_va = model(feats_va)
            val_loss = torch.mean((pred_va - Yva) ** 2).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if stale >= patience:
            break

    model.load_state_dict(best_state)
    return model, best_val


def learned_reference_drift_torch(model, t_scalar, x, omega):
    """
    Returns:
        f0_hat(t,x) = [v ; a0_hat(t,x)]
    """
    feats = make_time_state_features_torch(t_scalar, x, omega)
    a0_hat = model(feats)
    v = x[..., 2:]
    return torch.cat([v, a0_hat], dim=-1)


def learned_reference_control_torch(model, t_scalar, x, omega):
    """
    For the double integrator, the unknown part of reference drift is acceleration,
    so the corresponding reference control surrogate is a0_hat(t,x).
    """
    feats = make_time_state_features_torch(t_scalar, x, omega)
    return model(feats)


# ============================================================
# Time-varying affine policy
#   u_k = K_k x_k + b_k
# ============================================================

class TimeVaryingAffinePolicy(nn.Module):
    def __init__(self, horizon_steps, state_dim=4, action_dim=2):
        super().__init__()
        self.K = nn.Parameter(torch.zeros(horizon_steps, action_dim, state_dim, dtype=DTYPE))
        self.b = nn.Parameter(torch.zeros(horizon_steps, action_dim, dtype=DTYPE))

    def action(self, k, x):
        return torch.einsum("as,bs->ba", self.K[k], x) + self.b[k]


# ============================================================
# Numerical TRSOC objective with learned reference drift
# ============================================================

def reference_state_torch(ref: FigureEightReference, t_scalar):
    if not torch.is_tensor(t_scalar):
        t_scalar = torch.tensor(t_scalar, dtype=DTYPE, device=DEVICE)
    w = ref.omega
    a = ref.a
    b = ref.b
    s = torch.sin(w * t_scalar)
    c = torch.cos(w * t_scalar)

    px = a * s
    py = b * s * c
    vx = a * w * c
    vy = b * w * (c**2 - s**2)

    return torch.stack([px, py, vx, vy], dim=-1)


def trsoc_loss_mc(
    env: DoubleIntegrator2D,
    ref: FigureEightReference,
    ref_model: nn.Module,
    policy: TimeVaryingAffinePolicy,
    x0_batch: torch.Tensor,
    noise_batch: torch.Tensor,
    Q_track: torch.Tensor,
    R_task: torch.Tensor,
    lam: float,
):
    """
    Monte Carlo objective for finite-horizon TRSOC with learned reference drift.
    """
    A, B = env.matrices_torch()
    dt = env.dt

    # We use the directly actuated / diffused velocity-noise geometry
    W = (1.0 / (env.sigma_v ** 2)) * torch.eye(2, dtype=DTYPE, device=DEVICE)

    batch_size, N, _ = noise_batch.shape
    x = x0_batch

    total_task = torch.zeros(batch_size, dtype=DTYPE, device=DEVICE)
    total_dev = torch.zeros(batch_size, dtype=DTYPE, device=DEVICE)

    for k in range(N):
        t = torch.full((batch_size,), k * dt, dtype=DTYPE, device=DEVICE)

        xref = reference_state_torch(ref, t)
        u = policy.action(k, x)

        # Learned reference drift:
        # f0_hat(t,x) = [v ; a0_hat(t,x)]
        # For double integrator:
        # f(x,u) = [v ; u]
        # so f - f0_hat = [0 ; u - a0_hat]
        uref_hat = learned_reference_control_torch(ref_model, t, x, ref.omega)

        e = x - xref
        d = u - uref_hat

        task_k = (
            torch.einsum("bi,ij,bj->b", e, Q_track, e)
            + torch.einsum("bi,ij,bj->b", u, R_task, u)
        )
        dev_k = torch.einsum("bi,ij,bj->b", d, W, d)

        total_task = total_task + task_k * dt
        total_dev = total_dev + dev_k * dt

        x = (x @ A.T) + (u @ B.T) + noise_batch[:, k, :]

    total = total_task + 0.5 * lam * total_dev
    return total.mean(), total_task.mean(), total_dev.mean()


def sample_noise_batch(env, batch_size, horizon_steps, seed):
    rng = np.random.default_rng(seed)
    arr = np.zeros((batch_size, horizon_steps, 4), dtype=np.float32)
    for b in range(batch_size):
        for k in range(horizon_steps):
            arr[b, k] = env.noise_sample_np(rng).astype(np.float32)
    return torch.tensor(arr, dtype=DTYPE, device=DEVICE)


def optimize_trsoc_policy(
    env,
    ref,
    ref_model,
    x0,
    horizon_steps,
    Q_track,
    R_task,
    lam,
    iters=700,
    batch_size=64,
    lr=5e-2,
):
    policy = TimeVaryingAffinePolicy(horizon_steps=horizon_steps).to(DEVICE)

    with torch.no_grad():
        for k in range(horizon_steps):
            t = k * env.dt
            uff = ref.u_ff(t)
            policy.b[k] += torch.tensor(uff, dtype=DTYPE, device=DEVICE)

    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    x0_batch = torch.tensor(np.repeat(x0[None, :], batch_size, axis=0), dtype=DTYPE, device=DEVICE)
    Q_t = torch.tensor(Q_track, dtype=DTYPE, device=DEVICE)
    R_t = torch.tensor(R_task, dtype=DTYPE, device=DEVICE)

    best_state = None
    best_loss = float("inf")

    for it in range(iters):
        noise_batch = sample_noise_batch(env, batch_size, horizon_steps, seed=SEED + 1000 + it)

        loss, _, _ = trsoc_loss_mc(
            env=env,
            ref=ref,
            ref_model=ref_model,
            policy=policy,
            x0_batch=x0_batch,
            noise_batch=noise_batch,
            Q_track=Q_t,
            R_task=R_t,
            lam=lam,
        )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()

        cur = float(loss.item())
        if cur < best_loss:
            best_loss = cur
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    policy.load_state_dict(best_state)
    return policy


# ============================================================
# Controllers / evaluation
# ============================================================

def make_policy_controller(policy_torch):
    def ctrl(k, t, x_np):
        with torch.no_grad():
            x = torch.tensor(x_np[None, :], dtype=DTYPE, device=DEVICE)
            u = policy_torch.action(k, x)[0].cpu().numpy()
        return u
    return ctrl


def make_learned_reference_controller(ref_model, omega):
    def ctrl(k, t, x_np):
        with torch.no_grad():
            x = torch.tensor(x_np[None, :], dtype=DTYPE, device=DEVICE)
            tt = torch.tensor([t], dtype=DTYPE, device=DEVICE)
            u = learned_reference_control_torch(ref_model, tt, x, omega)[0].cpu().numpy()
        return u
    return ctrl


def evaluate_rollout_metrics(
    env: DoubleIntegrator2D,
    ref: FigureEightReference,
    ref_model: nn.Module,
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
        xref = ref.state_ref(t)

        with torch.no_grad():
            xt = torch.tensor(x[None, :], dtype=DTYPE, device=DEVICE)
            tt = torch.tensor([t], dtype=DTYPE, device=DEVICE)
            uref_hat = learned_reference_control_torch(ref_model, tt, xt, ref.omega)[0].cpu().numpy()

        e = x - xref
        d = u - uref_hat

        task += (e.T @ Q_track @ e + u.T @ R_task @ u) * dt
        dev += (d.T @ W @ d) * dt
        effort += (u.T @ u) * dt
        mismatch_ts.append(float(d.T @ W @ d))

    return float(task), float(dev), float(effort), np.array(mismatch_ts)


def monte_carlo_metrics(
    env,
    ref,
    ref_model,
    controller_from_policy,
    Q_track,
    R_task,
    x0,
    horizon_steps,
    n_rollouts,
    seed,
):
    rng = np.random.default_rng(seed)

    task_vals = []
    dev_vals = []
    effort_vals = []
    saved = None

    for i in range(n_rollouts):
        rr = np.random.default_rng(int(rng.integers(0, 10_000_000)))
        xs, us = env.rollout_np(x0, controller_from_policy, horizon_steps, rr)
        task, dev, effort, mismatch_ts = evaluate_rollout_metrics(
            env, ref, ref_model, xs, us, Q_track, R_task
        )
        task_vals.append(task)
        dev_vals.append(dev)
        effort_vals.append(effort)

        if i == 0:
            saved = {"xs": xs, "us": us, "mismatch_ts": mismatch_ts}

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
# Main experiment
# ============================================================

def run_experiment():
    env = DoubleIntegrator2D(dt=0.05, sigma_p=0.05, sigma_v=0.20)
    ref = FigureEightReference(a=1.5, b=1.0, omega=1.0)
    nominal = NominalTracker(ref=ref, kp=2.0, kd=1.0)

    T = 6.28
    N = int(T / env.dt)
    x0 = np.array([1.8, -0.2, 0.0, 0.0], dtype=np.float64)

    Q_track = np.diag([8.0, 8.0, 1.5, 1.5]).astype(np.float64)
    R_task = (0.05 * np.eye(2)).astype(np.float64)

    lambdas = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

    # --------------------------------------------------------
    # Step 1: offline data from nominal controller
    # --------------------------------------------------------
    X_data, T_data, Xnext_data = collect_offline_data(
        env=env,
        nominal=nominal,
        horizon_steps=N,
        n_trajs=120,
        seed=111,
    )

    # --------------------------------------------------------
    # Step 2: learn reference drift f0 via its unknown acceleration block
    # --------------------------------------------------------
    ref_model, val_mse = train_reference_drift_model(
        X_data,
        T_data,
        Xnext_data,
        env=env,
        omega=ref.omega,
        epochs=500,
        batch_size=256,
        lr=1e-3,
        weight_decay=1e-5,
    )
    ref_model.eval()

    # --------------------------------------------------------
    # Controllers
    # --------------------------------------------------------
    nominal_ctrl = lambda k, t, x: nominal.control(t, x)
    learned_ref_ctrl = make_learned_reference_controller(ref_model, ref.omega)

    results = []

    # original nominal controller
    nominal_metrics = monte_carlo_metrics(
        env, ref, ref_model, nominal_ctrl,
        Q_track, R_task, x0, N, 100, 222
    )
    results.append({
        "label": "nominal_data_gen",
        "lambda": np.nan,
        **nominal_metrics,
        "controller": nominal_ctrl,
    })

    # learned reference controller
    learned_ref_metrics = monte_carlo_metrics(
        env, ref, ref_model, learned_ref_ctrl,
        Q_track, R_task, x0, N, 100, 333
    )
    results.append({
        "label": "learned_ref",
        "lambda": np.nan,
        **learned_ref_metrics,
        "controller": learned_ref_ctrl,
    })

    # --------------------------------------------------------
    # Step 3: TRSOC with learned reference drift
    # --------------------------------------------------------
    for lam in lambdas:
        policy = optimize_trsoc_policy(
            env=env,
            ref=ref,
            ref_model=ref_model,
            x0=x0,
            horizon_steps=N,
            Q_track=Q_track,
            R_task=R_task,
            lam=lam,
            iters=700,
            batch_size=64,
            lr=5e-2,
        )
        ctrl = make_policy_controller(policy)

        metrics = monte_carlo_metrics(
            env, ref, ref_model, ctrl,
            Q_track, R_task, x0, N, 100, 444 + int(1000 * lam)
        )

        results.append({
            "label": f"lambda={lam:g}",
            "lambda": lam,
            **metrics,
            "controller": ctrl,
            "policy_torch": policy,
        })

    return env, ref, nominal, ref_model, x0, T, N, results, val_mse


# ============================================================
# Plotting
# ============================================================

def plot_fit_quality(env, ref, nominal, ref_model, horizon_steps):
    t = np.arange(horizon_steps) * env.dt
    xref = np.array([ref.state_ref(tt) for tt in t])

    true_u = np.array([nominal.control(tt, xx) for tt, xx in zip(t, xref)])

    pred_u = []
    with torch.no_grad():
        for tt, xx in zip(t, xref):
            xt = torch.tensor(xx[None, :], dtype=DTYPE, device=DEVICE)
            tt_t = torch.tensor([tt], dtype=DTYPE, device=DEVICE)
            pred = learned_reference_control_torch(ref_model, tt_t, xt, ref.omega)[0].cpu().numpy()
            pred_u.append(pred)
    pred_u = np.array(pred_u)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True)
    axes[0].plot(t, true_u[:, 0], label="true nominal ax")
    axes[0].plot(t, pred_u[:, 0], "--", label="learned ref ax")
    axes[0].set_ylabel("x-accel")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(t, true_u[:, 1], label="true nominal ay")
    axes[1].plot(t, pred_u[:, 1], "--", label="learned ref ay")
    axes[1].set_ylabel("y-accel")
    axes[1].set_xlabel("time")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.suptitle("Learned reference drift fit along the reference trajectory")
    plt.tight_layout()


def plot_pareto(results):
    plt.figure(figsize=(6.0, 4.5))
    for r in results:
        if r["label"] in ["learned_ref", "nominal_data_gen"]:
            marker = "s" if r["label"] == "learned_ref" else "^"
            plt.scatter(r["dev_mean"], r["task_mean"], s=100, marker=marker, label=r["label"])
        else:
            plt.scatter(r["dev_mean"], r["task_mean"], s=80)
            plt.annotate(r["label"], (r["dev_mean"], r["task_mean"]), fontsize=8)

    xs = [r["dev_mean"] for r in results if r["label"].startswith("lambda=")]
    ys = [r["task_mean"] for r in results if r["label"].startswith("lambda=")]
    order = np.argsort(xs)
    plt.plot(np.array(xs)[order], np.array(ys)[order], linewidth=1.5)

    plt.xlabel("Deviation from learned reference")
    plt.ylabel("Task cost")
    plt.title("Data-driven reference: performance–deviation tradeoff")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()


def plot_lambda_sweep(results):
    filtered = [r for r in results if r["label"].startswith("lambda=")]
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
    ax2.set_ylabel("Deviation from learned reference")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    plt.title(r"Data-driven reference: $\lambda$-sweep")
    plt.tight_layout()


def plot_trajectory_overlay(env, ref, x0, N, results):
    plt.figure(figsize=(6.0, 5.5))

    tref = np.arange(N + 1) * env.dt
    xref = np.array([ref.state_ref(t) for t in tref])
    plt.plot(xref[:, 0], xref[:, 1], linewidth=2.5, label="desired trajectory")

    wanted = ["learned_ref", "lambda=0", "lambda=0.1"]

    for r in results:
        if r["label"] in wanted:
            rr = np.random.default_rng(999)
            xs, _ = env.rollout_np(x0, r["controller"], N, rr)
            plt.plot(xs[:, 0], xs[:, 1], linewidth=2.0, label=r["label"])

    plt.xlabel(r"$p_x$")
    plt.ylabel(r"$p_y$")
    plt.title("Trajectory interpolation with learned reference drift")
    plt.axis("equal")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()


def plot_control_and_mismatch(env, ref, ref_model, x0, N, results):
    wanted = ["learned_ref", "lambda=0", "lambda=0.1", "lambda=10"]
    t = np.arange(N) * env.dt

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)

    for r in results:
        if r["label"] in wanted:
            rr = np.random.default_rng(999)
            xs, us = env.rollout_np(x0, r["controller"], N, rr)
            _, _, _, mismatch_ts = evaluate_rollout_metrics(
                env, ref, ref_model, xs, us,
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
    axes[1].set_title(r"$\|\Sigma_v^{-1}(u-\hat a_0)\|^2$ surrogate")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    env, ref, nominal, ref_model, x0, T, N, results, val_mse = run_experiment()

    print("=== Data-driven reference experiment (learned drift f0) ===")
    print(f"validation MSE for learned reference drift component: {val_mse:.6f}")

    for r in results:
        print(
            f"{r['label']:>16s} | "
            f"task = {r['task_mean']:.3f} ± {r['task_std']:.3f} | "
            f"dev = {r['dev_mean']:.3f} ± {r['dev_std']:.3f} | "
            f"effort = {r['effort_mean']:.3f} ± {r['effort_std']:.3f}"
        )

    plot_fit_quality(env, ref, nominal, ref_model, N)
    plot_pareto(results)
    plot_lambda_sweep(results)
    plot_trajectory_overlay(env, ref, x0, N, results)
    plot_control_and_mismatch(env, ref, ref_model, x0, N, results)
    plt.show()