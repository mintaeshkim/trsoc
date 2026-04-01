from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator


plt.rcParams.update(
    {
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "font.family": "monospace",
        "font.size": 18,
        "axes.titlesize": 18,
        "axes.labelsize": 18,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "legend.frameon": False,
        "lines.linewidth": 3.0,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "grid.linewidth": 1.0,
    }
)


ROBUST_BLUE = "#598BE7"
SAFE_GRAY = "#878787"
SAC_GRAY = "#5E5E5E"
BOUNDARY_GRAY = "#CFCFCF"


def apply_serif_ticks(ax):
    for label in ax.get_xticklabels():
        label.set_fontfamily("DejaVu Serif")
    for label in ax.get_yticklabels():
        label.set_fontfamily("DejaVu Serif")


def style_axes(ax):
    ax.grid(True, alpha=0.25)
    apply_serif_ticks(ax)


def format_lambda_label(label: str) -> str:
    if label == "learned_ref":
        return "Learned ref."
    if label == "nominal_data_gen":
        return "Nominal"
    if label.startswith("lambda="):
        val_str = label.split("=", 1)[1]
        val = float(val_str)
        if val == 0:
            return r"$\lambda=0$"
        if val < 1e-2:
            exp = int(np.round(np.log10(val)))
            if np.isclose(val, 10 ** exp):
                return rf"$\lambda=10^{{{exp}}}$"
        return rf"$\lambda={val:g}$"
    return label


def plot_fit_quality(fit_df: pd.DataFrame, save_path: str | Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3), sharex=True, gridspec_kw={"hspace": 0.16})

    axes[0].plot(fit_df["t"], fit_df["true_ax"], color=SAFE_GRAY, linewidth=3.0, label="True nominal $a$")
    axes[0].plot(fit_df["t"], fit_df["pred_ax"], color=ROBUST_BLUE, linewidth=3.0, linestyle="--", label="Learned reference $a$")
    axes[0].set_ylabel("$a_x$")
    axes[0].set_xlabel("Time")
    style_axes(axes[0])

    axes[1].plot(fit_df["t"], fit_df["true_ay"], color=SAFE_GRAY, linewidth=3.0, label="True nominal $a_y$")
    axes[1].plot(fit_df["t"], fit_df["pred_ay"], color=ROBUST_BLUE, linewidth=3.0, linestyle="--", label="Learned ref. $a_y$")
    axes[1].set_ylabel("$a_y$")
    axes[1].set_xlabel("Time")
    style_axes(axes[1])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, handlelength=2.8, columnspacing=1.6)

    axes[0].xaxis.set_major_locator(MultipleLocator(1.0))
    axes[0].yaxis.set_major_locator(MultipleLocator(1.0))
    axes[1].xaxis.set_major_locator(MultipleLocator(1.0))
    axes[1].yaxis.set_major_locator(MultipleLocator(1.0))

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(summary: pd.DataFrame, save_path: str | Path):
    summary = summary.copy()
    learned_ref = summary[summary["label"] == "learned_ref"]
    nominal = summary[summary["label"] == "nominal_data_gen"]
    others = summary[summary["label"].str.startswith("lambda=")].copy().sort_values("dev_mean")

    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    if not nominal.empty:
        ax.scatter(nominal["dev_mean"], nominal["task_mean"], s=75, marker="^", color=SAC_GRAY, label="Nominal", zorder=3)
    if not learned_ref.empty:
        ax.scatter(learned_ref["dev_mean"], learned_ref["task_mean"], s=75, marker="s", color=SAFE_GRAY, label="Learned", zorder=3)

    ax.plot(
        others["dev_mean"],
        others["task_mean"],
        color=ROBUST_BLUE,
        linewidth=3.0,
        marker="o",
        markersize=5.0,
        markeredgewidth=1.0,
        fillstyle="none",
        label="TRSOC",
        zorder=2,
    )

    text_offset = [(10, 0), (10, 0), (7, 7), (4, 8), (-30, 10), (0, 8)]

    for i, (_, row) in enumerate(others.iterrows()):
        ax.annotate(
            format_lambda_label(row["label"]),
            (row["dev_mean"], row["task_mean"]),
            fontsize=14,
            xytext=text_offset[i],
            textcoords="offset points",
        )

    ax.set_xlabel("Deviation metric")
    ax.set_ylabel("Task cost")
    style_axes(ax)
    ax.legend(loc="best")

    fig.tight_layout()
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sweep(summary: pd.DataFrame, save_path: str | Path):
    filtered = summary[summary["label"].str.startswith("lambda=")].copy().sort_values("lambda")

    fig, ax1 = plt.subplots(figsize=(6.4, 4.8))
    l1 = ax1.semilogx(
        filtered["lambda"],
        filtered["task_mean"],
        color=ROBUST_BLUE,
        marker="o",
        markersize=5.0,
        markeredgewidth=1.0,
        fillstyle="none",
        linewidth=3.0,
        label="Task cost",
    )
    ax1.set_xlabel(r"$\lambda$")
    ax1.set_ylabel("Task cost")
    style_axes(ax1)

    ax2 = ax1.twinx()
    l2 = ax2.semilogx(
        filtered["lambda"],
        filtered["dev_mean"],
        color=SAFE_GRAY,
        marker="s",
        markersize=5.0,
        markeredgewidth=1.0,
        fillstyle="none",
        linewidth=3.0,
        label="Deviation metric",
    )
    ax2.set_ylabel("Deviation metric")
    apply_serif_ticks(ax2)

    handles = l1 + l2
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc=(0.05, 0.84))

    fig.tight_layout()
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=500, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory_overlay(reference: pd.DataFrame, rollouts: pd.DataFrame, save_path: str | Path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))

    ax.plot(reference["px_ref"], reference["py_ref"], linewidth=3.0, color=BOUNDARY_GRAY, label="Desired trajectory")

    style_map = {
        "learned_ref": dict(color=SAFE_GRAY, linestyle="-", label="Learned"),
        "lambda=0": dict(color=SAC_GRAY, linestyle="-", label=r"TRSOC ($\lambda=0$)"),
        "lambda=0.1": dict(color=ROBUST_BLUE, linestyle="-", label=r"TRSOC ($\lambda=0.1$)"),
    }

    for raw_label, style in style_map.items():
        df = rollouts[rollouts["label"] == raw_label]
        if not df.empty:
            ax.plot(df["px"], df["py"], linewidth=3.0, color=style["color"], linestyle=style["linestyle"], label=style["label"])

    ax.set_xlabel(r"$p_x$")
    ax.set_ylabel(r"$p_y$")
    ax.axis("equal")
    style_axes(ax)
    ax.legend(loc="best")

    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    fig.tight_layout()
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_control_and_mismatch(rollouts: pd.DataFrame, save_path: str | Path):
    wanted = {
        "learned_ref": ("Learned ref.", SAFE_GRAY),
        "lambda=0": (r"TRSOC ($\lambda=0$)", SAC_GRAY),
        "lambda=0.1": (r"TRSOC ($\lambda=0.1$)", ROBUST_BLUE),
        "lambda=10": (r"TRSOC ($\lambda=10$)", BOUNDARY_GRAY),
    }

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw={"hspace": 0.16})

    for raw_label, (display_label, color) in wanted.items():
        df = rollouts[(rollouts["label"] == raw_label) & (rollouts["u_norm"].notna())].copy()
        if df.empty:
            continue
        axes[0].plot(df["t"], df["u_norm"], linewidth=2.3, color=color, label=display_label)
        axes[1].plot(df["t"], df["mismatch"], linewidth=2.3, color=color, label=display_label)

    axes[0].set_ylabel(r"$\|u_t\|$")
    axes[0].set_title("Control magnitude")
    style_axes(axes[0])

    axes[1].set_ylabel("Mismatch")
    axes[1].set_xlabel("Time")
    axes[1].set_title(r"$\|\Sigma_v^{-1}(u-\hat a_0)\|^2$ surrogate")
    style_axes(axes[1])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, handlelength=2.8, columnspacing=1.6)

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_path = Path(save_path)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    data_dir = Path("experiment_2_csv")
    fig_dir = data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(data_dir / "summary.csv")
    reference = pd.read_csv(data_dir / "reference.csv")
    rollouts = pd.read_csv(data_dir / "rollouts.csv")
    fit_df = pd.read_csv(data_dir / "fit_quality.csv")

    plot_fit_quality(fit_df, fig_dir / "experiment_2_fit_quality.png")
    plot_pareto(summary, fig_dir / "experiment_2_pareto.png")
    plot_lambda_sweep(summary, fig_dir / "experiment_2_lambda_sweep.png")
    plot_trajectory_overlay(reference, rollouts, fig_dir / "experiment_2_trajectory_overlay.png")
    plot_control_and_mismatch(rollouts, fig_dir / "experiment_2_control_mismatch.png")

    print(f"Saved figures to: {fig_dir.resolve()}")
    print(f"  - {fig_dir / 'experiment_2_fit_quality.png'}")
    print(f"  - {fig_dir / 'experiment_2_pareto.png'}")
    print(f"  - {fig_dir / 'experiment_2_lambda_sweep.png'}")
    print(f"  - {fig_dir / 'experiment_2_trajectory_overlay.png'}")
    print(f"  - {fig_dir / 'experiment_2_control_mismatch.png'}")


if __name__ == "__main__":
    main()
