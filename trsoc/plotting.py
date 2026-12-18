"""Render the paper figures and diagnostic plots from experiment CSV files."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, MultipleLocator


STYLE = {
    "figure.dpi": 220,
    "font.family": "monospace",
    "font.size": 18,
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
    "grid.alpha": 0.25,
}

TRSOC_BLUE = "#598BE7"
REFERENCE_GRAY = "#878787"
UNREGULARIZED_GRAY = "#5E5E5E"
TARGET_GRAY = "#CFCFCF"
BASELINES = {
    "nominal": ("Nominal", REFERENCE_GRAY, "s"),
    "nominal_data_gen": ("Nominal", UNREGULARIZED_GRAY, "^"),
    "learned_ref": ("Learned", REFERENCE_GRAY, "s"),
}


def style_axes(ax):
    ax.grid(True, alpha=0.25)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily("DejaVu Serif")


def save_figure(fig, path, dpi=220):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def format_lambda(weight):
    if 0 < weight < 1e-2:
        exponent = round(np.log10(weight))
        if np.isclose(weight, 10.0**exponent):
            return rf"$\lambda=10^{{{exponent}}}$"
    return rf"$\lambda={weight:g}$"


def plot_pareto(summary, save_path):
    sweep = summary[summary["lambda"].notna()].sort_values("dev_mean")
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    for key, (label, color, marker) in BASELINES.items():
        baseline = summary[summary["label"] == key]
        if not baseline.empty:
            ax.scatter(
                baseline["dev_mean"], baseline["task_mean"],
                s=70, marker=marker, color=color, label=label, zorder=3,
            )

    ax.plot(
        sweep["dev_mean"], sweep["task_mean"], color=TRSOC_BLUE, marker="o",
        markersize=5, markeredgewidth=1, fillstyle="none", label="TRSOC", zorder=2,
    )

    offsets = {10.0: (10, 0), 1.0: (10, 0), 0.1: (7, 7), 0.01: (4, 8), 0.001: (-8, 10), 0.0: (0, 8)}
    points = sweep[["lambda", "dev_mean", "task_mean"]]
    for weight, deviation, task in points.itertuples(index=False, name=None):
        ax.annotate(
            format_lambda(weight), (deviation, task),
            fontsize=14, xytext=offsets.get(weight, (6, 6)), textcoords="offset points",
            ha="right" if weight == 1e-3 else "left",
        )

    ax.set(xlabel="Deviation metric", ylabel="Task cost")
    style_axes(ax)
    ax.legend(loc="best")
    fig.tight_layout()
    save_figure(fig, save_path, dpi=500)


def plot_lambda_sweep(summary, save_path):
    # The log-scale sweep covers positive weights. The Pareto plot includes zero.
    sweep = summary[summary["lambda"] > 0].sort_values("lambda")
    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    task = ax.semilogx(
        sweep["lambda"], sweep["task_mean"], color=TRSOC_BLUE, marker="o",
        markersize=5, markeredgewidth=1, fillstyle="none", label="Task cost",
    )
    ax.set(xlabel=r"$\lambda$", ylabel="Task cost")
    style_axes(ax)

    other = ax.twinx()
    deviation = other.semilogx(
        sweep["lambda"], sweep["dev_mean"], color=REFERENCE_GRAY, marker="s",
        markersize=5, markeredgewidth=1, fillstyle="none", label="Deviation metric",
    )
    other.set_ylabel("Deviation metric")
    for tick in other.get_yticklabels():
        tick.set_fontfamily("DejaVu Serif")

    handles = task + deviation
    ax.legend(handles=handles, loc="upper center")
    fig.tight_layout()
    save_figure(fig, save_path, dpi=500)


def policy_styles(baseline):
    label, color, _ = BASELINES[baseline]
    return {
        baseline: (label, color),
        "lambda=0": (r"TRSOC ($\lambda=0$)", UNREGULARIZED_GRAY),
        "lambda=0.1": (r"TRSOC ($\lambda=0.1$)", TRSOC_BLUE),
    }


def plot_trajectory_overlay(reference, rollouts, baseline, save_path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot(reference["px_ref"], reference["py_ref"], color=TARGET_GRAY, label="Desired trajectory")

    for key, (label, color) in policy_styles(baseline).items():
        selected = rollouts[rollouts["label"] == key]
        if not selected.empty:
            ax.plot(selected["px"], selected["py"], color=color, label=label)

    ax.set(xlabel=r"$p_x$", ylabel=r"$p_y$")
    ax.axis("equal")
    style_axes(ax)
    ax.legend(loc="best")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
    fig.tight_layout()
    save_figure(fig, save_path)


def plot_control_and_mismatch(rollouts, baseline, save_path):
    controls = rollouts[rollouts["u_norm"].notna()]
    styles = policy_styles(baseline)
    styles["lambda=10"] = (r"TRSOC ($\lambda=10$)", TARGET_GRAY)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, layout="constrained")

    for key, (label, color) in styles.items():
        selected = controls[controls["label"] == key]
        if not selected.empty:
            axes[0].plot(selected["t"], selected["u_norm"], color=color, label=label, linewidth=2.3)
            axes[1].plot(selected["t"], selected["mismatch"], color=color, linewidth=2.3)

    axes[0].set(ylabel=r"$\|u_k\|$", title="Control magnitude")
    axes[1].set(xlabel="Time", ylabel="Mismatch", title="Instantaneous weighted drift mismatch")
    for ax in axes:
        style_axes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    save_figure(fig, save_path)


def plot_fit_quality(fit, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
    for ax, axis in zip(axes, "xy"):
        ax.plot(fit["t"], fit[f"true_a{axis}"], color=REFERENCE_GRAY, label="Nominal acceleration")
        ax.plot(
            fit["t"], fit[f"pred_a{axis}"], "--", color=TRSOC_BLUE, label="Learned acceleration",
        )
        ax.set(xlabel="Time", ylabel=rf"$a_{axis}$")
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        style_axes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(fig, save_path, dpi=500)


def main(experiment):
    parser = argparse.ArgumentParser(description=f"Plot Experiment {experiment} from its CSV files.")
    default_dir = Path(f"experiment_{experiment}_csv")
    parser.add_argument(
        "--data-dir", type=Path, default=default_dir, help=f"CSV directory (defaults to {default_dir})."
    )
    data_dir = parser.parse_args().data_dir

    summary = pd.read_csv(data_dir / "summary.csv")
    reference = pd.read_csv(data_dir / "reference.csv")
    rollouts = pd.read_csv(data_dir / "rollouts.csv")
    fit = pd.read_csv(data_dir / "fit_quality.csv") if experiment == 2 else None
    baseline = "nominal" if experiment == 1 else "learned_ref"

    fig_dir = data_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"experiment_{experiment}"
    plt.switch_backend("Agg")
    with plt.rc_context(STYLE):
        plot_pareto(summary, fig_dir / f"{prefix}_pareto.png")
        plot_lambda_sweep(summary, fig_dir / f"{prefix}_lambda_sweep.png")
        plot_trajectory_overlay(reference, rollouts, baseline, fig_dir / f"{prefix}_trajectory_overlay.png")
        plot_control_and_mismatch(rollouts, baseline, fig_dir / f"{prefix}_control_mismatch.png")
        if fit is not None:
            plot_fit_quality(fit, fig_dir / f"{prefix}_fit_quality.png")

    print(f"Saved figures in {fig_dir.resolve()}")
