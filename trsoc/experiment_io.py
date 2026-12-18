"""Write the shared experiment CSV files consumed by the plotting scripts."""

import csv

import numpy as np


METRIC_COLUMNS = (
    "task_mean", "task_std", "dev_mean", "dev_std", "effort_mean", "effort_std"
)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_results(output_dir, results, env, ref, horizon_steps):
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "summary.csv",
        ("label", "lambda", *METRIC_COLUMNS),
        (
            (result["label"], lambda_value(result), *(result[key] for key in METRIC_COLUMNS))
            for result in results
        ),
    )
    times = (k * env.dt for k in range(horizon_steps + 1))
    write_csv(
        output_dir / "reference.csv",
        ("k", "t", "px_ref", "py_ref", "vx_ref", "vy_ref"),
        ((k, t, *ref.state_ref(t)) for k, t in enumerate(times)),
    )
    write_csv(
        output_dir / "rollouts.csv",
        ("label", "lambda", "k", "t", "px", "py", "vx", "vy", "ux", "uy", "u_norm", "mismatch"),
        rollout_rows(results, env.dt),
    )


def lambda_value(result):
    weight = result["lambda"]
    return "" if np.isnan(weight) else weight


def rollout_rows(results, dt):
    for result in results:
        label, weight = result["label"], lambda_value(result)
        rollout = result["sample_rollout"]
        states, controls = rollout["xs"], rollout["us"]
        for k, (u, mismatch) in enumerate(zip(controls, rollout["mismatch_ts"], strict=True)):
            yield label, weight, k, k * dt, *states[k], *u, float(np.linalg.norm(u)), mismatch

        k = len(controls)
        yield label, weight, k, k * dt, *states[k], "", "", "", ""


def print_summary(results, output_dir):
    for result in results:
        print(
            f"{result['label']:>16} | "
            f"task = {result['task_mean']:.3f} ± {result['task_std']:.3f} | "
            f"dev = {result['dev_mean']:.3f} ± {result['dev_std']:.3f} | "
            f"effort = {result['effort_mean']:.3f} ± {result['effort_std']:.3f}"
        )
    print(f"\nSaved CSV files in {output_dir.resolve()}")
