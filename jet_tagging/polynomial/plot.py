"""Reconstruct Figure 6 from per-seed metrics for the selected checkpoints."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

STYLES = {
    "raw": ("Baseline (Degree-3 Polynomial)", "#222222", "o", "-"),
    "so2": (r"$SO(2)$ average", "#0072B2", "s", "-"),
    "so3": (r"$SO(3)$ average", "#D55E00", "^", "-"),
    "boost_longitudinal": ("Longitudinal-boost average", "#009E73", "D", "--"),
    "boost_transverse": ("Transverse-boost average", "#CC79A7", "v", "--"),
    "exact_weyl": ("Exact Weyl", "#7B2CBF", "P", "-."),
    "invariant_logistic": ("Invariant logistic regression", "#8C564B", "X", "-"),
    "invariant_adam": ("Invariant Adam", "#56B4E9", "*", "-"),
}
PANELS = (
    ("calibrated_accuracy", "(a) Validation-threshold accuracy", "Accuracy"),
    ("auc", "(b) ROC AUC", "AUC"),
    ("rej30", "(c) Background rejection at 30% signal efficiency", r"Background rejection $1/\epsilon_b$"),
    ("rej50", "(d) Background rejection at 50% signal efficiency", r"Background rejection $1/\epsilon_b$"),
)


def interval(rows, metric):
    x = np.array([float(row[metric]) for row in rows])
    error = t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
    return x.mean(), x.mean() - error, x.mean() + error


def plot(metrics, output):
    groups = defaultdict(list)
    with metrics.open() as f:
        for row in csv.DictReader(f):
            if row["method"] in STYLES:
                groups[int(row["n_train"]), row["method"]].append(row)
    sizes = sorted({n for n, method in groups})
    if not sizes:
        raise ValueError("No Figure 6 measurements found")
    seeds = {row["seed"] for rows in groups.values() for row in rows}
    for n in sizes:
        for method in STYLES:
            rows = groups[n, method]
            if len(rows) != len(seeds) or {r["seed"] for r in rows} != seeds:
                raise ValueError(f"Missing or repeated seed for {method} at {n}")
    figure, axes = plt.subplots(2, 2, figsize=(12.4, 9.2), sharex=True)
    ticks = (256, 1024, 4096, 16384, 65536, 262144, 1_600_000)
    labels = [f"{size:,}" for size in ticks[:-1]] + ["1.6M"]
    for axis, (metric, title, ylabel) in zip(axes.flat, PANELS):
        for method, (label, color, marker, style) in STYLES.items():
            mean, low, high = np.array([interval(groups[n, method], metric) for n in sizes]).T
            axis.plot(sizes, mean, label=label, color=color, marker=marker, linestyle=style,
                      linewidth=1.9, markersize=4.8)
            axis.fill_between(sizes, low, high, color=color, alpha=.10, linewidth=0)
        axis.axvline(1_600_000, color="#777777", linestyle=":", linewidth=1.2)
        axis.set(ylabel=ylabel, title=title)
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks, labels, rotation=25, ha="right")
        axis.grid(which="major", alpha=.25, linewidth=.7)
        axis.margins(x=.025)
    for axis in axes[1]:
        axis.set_xlabel("Training set size")
    axes[0, 1].legend(loc="lower right", framealpha=.92, fontsize=8)
    figure.tight_layout(w_pad=2.4, h_pad=2.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path(__file__).with_name("figure6.csv"))
    parser.add_argument("--output", type=Path, default=Path("figure6.pdf"))
    args = parser.parse_args()
    plot(args.metrics, args.output)
