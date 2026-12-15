"""Plot Figure 4 from the full 20-seed regression run."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("results"), help="results directory")
folder = parser.parse_args().output
with (folder / "regression.csv").open(newline="") as f:
    scores = [row for row in csv.DictReader(f) if row["metric"] == "test_mse"]
if {row["count"] for row in scores} != {"20"}:
    parser.error("Figure 4 needs the full regression run with 20 seeds.")

SERIES = [  # (model key, label, color, marker)
    ("baseline", "Baseline", "#1f77b4", "o"),
    ("weyl", "Weyl projection", "#ff7f0e", "s"),
    ("l2_population", r"$L^2(\mu)$ projection", "#8c564b", "D"),
    ("o3_16", "O(3) average, 16 samples", "#2ca02c", "^"),
    ("o3_32", "O(3) average, 32 samples", "#d62728", "v"),
    ("invariant", "Invariant model", "#9467bd", "P"),
]
PANELS = [(0.0, "Isotropic inputs"), (1.0, "Anisotropic inputs")]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 7.5})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (s, title) in zip(axes, PANELS):
    for model, label, color, marker in SERIES:
        rows = sorted((r for r in scores if r["model"] == model and float(r["s"]) == s),
                      key=lambda r: int(r["n_train"]))
        assert len(rows) == 5, (model, s, len(rows))
        n = [int(r["n_train"]) for r in rows]
        mean = [float(r["mean"]) for r in rows]
        low = [m - float(r["ci95_low"]) for m, r in zip(mean, rows)]
        high = [float(r["ci95_high"]) - m for m, r in zip(mean, rows)]
        # A lower limit at or below zero cannot be drawn on a log axis; clip the bar.
        low = [min(l, 0.9 * m) for l, m in zip(low, mean)]
        ax.errorbar(n, mean, yerr=[low, high], color=color, marker=marker, markersize=4,
                    linewidth=1.2, capsize=2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Training set size")
    ax.grid(True, which="both", linewidth=0.3, alpha=0.5)
axes[0].set_ylabel("Test MSE")
axes[1].legend(loc="upper right", frameon=True)
fig.tight_layout()
fig.savefig(folder / "figure4.pdf", dpi=216, bbox_inches="tight")
print("Wrote", folder / "figure4.pdf")
