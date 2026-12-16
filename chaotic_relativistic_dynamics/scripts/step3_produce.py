"""
Step 3: from the stored errors and statistics, produce the paper's figures and table.

  pictures/rollout_error.png    test-set mean of d against tau
  pictures/phase_portrait.png   omega against rho of one test trajectory (config.FigureConfig)
  docs/table.tex                mean d after 1, 10, 100 steps and the rollout loss, with p values

Run: uv run scripts/step3_produce.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from relativistic_averaging import errors, statistics, tables  # noqa: E402
from relativistic_averaging.figures import (phase_portrait_figure, rollout_error_figure,  # noqa: E402
                                            save_figure)


def main():
    err, stats = errors.load(), statistics.load()
    for name, make in (("rollout_error", rollout_error_figure),
                       ("phase_portrait", phase_portrait_figure)):
        fig = make(err)
        print(f"saved {save_figure(fig, name)}")
        plt.close(fig)
    print(f"saved {tables.write_latex(tables.to_latex(tables.rollout_table(err, stats)))}")


if __name__ == "__main__":
    main()
