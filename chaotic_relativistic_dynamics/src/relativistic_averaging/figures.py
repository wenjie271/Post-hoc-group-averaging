"""
The production figures, drawn from the stored errors (errors.load()).

    rollout_error_figure   test-set mean of d against tau, one curve per predictor
    phase_portrait_figure  omega against rho of one test trajectory, truth and predictions
    save_figure            write a figure to the pictures folder as png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .config import PICTURE_DIR, PREDICTORS, FigureConfig

STYLES = {"M": dict(color="tab:blue"),
          "V": dict(color="tab:orange", linestyle="dashed"),
          "S": dict(color="tab:green", linestyle="dashdot"),
          "R": dict(color="tab:red", linestyle="dotted")}


def rollout_error_figure(errors, cfg: FigureConfig = FigureConfig()):
    """Test-set mean of the invariant error d against tau in [0, tau_max] (EvalConfig.tau_max).

    errors: from errors.load(). Every test trajectory enters the mean.
    """
    tau = errors["tau"]
    n = int(np.searchsorted(tau, errors["tau_max"] + 1e-9))     # points with tau <= tau_max
    tau = tau[:n]
    with plt.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots()
        for name, label in PREDICTORS.items():
            ax.plot(tau, errors["d"][name][:, :n].mean(axis=0), label=label, **STYLES[name])
        ax.set_xlim(0, tau[-1])
        ax.set_ylim(0, None)
        # ticks at multiples of 0.1 (coarser for a large range), labelled with one decimal
        step = next((s for s in (0.1, 0.2, 0.5, 1.0, 2.0) if ax.get_ylim()[1] / s <= 8), 5.0)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(step))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        ax.set_xlabel(r"$\tau$", fontsize=cfg.font)
        ax.set_ylabel(r"Error $d$", fontsize=cfg.font)
        ax.tick_params(labelsize=cfg.font_small)
        ax.legend(loc="upper left", fontsize=cfg.font_small)
    return fig


def phase_portrait_figure(errors, index=None, show=None, tau_max=None,
                          cfg: FigureConfig = FigureConfig()):
    """Phase portrait (rho, omega) of test trajectory `index`, tau in [0, tau_max].

    omega is the momentum along the ray (varpi in docs/theory.md). Truth (black) and the
    predictors in `show` (any of "MVSR", styles as in the error figure), all in the rest frame
    of the true trajectory; the dot marks the common start at tau = 0. No legend. Defaults from
    FigureConfig.
    """
    index = cfg.example_index if index is None else index
    show = cfg.example_predictors if show is None else show
    tau_max = cfg.example_tau_max if tau_max is None else tau_max
    n = int(np.searchsorted(errors["tau"], tau_max + 1e-9))
    if n == len(errors["tau"]) and errors["tau"][-1] < tau_max - 1e-9:
        raise ValueError(f"tau_max={tau_max} exceeds the stored rollouts (tau <= {errors['tau'][-1]:g})")
    unknown = set(show) - set(PREDICTORS)
    if unknown:
        raise ValueError(f"unknown predictor key(s) {sorted(unknown)}; use letters from 'MVSR'")
    sel = [n for n in PREDICTORS if n in show]
    truth = errors["rest_true"][index, :n]
    with plt.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots()
        ax.plot(truth[:, 0], truth[:, 1], color="black", label="Truth")
        for name in sel:
            r = errors["rest"][name][index, :n]
            ax.plot(r[:, 0], r[:, 1], label=PREDICTORS[name], **STYLES[name])
        ax.plot(truth[0, 0], truth[0, 1], "o", color="black", ms=6)
        ax.set_xlabel(r"$\rho$", fontsize=cfg.font)
        ax.set_ylabel(r"$\omega$", fontsize=cfg.font)
        ax.tick_params(labelsize=cfg.font_small)
    return fig


def save_figure(fig, name, folder=PICTURE_DIR, cfg: FigureConfig = FigureConfig()):
    """Write fig to <folder>/<name>.png. Returns the path."""
    path = Path(folder) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg.dpi, bbox_inches="tight")
    return path
