"""
Significance of the improvement of each test-time average over the baseline.

For every averaged predictor X and table column c the per-trajectory difference
Delta_i = e_X,i,c - e_M,i,c is tested by a two-sided paired sign-flip permutation test of its
mean; the p values of all predictors and columns are Holm-corrected together.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import STATISTICS_PATH, EvalConfig
from .errors import table_columns


def sign_flip_test(delta, n_perm=20000, seed=0):
    """Two-sided paired sign-flip permutation test of mean(delta) = 0. delta: (N,) -> p.

    H0: each delta_i is symmetric about 0 (the two predictors are exchangeable within a
    trajectory). The statistic is the mean; n_perm random sign patterns are drawn with a
    fixed seed, and p = (1 + #{|T_b| >= |T|}) / (1 + n_perm), which counts the observed
    pattern and keeps the test exact under H0. Smallest attainable p: 1 / (1 + n_perm).
    """
    delta = np.asarray(delta, float)
    t_obs = abs(delta.mean())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_perm:                                       # chunked: bounded memory
        b = min(5000, n_perm - done)
        eps = rng.integers(0, 2, size=(b, delta.size), dtype=np.int8) * 2 - 1
        t_b = np.abs(eps @ delta) / delta.size
        hits += int(np.sum(t_b >= t_obs * (1 - 1e-12)))       # tolerance: float ties
        done += b
    return (1 + hits) / (1 + n_perm)


def holm(pvals):
    """Holm step-down adjusted p values, same shape as pvals.

    Controls the family-wise error rate over all entries under any dependence.
    """
    p = np.asarray(pvals, float)
    flat = p.ravel()
    order = np.argsort(flat)
    m = flat.size
    adj = np.minimum(1.0, (m - np.arange(m)) * flat[order])
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[order] = adj
    return out.reshape(p.shape)


def significance(d, cfg: EvalConfig = EvalConfig(), base="M"):
    """Permutation p values of every averaged predictor against `base`, per table column.

    d: {name: (N, n + 1)} test errors (errors.rollout_errors). Returns a dict with the raw and
    Holm-adjusted p values {name: [p per column]}, the settings, and the smallest attainable
    adjusted value (floor).
    """
    cols = {n: table_columns(v, cfg.steps, cfg.n_rollout) for n, v in d.items()}
    names = [n for n in cols if n != base]
    p = np.array([[sign_flip_test(cols[n][:, c] - cols[base][:, c], cfg.n_perm, cfg.perm_seed)
                   for c in range(cols[base].shape[1])] for n in names])
    p_holm = holm(p)
    return dict(base=base, steps=list(cfg.steps), n_rollout=cfg.n_rollout, n_perm=cfg.n_perm,
                perm_seed=cfg.perm_seed, n_trajectories=int(cols[base].shape[0]),
                n_tests=int(p.size), floor=p.size / (cfg.n_perm + 1),
                p={n: p[j].tolist() for j, n in enumerate(names)},
                p_holm={n: p_holm[j].tolist() for j, n in enumerate(names)})


def save(stats, path=STATISTICS_PATH):
    """Write the result of significance to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2) + "\n")
    return path


def load(path=STATISTICS_PATH):
    """Read the file written by save."""
    return json.loads(Path(path).read_text())
