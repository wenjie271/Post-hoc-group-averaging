"""
Errors of the predictors: the invariant distance d, the choice of the averaging widths on the
validation split, and the test rollouts that every figure and table is computed from.

d is measured in the rest frame of the TRUE trajectory, so it is unchanged when prediction
and truth are transformed together by any element of O(D,1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import dynamics as dyn
from .config import ERRORS_PATH, EvalConfig, spatial_dim_from_encoded
from .predictors import make_predictors, rollout


# ----------------------------------------------------------------------
# Metric
# ----------------------------------------------------------------------

def trajectory_distance(u1, u2, ell0=1.0):
    """Invariant distance of u1 (scored) from u2 (truth), in u2's fitted rest frame.

    u1, u2: (..., n_samples, 2D+4). Returns dict of (..., n_samples):
      d_rho, d_varpi  errors along the true ray (position, momentum)
      d_perp          error transverse to it, i.e. departure from N_0
      d               sqrt(d_rho^2 + d_varpi^2 + (ell0 d_perp)^2)
    Every term is linear in the states, so it stays well defined when a rollout leaves the
    light cone, and it is unchanged by transforming both trajectories together.
    """
    D = spatial_dim_from_encoded(u1.shape[-1])
    d_rho, d_varpi, d_perp = dyn.rest_frame_error(u1, u2, D)
    d = np.sqrt(d_rho ** 2 + d_varpi ** 2 + (ell0 * d_perp) ** 2)
    return dict(d_rho=d_rho, d_varpi=d_varpi, d_perp=d_perp, d=d)


def blowup_mask(u_pred, L_thresh=2.0, u_ref=None):
    """Flag diverged rollouts. u_pred: (N, T, 2D+4) -> (N,).

    Tests the norm of the Noether charges M^{ij}, zero iff X stays parallel to P; ordinary
    model error reaches ~0.1-0.3. With u_ref (the truth) the charges are measured in its
    rest frame, which makes the mask frame-independent.
    """
    if u_ref is not None:
        u_pred = dyn.rest_frame_coords(u_pred, u_ref)
    max_charge = dyn.charge_norm(u_pred).max(axis=-1)
    return ~np.isfinite(max_charge) | (max_charge > L_thresh)


# ----------------------------------------------------------------------
# Choice of the averaging widths (validation split)
# ----------------------------------------------------------------------

def _rollout_d(fns, u, k, n_steps):
    """d (N, k + n_steps) of every predictor rolled out from the true seed windows of u, and
    the mask (N,) of trajectories on which any of them diverges."""
    u_true = u[:, :k + n_steps]
    rolls = {n: rollout(f, u[:, :k], n_steps) for n, f in fns.items()}
    mask = np.logical_or.reduce([blowup_mask(r, u_ref=u_true) for r in rolls.values()])
    return {n: trajectory_distance(r, u_true)["d"] for n, r in rolls.items()}, mask


def select_widths(model, meta, val_u, cfg: EvalConfig = EvalConfig()):
    """xi for V and sigma for R with the lowest mean validation error relative to M.

    Mean d over the first cfg.n_select steps, on the trajectories on which neither M nor the
    candidate diverges. Returns dict(xi, sigma, xi_scores, sigma_scores); a score is the
    relative change of the mean error against M.
    """
    k = meta["k"]
    d_M, mask_M = _rollout_d(make_predictors(model, meta, which="M"), val_u, k, cfg.n_select)

    def score(which, **kw):
        fns = make_predictors(model, meta, which=which, n_boost=cfg.n_boost, n_rest=cfg.n_rest, **kw)
        d, mask = _rollout_d(fns, val_u, k, cfg.n_select)
        keep = ~(mask | mask_M)
        return float(d[which][keep, k:].mean() / d_M["M"][keep, k:].mean() - 1)

    xi_scores = {xi: score("V", xi=xi) for xi in cfg.xi_grid}
    sigma_scores = {s: score("R", sigma=s) for s in cfg.sigma_grid}
    return dict(xi=min(xi_scores, key=xi_scores.get), sigma=min(sigma_scores, key=sigma_scores.get),
                xi_scores=xi_scores, sigma_scores=sigma_scores)


# ----------------------------------------------------------------------
# Test errors
# ----------------------------------------------------------------------

def rollout_errors(model, meta, test_u, xi, sigma, dt, cfg: EvalConfig = EvalConfig()):
    """Roll M, V, S, R out over tau in [0, cfg.tau_rollout] from the true seed windows of test_u.

    Returns dict:
      tau        (n + 1,)          tau = 0 is the last (true) seed sample
      tau_max    float             horizon of the error figure and the table (cfg.tau_max)
      d          {name: (N, n + 1)} invariant distance, 0 at tau = 0
      rest_true  (N, n + 1, 2)      (rho, varpi) of the truth in its rest frame
      rest       {name: (N, n + 1, 2)} (rho, varpi) of each rollout in the TRUE rest frame
      n_blowups  {name: int}        rollouts that diverge within tau_max (all are kept)
    """
    k, D = meta["k"], meta["spatial_dim"]
    n = int(round(cfg.tau_rollout / dt))
    n_eval = int(round(cfg.tau_max / dt))
    need = max(max(cfg.steps), cfg.n_rollout)
    if need > n_eval or n_eval > n:
        raise ValueError(f"need table steps ({need}) <= tau_max steps ({n_eval}) <= rollout steps ({n})")
    fns = make_predictors(model, meta, xi=xi, sigma=sigma, n_boost=cfg.n_boost, n_rest=cfg.n_rest)
    u_true = test_u[:, :k + n]
    rolls = {name: rollout(f, test_u[:, :k], n) for name, f in fns.items()}

    sl = slice(k - 1, k + n)
    cols = [0, D + 1]                                       # rho, varpi in the rest frame
    return dict(
        tau=np.arange(n + 1) * dt,
        tau_max=float(cfg.tau_max),
        d={name: trajectory_distance(r, u_true)["d"][:, sl] for name, r in rolls.items()},
        rest_true=dyn.rest_frame_coords(u_true[:, sl], u_true[:, sl], D)[..., cols],
        rest={name: dyn.rest_frame_coords(r[:, sl], u_true[:, sl], D)[..., cols]
              for name, r in rolls.items()},
        n_blowups={name: int(blowup_mask(r[:, :k + n_eval], u_ref=u_true[:, :k + n_eval]).sum())
                   for name, r in rolls.items()},
    )


def table_columns(d, steps, n_rollout):
    """Per-trajectory table entries of one predictor. d: (N, n + 1), index 0 at tau = 0.

    Returns (N, len(steps) + 1): the error after each of `steps` autoregressive steps, and the
    sum of the errors over steps 1..n_rollout.
    """
    return np.stack([d[:, s] for s in steps] + [d[:, 1:n_rollout + 1].sum(axis=1)], axis=1)


# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------

def save(errors, selection, path=ERRORS_PATH):
    """Write test errors and the width selection to one .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(errors["d"])
    np.savez_compressed(
        path, predictors=np.array(names), tau=errors["tau"], tau_max=errors["tau_max"],
        d=np.stack([errors["d"][n] for n in names]),
        rest=np.stack([errors["rest"][n] for n in names]), rest_true=errors["rest_true"],
        n_blowups=np.array([errors["n_blowups"][n] for n in names]),
        xi=selection["xi"], sigma=selection["sigma"],
        xi_grid=np.array(list(selection["xi_scores"])),
        xi_scores=np.array(list(selection["xi_scores"].values())),
        sigma_grid=np.array(list(selection["sigma_scores"])),
        sigma_scores=np.array(list(selection["sigma_scores"].values())))
    return path


def load(path=ERRORS_PATH):
    """Read the file written by save. Returns dict as rollout_errors, plus xi and sigma."""
    with np.load(path) as z:
        names = [str(n) for n in z["predictors"]]
        return dict(tau=z["tau"], tau_max=float(z["tau_max"]), d=dict(zip(names, z["d"])), rest=dict(zip(names, z["rest"])),
                    rest_true=z["rest_true"], n_blowups=dict(zip(names, z["n_blowups"].tolist())),
                    xi=float(z["xi"]), sigma=float(z["sigma"]))
