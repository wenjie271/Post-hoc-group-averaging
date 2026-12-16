"""
Test-time predictors built from one trained network f, and the autoregressive rollout.

    M  the network itself
    V  boost average     sum_j w_j B(xi_j)^-1 f(B(xi_j) u),  xi ~ N(0, xi_s^2 I)
    S  sign average      1/|S| sum_g g f(g u),  g in the diagonal sign group
                         {diag(+-1, ..., +-1)} (= {I, P, T, PT} at D=1)
    R  rest-frame average  L_u^-1 sum_{g,j} w_j (g B(z_j))^-1 f(g B(z_j) L_u u),
                         L_u the boost to the rest frame of the window's ray

Gaussian averages use Gauss-Hermite nodes (deterministic, no sampling noise).
Group elements act on the PHYSICAL window, before the network's normalization.

V averages over the non-compact boosts around the input frame: there is no
Haar measure, so its width is a choice and V is not equivariant. S is an exact
average over a finite group. R first canonicalizes the boost (one transformation,
not averaged), then averages over signs and boosts in the rest frame; it is
frame averaging (Puny et al. 2022) with frame {(g L_u)^-1}, extended by the
Gauss-Hermite boosts, and exactly O(D,1)-equivariant on N_0 for any network.
"""

from __future__ import annotations

import numpy as np

from . import dynamics as dyn
from . import group as grp
from .config import vector_width
from .training import predict_step


# ----------------------------------------------------------------------
# Group elements
# ----------------------------------------------------------------------

def boost_elements(D, xi, n):
    """Gauss-Hermite boosts for a rapidity vector ~ N(0, xi^2 I_D), n nodes per axis.

    Returns (mats (n^D, D+1, D+1), weights (n^D,)); the weights sum to 1 up to rounding.
    """
    x, w = np.polynomial.hermite.hermgauss(n)
    x, w = np.sqrt(2.0) * xi * x, w / np.sqrt(np.pi)
    vecs = np.stack([g.ravel() for g in np.meshgrid(*([x] * D), indexing="ij")], axis=-1)
    wts = np.prod(np.stack(np.meshgrid(*([w] * D), indexing="ij")), axis=0).ravel()
    if D == 1:
        mats = [grp.boost(v[0]) for v in vecs]
    else:
        mats = [np.eye(D + 1) if not np.any(v) else
                grp.boost(np.linalg.norm(v), v / np.linalg.norm(v)) for v in vecs]
    return np.stack(mats), wts


def frame_elements(D, comps="signs", smooth=0.0, n_smooth=4):
    """Elements and weights averaged over in the rest frame by predict_R.

    Returns (mats (J, D+1, D+1), weights (J,)) with weights summing to 1. Each element is
    C @ B: C from the diagonal sign group ("signs", 2^(D+1) elements) or from a tuple of
    component names in {"I", "P", "T", "PT"}; B a Gauss-Hermite boost of width `smooth`
    (n_smooth nodes per axis), or the identity when smooth == 0.

    On N_0 the canonical window has no spatial components, so only the spatial part of
    the output feels the stabilizer of the time axis, and the sign group averages it to
    exactly zero: that makes R exactly equivariant at every D with 2^(D+1) signs. The four
    component representatives alone achieve this only at D=1.
    """
    if smooth > 0.0:
        boosts, wb = boost_elements(D, smooth, n_smooth)
    else:
        boosts, wb = np.eye(D + 1)[None], np.ones(1)
    if isinstance(comps, str):
        if comps != "signs":
            raise ValueError(f"comps must be 'signs' or a tuple of component names, got {comps!r}")
        finite = list(grp.sign_group(D))
    else:
        finite = [grp.components(D)[c] for c in comps]
    mats = [c @ B for c in finite for B in boosts]
    wts = np.asarray([wgt for _ in finite for wgt in wb])
    return np.stack(mats), wts / wts.sum()


# ----------------------------------------------------------------------
# Predictors
# ----------------------------------------------------------------------

def predict_M(model, meta, u_window):
    """Plain one-step prediction. u_window: (..., k, 2D+4) -> (..., 2D+4)."""
    return predict_step(model, u_window, meta)


def average_over(model, meta, u_window, mats, weights=None):
    """sum_j w_j G_j^-1 f(G_j u) over fixed group elements. u_window: (..., k, 2D+4) -> (..., 2D+4).

    mats: (J, D+1, D+1); weights: (J,) or None for the plain mean. All J transformed windows
    go through the network as one batch. The phase columns are group singlets and are taken
    from the first element.
    """
    V = vector_width(meta["spatial_dim"])
    pred = predict_step(model, grp.apply_group_stack(mats, u_window), meta)
    back = grp.apply_group_paired(np.linalg.inv(mats), pred)            # (J, ..., 2D+4)
    if weights is None:
        avg = np.mean(back[..., 0:V], axis=0)
    else:
        avg = np.tensordot(np.asarray(weights, float), back[..., 0:V], axes=1)
    return np.concatenate([avg, back[0, ..., V:]], axis=-1)


def canonical_frame(u_window, D):
    """Boost to the rest frame of each window's fitted ray, and its inverse.

    u_window: (..., k, 2D+4) -> (L, L_inv), each (..., D+1, D+1). The ray is the
    least-squares fit of dynamics.rapidity_vector over the window: exact on N_0, and it
    transforms with the window. The inverse is the opposite boost, in closed form.
    """
    chi_vec = dyn.rapidity_vector(u_window, D)
    return dyn._rest_frame_boost(chi_vec, D), dyn._rest_frame_boost(-chi_vec, D)


def predict_R(model, meta, u_window, elements):
    """Rest-frame average. u_window: (..., k, 2D+4) -> (..., 2D+4).

        R(u) = sum_j w_j (G_j L_u)^-1 f(G_j L_u u),   (G_j, w_j) = elements (frame_elements).
    """
    mats, weights = elements
    D = meta["spatial_dim"]
    V = vector_width(D)
    lead = u_window.shape[:-2]
    win = u_window.reshape((-1,) + u_window.shape[-2:])               # (N, k, C)
    L, L_inv = canonical_frame(win, D)                                 # (N, a, b)
    T = np.einsum("jab,nbc->jnac", mats, L)                           # (J, N, a, b)
    T_inv = np.einsum("nab,jbc->jnac", L_inv, np.linalg.inv(mats))

    def act(T, S):
        """Per-(j, n) matrix on the two Lorentz blocks of S (J or 1, N, ..., C)."""
        S = np.broadcast_to(S, T.shape[:2] + S.shape[2:])
        X = np.einsum("jnab,jn...b->jn...a", T, S[..., 0:D + 1])
        P = np.einsum("jnab,jn...b->jn...a", T, S[..., D + 1:V])
        return np.concatenate([X, P, S[..., V:]], axis=-1)

    pred = predict_step(model, act(T, win[None]), meta)               # (J, N, C)
    back = act(T_inv, pred)
    avg = np.tensordot(weights, back[..., 0:V], axes=1)
    out = np.concatenate([avg, back[0, ..., V:]], axis=-1)
    return out.reshape(lead + out.shape[-1:])


def make_predictors(model, meta, xi=0.3, sigma=0.4, n_boost=8, n_rest=4, which="MVSR"):
    """{name: fn} for the predictors in `which`; each fn maps (N, k, 2D+4) -> (N, 2D+4)."""
    D = meta["spatial_dim"]
    G_V, w_V = boost_elements(D, xi, n_boost)
    signs = np.array(grp.sign_group(D))
    el_R = frame_elements(D, smooth=sigma, n_smooth=n_rest)
    fns = {"M": lambda u: predict_M(model, meta, u),
           "V": lambda u: average_over(model, meta, u, G_V, w_V),
           "S": lambda u: average_over(model, meta, u, signs),
           "R": lambda u: predict_R(model, meta, u, el_R)}
    return {n: fns[n] for n in which}


def rollout(predict_fn, seed_window, n_steps):
    """Autoregressive rollout. seed_window: (N, k, C) -> (N, k + n_steps, C).

    The seed window is kept unchanged, followed by n_steps predictions, each fed back as
    the newest entry of the window.
    """
    N, k, width = seed_window.shape
    history = np.empty((N, k + n_steps, width))
    history[:, :k] = seed_window
    window = seed_window.copy()
    for i in range(n_steps):
        nxt = predict_fn(window)
        history[:, k + i] = nxt
        window = np.concatenate([window[:, 1:, :], nxt[:, None, :]], axis=1)
    return history
