"""
Data loading, normalization, training and one-step prediction for the network.

The model sees a k-step window of u = (t, xvec, e, pvec, cos_phi, sin_phi) and
predicts the increment (dt, dxvec, de, dpvec) of the next step. The phase is not
a prediction target: it is advanced analytically with the trig addition formulas.

Normalization divides the whole (t, xvec) block by one scalar and (e, pvec) by
another, never per component: the group mixes the entries within each block, and
one scalar per block is what makes the rescaling commute with the group action.
Group elements are therefore always applied to the physical window, before
normalization.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

from .config import (Config, encoded_width, spatial_dim_from_encoded, torch_device,
                    vector_width)
from .models import ResidualMLP

PREDICT_CHUNK = 65536          # rows per forward pass in predict_step (bounds GPU memory)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def load_split(h5path, split):
    """One dataset split, trajectory-ordered. Returns u: (N, n_samples, 2D+4)."""
    with h5py.File(h5path, "r") as f:
        names = sorted(f[split].keys())
        return np.stack([f[split][n][:] for n in names], axis=0)


def dataset_attrs(h5path) -> dict:
    """File attributes, with the spatial dimension cross-checked against the data width."""
    with h5py.File(h5path, "r") as f:
        attrs = dict(f.attrs)
        width = f["train"][sorted(f["train"].keys())[0]].shape[-1]
    D = int(attrs.get("spatial_dim", 1))
    if width != encoded_width(D):
        raise ValueError(f"{h5path}: spatial_dim={D} implies width {encoded_width(D)}, "
                         f"data has width {width}")
    attrs["spatial_dim"] = D
    return attrs


def build_windows(u: np.ndarray, k: int):
    """Sliding windows and next-step increments.

    u: (N, n_samples, 2D+4). Returns inputs (M, k, 2D+4) and targets (M, 2D+2),
    M = N*(n_samples - k). Window i covers steps [i, i+k); its target is
    u[i+k] - u[i+k-1] on the two Lorentz blocks.
    """
    N, n_samples, C = u.shape
    V = vector_width(spatial_dim_from_encoded(C))
    n_win = n_samples - k
    sw = np.moveaxis(sliding_window_view(u, k, axis=1), -1, 2)   # (N, n_samples-k+1, k, C)
    inputs = sw[:, :n_win].reshape(N * n_win, k, C)
    targets = u[:, k:].reshape(N * n_win, C)[:, :V] - inputs[:, -1, :V]
    return inputs, targets


def compute_norm_stats(train_u: np.ndarray, D: int) -> dict:
    """RMS Euclidean size of the X and P blocks and of their per-step increments (train split).

    One scalar per Lorentz block, so that dividing by it commutes with the group action.
    """
    V = vector_width(D)
    Xb, Pb = train_u[..., 0:D + 1], train_u[..., D + 1:V]
    dXP = train_u[:, 1:, :V] - train_u[:, :-1, :V]
    rms = lambda a: float(np.sqrt(np.mean(np.sum(a ** 2, axis=-1))))
    return dict(scale_X=rms(Xb), scale_P=rms(Pb),
                scale_dX=rms(dXP[..., 0:D + 1]), scale_dP=rms(dXP[..., D + 1:V]))


def normalize_input(u: np.ndarray, meta: dict) -> np.ndarray:
    """Scale a physical window for the model; (cos_phi, sin_phi) pass through."""
    D = meta["spatial_dim"]
    u = u.copy()
    u[..., 0:D + 1] /= meta["scale_X"]
    u[..., D + 1:2 * D + 2] /= meta["scale_P"]
    return u


def _scale_increment(r: np.ndarray, meta: dict, inverse: bool) -> np.ndarray:
    """Normalize (inverse=True) or restore (False) an increment (..., 2D+2)."""
    D = meta["spatial_dim"]
    r = r.copy()
    sX, sP = meta["scale_dX"], meta["scale_dP"]
    if inverse:
        r[..., 0:D + 1] /= sX
        r[..., D + 1:2 * D + 2] /= sP
    else:
        r[..., 0:D + 1] *= sX
        r[..., D + 1:2 * D + 2] *= sP
    return r


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------

def load_model(path, expect_D: int | None = None):
    """Rebuild a trained model. Returns (model, meta); meta is what predict_step needs.

    Older checkpoints are named residual_mlp, residual_mlp_large or
    residual_mlp_small; all three are ResidualMLP with different hidden sizes, which
    the stored model_kwargs carry.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt.setdefault("spatial_dim", int(ckpt["model_kwargs"].get("D", 1)))
    if expect_D is not None and int(ckpt["spatial_dim"]) != int(expect_D):
        raise ValueError(f"{path} was trained at D={ckpt['spatial_dim']}, data is D={expect_D}")
    model = ResidualMLP(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(torch_device())
    model.eval()
    return model, ckpt


def save_checkpoint(model, out_path) -> Path:
    """Write the weights (as CPU tensors) plus model.meta, and a .json sidecar."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: v.detach().cpu() for key, v in model.state_dict().items()}
    ckpt = dict(state_dict=state, k=model.k, **model.meta)
    torch.save(ckpt, out_path)
    doc = {k: v for k, v in ckpt.items() if k != "state_dict"}
    doc["n_params"] = sum(p.numel() for p in model.parameters())
    with open(out_path.with_suffix(".json"), "w") as f:
        json.dump(doc, f, indent=2, default=float)
    print(f"saved {out_path} (val_loss={model.meta['best_val_loss']:.3e})")
    return out_path


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------

def predict_step(model, u_window: np.ndarray, meta: dict) -> np.ndarray:
    """Advance a physical window by one sample step.

    u_window: (..., k, 2D+4) in whatever frame the caller wants (a group element must be
    applied here, before normalization). Returns the next u, (..., 2D+4), in that frame.
    """
    D = meta["spatial_dim"]
    if u_window.shape[-1] != encoded_width(D):
        raise ValueError(f"model is D={D} (u width {encoded_width(D)}), "
                         f"window has width {u_window.shape[-1]}")
    u_n = normalize_input(u_window, meta)
    flat = u_n.reshape(u_n.shape[:-2] + (u_n.shape[-2] * u_n.shape[-1],))
    dev = next(model.parameters()).device
    rows = flat.reshape(-1, flat.shape[-1]).astype(np.float32)
    out = []
    with torch.no_grad():
        for r0 in range(0, rows.shape[0], PREDICT_CHUNK):
            xb = torch.from_numpy(rows[r0:r0 + PREDICT_CHUNK]).to(dev)
            out.append(model(xb).cpu().numpy())
    r_n = np.concatenate(out, axis=0).astype(np.float64)
    r_n = r_n.reshape(flat.shape[:-1] + (r_n.shape[-1],))

    u_last = u_window[..., -1, :]
    V = vector_width(D)
    next_xp = u_last[..., 0:V] + _scale_increment(r_n, meta, inverse=False)

    dphi = meta["Omega"] * meta["dtau_sample"]
    cos_d, sin_d = np.cos(dphi), np.sin(dphi)
    cos_last, sin_last = u_last[..., V], u_last[..., V + 1]
    cos_next = cos_last * cos_d - sin_last * sin_d
    sin_next = sin_last * cos_d + cos_last * sin_d
    return np.concatenate([next_xp, cos_next[..., None], sin_next[..., None]], axis=-1)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def train_model(train_u: np.ndarray, val_u: np.ndarray, k: int = 8,
                hidden_sizes=(128, 128, 128), activation: str = "relu",
                epochs: int = 100, batch_size: int = 1024, lr: float = 2e-3,
                schedule: str = "cosine", warmup_steps: int = 1000,
                weight_decay: float = 0.0, seed: int = Config().seed,
                meta_extra: dict | None = None, verbose: bool = True):
    """Train a ResidualMLP on windows cut from train_u; keep the best validation state.

    train_u, val_u: (N, n_samples, 2D+4); D is read from the width. Loss: MSE on the
    normalized increment.

    schedule: "cosine" (AdamW, linear warm-up over warmup_steps, cosine decay to 0 at the
    last step) or "constant" (Adam at fixed lr, AdamW if weight_decay > 0). The scheduler
    steps once per batch.

    Runs on config.torch_device(). The normalized windows are moved to the device once,
    and minibatches are drawn by a permutation from a CPU generator seeded by `seed`, so
    the batch order is the same on CPU and GPU.

    Returns the model with model.meta (normalization scales, hyperparameters, meta_extra).
    """
    if schedule not in ("constant", "cosine"):
        raise ValueError(f"schedule must be 'constant' or 'cosine', got {schedule!r}")
    D = spatial_dim_from_encoded(train_u.shape[-1])

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResidualMLP(k=k, hidden_sizes=hidden_sizes, D=D, activation=activation)

    meta = compute_norm_stats(train_u, D)
    meta["spatial_dim"] = D
    meta.update(meta_extra or {})
    Xtr, Ytr = build_windows(train_u, k)
    Xval, Yval = build_windows(val_u, k)
    if verbose:
        print(f"train {train_u.shape} -> {Xtr.shape[0]} windows, "
              f"val {val_u.shape} -> {Xval.shape[0]} windows")

    device = torch_device()
    model.to(device)

    def to_device(X, Y):
        U = normalize_input(X, meta).reshape(X.shape[0], -1)
        T = _scale_increment(Y, meta, inverse=True)
        return (torch.from_numpy(U.astype(np.float32)).to(device),
                torch.from_numpy(T.astype(np.float32)).to(device))

    Utr, Ttr = to_device(Xtr, Ytr)
    Uval, Tval = to_device(Xval, Yval)
    del Xtr, Ytr, Xval, Yval
    n_train = Utr.shape[0]
    gen = torch.Generator().manual_seed(seed)
    total_steps = epochs * -(-n_train // batch_size)

    if schedule == "constant" and weight_decay == 0.0:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if schedule == "cosine":
        def lr_factor(step):
            """Linear warm-up, then cosine decay to 0 at total_steps."""
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            frac = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + np.cos(np.pi * min(frac, 1.0)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    else:
        sched = None
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = {key: v.clone() for key, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(device)
        train_loss = torch.zeros((), device=device)    # accumulated on device: no per-step sync
        for b0 in range(0, n_train, batch_size):
            idx = perm[b0:b0 + batch_size]
            xb, yb = Utr[idx], Ttr[idx]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            train_loss += loss.detach() * xb.shape[0]
        train_loss = float(train_loss) / n_train

        model.eval()
        val_loss = torch.zeros((), device=device)
        with torch.no_grad():
            for b0 in range(0, Uval.shape[0], 16384):
                xb, yb = Uval[b0:b0 + 16384], Tval[b0:b0 + 16384]
                val_loss += loss_fn(model(xb), yb) * xb.shape[0]
        val_loss = float(val_loss) / Uval.shape[0]

        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: v.clone() for key, v in model.state_dict().items()}
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"epoch {epoch:3d}  train_loss={train_loss:.6e}  val_loss={val_loss:.6e}"
                  f"{'  *best*' if val_loss == best_val else ''}")

    model.load_state_dict(best_state)
    model.meta = dict(meta, model_name="residual_mlp", model_kwargs=model.hparams(),
                      best_val_loss=best_val, epochs=epochs, batch_size=batch_size,
                      lr=lr, seed=seed, schedule=schedule,
                      weight_decay=weight_decay, warmup_steps=warmup_steps)
    return model
