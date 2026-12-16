"""
Step 1: generate the trajectory dataset from the configuration (config.Params, config.Config).

Integration happens in reduced coordinates and is boosted out to physical
coordinates only when recording, so reduced coordinates never touch disk: each
trajectory is stored as u = (t, xvec, e, pvec, cos_phi, sin_phi), float64, of
width 2D+4 for D spatial dimensions.

Writes config.DATA_PATH (data/trajectories.h5), which records its own spatial
dimension D; step 2 reads it from there.

Run: uv run scripts/step1_generate.py
"""

from __future__ import annotations


import h5py
import numpy as np

from relativistic_averaging import dynamics as dyn
from relativistic_averaging.config import DATA_PATH, Config, Params, encoded_width, stride


def _u_layout(D: int) -> str:
    """Human-readable column layout of u. D -> str.

    D=1 emits the historical string verbatim, so the existing dataset's
    attribute stays valid against this code.
    """
    if D == 1:
        return "t, x, e, p, cos_phi, sin_phi"
    xs = ", ".join(f"x_{i}" for i in range(1, D + 1))
    ps = ", ".join(f"p_{i}" for i in range(1, D + 1))
    return f"t, {xs}, e, {ps}, cos_phi, sin_phi"


def check_dataset(u: np.ndarray, ftle: np.ndarray, D: int) -> None:
    """Validity checks on emitted data. u: (N, n_samples, 2D+4), ftle: (N,).

    Asserts that every Noether charge vanishes (a violation means the ray
    drifted apart between X and P) and reports the negative-FTLE fraction,
    which is large exactly when T_record is too short for the class labels to
    mean anything.
    """
    charge = dyn.charge_norm(u, D)
    scale = np.sum(u[..., :2 * D + 2] ** 2, axis=-1)
    worst = float(np.max(charge / np.maximum(scale, np.finfo(float).tiny)))
    assert worst < 1e-14, f"N_0 violated on emitted data: max ||M||/|u|^2 = {worst:.2e}"

    neg = float(np.mean(ftle < 0.0))
    print(f"  N_0 check: max ||M||/|u|^2 = {worst:.2e}")
    print(f"  negative-FTLE fraction:  {neg:.4f}" + ("" if neg < 0.02 else
          "   <-- WARNING: > 2%, T_record is too short for reliable class labels"))


def main():
    """Generate trajectories, split them by trajectory, and write the HDF5 file."""
    params, cfg = Params(), Config()
    n = cfg.n_trajectories
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    print(f"Integrating {n} trajectories in reduced coordinates "
          f"(batched, D={cfg.D}, u width {encoded_width(cfg.D)})...")
    res = dyn.generate_trajectories(rng, params, cfg, n)

    reject_rate = res["n_rejected"] / (res["n_rejected"] + n)
    print(f"  |chi0| > {cfg.chi0_cap} rejection rate: {reject_rate:.6f} "
          f"({res['n_rejected']} rejected)")
    print(f"  regular (Lambda_T < {cfg.ftle_threshold}) fraction: {res['regular'].mean():.3f}")
    check_dataset(res["u"], res["ftle"], cfg.D)

    # Split by trajectory, not by window. Every trajectory is an independent
    # draw, so consecutive slices are as good as a permutation.
    f_train, f_val, _ = cfg.split_fractions
    n_train = int(round(f_train * n))
    n_val = int(round(f_val * n))
    splits = {
        "train": np.arange(0, n_train),
        "val": np.arange(n_train, n_train + n_val),
        "test": np.arange(n_train + n_val, n),
    }

    with h5py.File(DATA_PATH, "w") as f:
        f.attrs.update(
            M=params.M, b=params.b, lam=params.lam, kap=params.kap,
            Omega=params.Omega, dtau_integration=params.dtau,
            dtau_sample=cfg.dtau_sample, stride=stride(params, cfg),
            tau_burn=cfg.tau_burn, t_record=cfg.T_record,
            n_trajectories=n, sampler_s=cfg.s, sampler_xi=cfg.xi,
            chi0_cap=cfg.chi0_cap, seed=cfg.seed,
            ftle_threshold=cfg.ftle_threshold, ftle_tau_align=cfg.tau_burn,
            ftle_T_measure=cfg.T_record, ftle_renorm_every=cfg.renorm_every,
            split_fractions=np.array(cfg.split_fractions),
            spatial_dim=cfg.D, u_layout=_u_layout(cfg.D),
        )
        for name, idx in splits.items():
            grp = f.create_group(name)
            for k, i in enumerate(idx):
                ds = grp.create_dataset(f"traj_{k:05d}", data=res["u"][i],
                                        compression="gzip", compression_opts=4)
                # chi0 is signed at D=1 and a magnitude above it; chi0_vec is
                # the canonical form at every D, and uhat = chi0_vec / |chi0|.
                ds.attrs.update(m0=res["m0"][i], chi0=res["chi0"][i],
                                chi0_vec=res["chi0"][i] * res["uhat"][i],
                                phi0=res["phi0"][i], ftle=res["ftle"][i],
                                regular=bool(res["regular"][i]))
            print(f"  {name}: {len(idx)} trajectories "
                  f"(regular fraction {res['regular'][idx].mean():.3f})")

    print(f"\nSaved to {DATA_PATH}")


if __name__ == "__main__":
    main()
