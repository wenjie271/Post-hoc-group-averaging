"""
Step 2: from the dataset, train the network and compute the errors and the statistics.

1. Trains the network (config.TrainConfig) on the train split, keeping the state with the
   lowest validation loss       -> models/relu_mlp_cos.pt (+ .json)
2. Chooses the boost-average width xi and the rest-frame smoothing sigma on the validation
   split (config.EvalConfig).
3. Rolls out M (baseline), V (boosts), S (inversions) and R (extended frame) on all test
   trajectories from their true seed windows (to tau = 15; the error figure and the table use
   tau <= 10) and records the invariant error d and the rest-frame coordinates
                                 -> results/errors.npz
4. Permutation tests of each average against the baseline per table column, Holm-corrected
                                 -> results/statistics.json

Run: uv run scripts/step2_compute.py
"""

from __future__ import annotations

from dataclasses import asdict

from relativistic_averaging import errors, statistics
from relativistic_averaging.config import DATA_PATH, MODEL_PATH, PREDICTORS, EvalConfig, TrainConfig
from relativistic_averaging.training import (dataset_attrs, load_model, load_split, save_checkpoint,
                                             train_model)


def main():
    attrs = dataset_attrs(DATA_PATH)
    train_u, val_u, test_u = (load_split(DATA_PATH, s) for s in ("train", "val", "test"))

    # 1. training
    meta_extra = {key: float(attrs[key]) for key in ("dtau_sample", "Omega", "M", "b", "lam", "kap")}
    meta_extra["n_train_trajectories"] = int(train_u.shape[0])
    model = train_model(train_u, val_u, meta_extra=meta_extra, **asdict(TrainConfig()))
    save_checkpoint(model, MODEL_PATH)
    model, meta = load_model(MODEL_PATH, expect_D=attrs["spatial_dim"])

    # 2. averaging widths on the validation split
    cfg = EvalConfig()
    sel = errors.select_widths(model, meta, val_u, cfg)
    print("validation, mean change of d against the baseline:")
    print("  V by xi:    " + "  ".join(f"{x}: {v:+.1%}" for x, v in sel["xi_scores"].items()))
    print("  R by sigma: " + "  ".join(f"{x}: {v:+.1%}" for x, v in sel["sigma_scores"].items()))
    print(f"  chosen xi = {sel['xi']}, sigma = {sel['sigma']}")

    # 3. test errors
    err = errors.rollout_errors(model, meta, test_u, sel["xi"], sel["sigma"],
                                float(attrs["dtau_sample"]), cfg)
    print(f"saved {errors.save(err, sel)}  ({test_u.shape[0]} test trajectories, all kept; "
          "diverged rollouts: " + ", ".join(f"{PREDICTORS[n]} {b}" for n, b in err["n_blowups"].items())
          + ")")

    # 4. statistics
    print(f"saved {statistics.save(statistics.significance(err['d'], cfg))}")


if __name__ == "__main__":
    main()
