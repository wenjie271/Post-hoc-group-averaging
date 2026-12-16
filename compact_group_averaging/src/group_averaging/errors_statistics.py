"""The numbers of the paper's tables and figures, from the result files of errors.py (no model calls).

    python errors_statistics.py      # -> config.statistics_file (JSON)

Contents (md/theory.md has the definitions):
    vrmse_table   per dataset and start, per row op and column: mean VRMSE over trajectories and fields,
                  mean and std over the seeds (std None for deterministic ops)
    asymmetry     per dataset, start and group of the VRMSE table: A_1 / R(M) in VMSE at the first predicted
                  frame, the rollout asymmetry in VRMSE (shift groups), and their p-values: two-sided paired
                  sign-flip test over trajectories, Holm-corrected over the tests of the dataset
    losses        VRMSE of one field vs time index, mean over trajectories and seeds
    nscan         VMSE at the first predicted frame vs n, the spread, the baseline; and the split
                  A_t + D_t + V_t of the gain of the largest n, per seed
Seeds of different ops are paired by index (args.seeds); the deterministic ops have one seed.
"""

import json

import numpy as np
import torch

import args
import config as cfg
from errors import result_path
from funcs import Op

N_IN = cfg.n_steps_input

# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------


def sign_flip_p(d, rng) -> float:
    """Two-sided p-value of the paired sign-flip test for mean(d) = 0; d: (N,) paired differences.

    Under the null hypothesis each difference is equally likely positive or negative. Exact (all
    2^N sign patterns) for N <= 16, otherwise config.n_permutations random patterns."""
    d = np.asarray(d, dtype=float)
    observed = abs(d.mean()) * (1 - 1e-12)  # tolerance for rounding in the flipped means
    if len(d) <= 16:
        signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
        return float(np.mean(np.abs(signs @ d) / len(d) >= observed))
    signs = rng.choice([-1.0, 1.0], size=(cfg.n_permutations, len(d)))
    count = np.sum(np.abs(signs @ d) / len(d) >= observed)
    return float((count + 1) / (cfg.n_permutations + 1))


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values, in the order of p. Example: [0.01, 0.04, 0.03] -> [0.03, 0.06, 0.06]."""
    p = np.asarray(p, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def load_runs(dataset: str) -> dict:
    """Errors of all ops of a dataset in args.experiments as {(start, op label): run}, without the excluded
    trajectories. run = {"vrmse": (S, N, L, F), "spread": (S, N, L, F)}, S = number of seeds (1 for
    deterministic ops), L = n_steps_input + n_pred time indices."""
    excluded = args.excluded_trajectories.get(dataset, [])
    runs = {}
    for exp in args.experiments:
        if exp["dataset"] != dataset:
            continue
        for start in exp["starts"]:
            for op in exp["ops"]:
                files = [torch.load(result_path(dataset, start, op, seed), weights_only=True)
                         for seed in (args.seeds if op.random else [None])]
                for f in files:
                    if len(f["done"]) != f["n_trajectories"]:
                        raise RuntimeError(f"{dataset} t{start} {op.label}: unfinished result file; run errors.py")
                kept = [i for i in range(files[0]["n_trajectories"]) if i not in excluded]
                runs[(start, op.label)] = {key: np.stack([f["errors"][key].numpy()[kept] for f in files])
                                           for key in ("VRMSE", "spread")}
    return runs


def vmse(run) -> np.ndarray:
    """VMSE (S, N, L), mean over fields."""
    return (run["VRMSE"] ** 2).mean(axis=-1)


def at(v, column, rollout_sum):
    """v (..., L) at predicted frame `column` (1 = first), or for "Rollout" summed over the first rollout_sum
    predicted frames."""
    if column == "Rollout":
        return v[..., N_IN:N_IN + rollout_sum].sum(-1)
    return v[..., N_IN - 1 + column]


def fixed_g(runs, start, op):
    """The frozen op of the random op `op` as (VRMSE (S, N, L, F), VMSE (S, N, L)). At the first predicted
    frame it is the same model as op with n = 1 (the same first group element, errors.rollout_rng), and it
    is taken from that run, the run of the VRMSE table."""
    frozen = runs[(start, Op(op.mode, n=1, ax=op.ax, frozen=True).label)]["VRMSE"].copy()
    frozen[:, :, N_IN] = runs[(start, Op(op.mode, n=1, ax=op.ax).label)]["VRMSE"][:, :, N_IN]
    return frozen, (frozen ** 2).mean(axis=-1)


def table_groups(dataset) -> list:
    """One op per group of the VRMSE table's rows (e.g. S^1 n=1 and n=8 -> S^1 n=1), without the baseline."""
    groups = {}
    for op in args.tables[dataset]["rows"]:
        if op.mode != "none":
            groups.setdefault((op.mode, op.ax), op)
    return list(groups.values())


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def vrmse_table(dataset, runs) -> dict:
    """{start: [{"op": label, "cells": [[mean, std or None] per column]}]}, columns: spec columns + Rollout."""
    spec = args.tables[dataset]
    out = {}
    for start in sorted({s for s, _ in runs}):
        rows = []
        for op in spec["rows"]:
            cells = []
            for column in spec["columns"] + ["Rollout"]:
                per_seed = at(runs[(start, op.label)]["VRMSE"].mean(axis=-1), column, spec["rollout_sum"]).mean(axis=1)
                cells.append([float(per_seed.mean()), float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None])
            rows.append({"op": op.label, "cells": cells})
        out[start] = rows
    return out


def asymmetry_table(dataset, runs) -> dict:
    """{start: [{"op", "first", "p_first", "rollout", "p_rollout"}]} per group of the VRMSE table.

    first = A_1 / R(M) at the first predicted frame, VMSE: finite group R(M) - R(Q_G M) - Δ (Δ: the spread of
    the exact average), shift group R(M) - R(fixed g). rollout (shift groups only, else None): the same
    difference for the VRMSE summed over the rollout_sum first predicted frames, relative to the baseline's.
    Differences per trajectory, seeds averaged; p-values Holm-corrected over all tests of the dataset."""
    rollout_sum = args.tables[dataset]["rollout_sum"]
    rng = np.random.default_rng(cfg.statistics_seed)
    out, raw = {}, []  # raw: (row, key, p)
    for start in sorted({s for s, _ in runs}):
        baseline = runs[(start, "none")]
        r_m = vmse(baseline)[0]  # (N, L)
        rows = []
        for op in table_groups(dataset):
            row = {"op": op.label, "rollout": None, "p_rollout": None}
            if op.random:
                a_1 = at(r_m, 1, rollout_sum) - at(fixed_g(runs, start, op)[1].mean(axis=0), 1, rollout_sum)  # (N,)
            else:
                run = runs[(start, op.label)]
                delta = run["spread"][0, :, N_IN].mean(axis=-1)
                a_1 = at(r_m, 1, rollout_sum) - at(vmse(run)[0], 1, rollout_sum) - delta
            row["first"] = float(a_1.mean() / at(r_m, 1, rollout_sum).mean())
            raw.append((row, "p_first", sign_flip_p(a_1, rng)))
            if op.random:
                m = at(baseline["VRMSE"][0].mean(axis=-1), "Rollout", rollout_sum)  # (N,)
                g = at(fixed_g(runs, start, op)[0].mean(axis=-1).mean(axis=0), "Rollout", rollout_sum)
                row["rollout"] = float((m - g).mean() / m.mean())
                raw.append((row, "p_rollout", sign_flip_p(m - g, rng)))
            rows.append(row)
        out[start] = rows
    for (row, key, _), p in zip(raw, holm([p for _, _, p in raw])):
        row[key] = float(p)
    return out


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def losses(dataset, runs) -> dict:
    """{op label: VRMSE of the field (L,) vs time index (0..3: the input frames), mean over trajectories and seeds}."""
    spec = args.losses[dataset]
    return {op.label: runs[(spec["start"], op.label)]["VRMSE"][..., spec["field"]].mean(axis=(0, 1)).tolist()
            for op in spec["ops"]}


def nscan(runs) -> dict:
    """VMSE vs n at the first predicted frame and the split of the gain of the largest n (args.nscan).

    vmse, spread: per n, mean over seeds, trajectories and fields (spread None for n = 1); baseline: R(M).
    split: R_t(M) - R_t(Q_n M) = A_t + D_t + V_t per seed (S, T), t = 1..T predicted frames, mean over
    trajectories, with A_t = R_t(M) - R_t(fixed g), D_t = R_t(fixed g) - R_t(Q_1 M), V_t = R_t(Q_1 M) - R_t(Q_n M);
    total = R_t(M) - R_t(Q_n M), mean over seeds."""
    start, ops = args.nscan["start"], args.nscan["ops"]
    first = {op.n: vmse(runs[(start, op.label)])[:, :, N_IN].mean() for op in ops}
    spread = {op.n: runs[(start, op.label)]["spread"][:, :, N_IN].mean() for op in ops if op.n > 1}
    chain = [vmse(runs[(start, "none")]), fixed_g(runs, start, ops[0])[1], vmse(runs[(start, ops[0].label)]),
             vmse(runs[(start, ops[-1].label)])]  # M, fixed g, Q_1 M, Q_n M
    length = min(v.shape[-1] for v in chain)
    chain = [v[..., N_IN:length].mean(axis=1) for v in chain]  # (S, T), mean over trajectories
    terms = {key: (a - b).tolist() for key, a, b in zip(["A", "D", "V"], chain, chain[1:])}
    return {"n": [op.n for op in ops], "vmse": [float(first[op.n]) for op in ops],
            "spread": [float(spread[op.n]) if op.n > 1 else None for op in ops],
            "baseline": float(vmse(runs[(start, "none")])[:, :, N_IN].mean()),
            "split": {**terms, "total": (chain[0] - chain[-1]).mean(axis=0).tolist()}}


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    result = {"vrmse_table": {}, "asymmetry": {}, "losses": {}}
    for dataset in args.tables:
        runs = load_runs(dataset)
        result["vrmse_table"][dataset] = vrmse_table(dataset, runs)
        result["asymmetry"][dataset] = asymmetry_table(dataset, runs)
        if dataset in args.losses:
            result["losses"][dataset] = losses(dataset, runs)
        if dataset == args.nscan["dataset"]:
            result["nscan"] = nscan(runs)
    cfg.statistics_file.parent.mkdir(parents=True, exist_ok=True)
    cfg.statistics_file.write_text(json.dumps(result, indent=1))
    print(f"statistics saved to {cfg.statistics_file}")


if __name__ == "__main__":
    main()
