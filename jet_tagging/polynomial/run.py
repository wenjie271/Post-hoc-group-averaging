"""Train and evaluate the cubic jet tagger and the two invariant baselines."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr, t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import torch

from projection import (DEGREES, INV_DEGREES, TERMS, average, banks, design,
                        invariants, project)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import balanced_indices
from controls import column_scaling, projection_controls

SIZES = [2**i for i in range(8, 20)] + [1_600_000]
WINDOWS = [(0.3, 0.3), (0.05, 0.2), (0.1, 0.2), (0.3, 0.2)]


def scale(x):
    x = np.asarray(x, dtype=np.float64)
    std = x.std(0)
    std[std == 0] = 1
    return x.mean(0), std


def adam(x, y, val, y_val, seed, epochs, device, scaler=None, penalty=1e-4):
    """For raw inputs expand standardized aggregates. Invariant inputs are ready."""
    torch.manual_seed(seed)
    degrees = (INV_DEGREES if scaler is None else DEGREES)[1:]
    model = torch.nn.Linear(len(degrees), 2).to(device)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    penalties = torch.tensor([penalty * math.factorial(d) for d in degrees], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=3)
    x = torch.tensor(x, dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.long, device=device)
    val = torch.tensor(val, dtype=torch.float32, device=device)
    if scaler is not None:
        mean, std = (torch.tensor(v, dtype=torch.float32, device=device) for v in scaler)
        indices = [torch.tensor([term for term in TERMS if len(term) == d], device=device)
                   for d in range(1, 4)]

    def features(z):
        if scaler is None:
            return z
        z = (z - mean) / std
        return torch.cat([z[:, ids].prod(-1) for ids in indices], dim=1)

    validation = [features(batch) for batch in val.split(4096)] if scaler is not None else [val]
    best_auc = -np.inf
    for epoch in range(1, epochs + 1):
        rng = torch.Generator().manual_seed(seed * 1000 + epoch)
        # Match the DataLoader's base-seed draw before its permutation.
        torch.empty((), dtype=torch.int64).random_(generator=rng)
        for ids in torch.randperm(len(x), generator=rng).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(features(x[ids])), y[ids])
            reg = (model.weight.square().sum(0) * penalties).sum() if scaler is not None else (
                model.weight.square() * penalties).sum()
            (loss + reg).backward()
            optimizer.step()
        with torch.no_grad():
            logits = torch.cat([model(z) for z in validation])
            auc = roc_auc_score(y_val, (logits[:, 1] - logits[:, 0]).cpu().numpy())
            scheduler.step(auc)
            if auc > best_auc:
                best_auc = auc
                w = torch.cat((model.bias[:, None], model.weight), dim=1).double()
                best = (w[1] - w[0]).cpu().numpy()
    return best


def logistic(x, y, val, val_y, grid=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6), tol=1e-9, steps=4000):
    best_auc = -np.inf
    for penalty in grid:
        fit = LogisticRegression(C=1 / (len(y) * penalty), tol=tol, max_iter=steps).fit(x, y)
        auc = roc_auc_score(val_y, fit.decision_function(val))
        if auc > best_auc:
            best_auc = auc
            best = np.r_[fit.intercept_, fit.coef_[0]]
    return best


def converged_fit(train, labels, scaler, columns, z, val_y):
    """Fit in column-scaled coordinates and return the original polynomial."""
    mean, std = scaler
    center, spread = columns
    x = (design((train - mean) / std)[:, 1:] - center) / spread
    val = (z[:len(val_y), 1:] - center) / spread
    fit = logistic(x, labels, val, val_y, grid=(100., 10., 1., .1, .01, .001), tol=1e-6, steps=2000)
    fit[1:] /= spread
    fit[0] -= fit[1:] @ center
    return fit


def metrics(scores, val_y, test_y, multiplicity=None, direct_fit=False):
    val, test = np.split(scores, [len(val_y)])
    fpr, tpr, thresholds = roc_curve(val_y, val, drop_intermediate=False)
    # Preserve the validation tie convention used in the two direct fits.
    if direct_fit:
        fraction = val_y.mean()
        objective = tpr * fraction + (1 - fpr) * (1 - fraction)
    else:
        objective = np.rint(tpr * val_y.sum()) + np.rint((1 - fpr) * (len(val_y) - val_y.sum()))
    threshold = thresholds[np.argmax(objective)]
    fpr, tpr, _ = roc_curve(test_y, test)

    def rejection(efficiency):
        return 1 / max(1 / (len(test_y) - test_y.sum()), np.interp(efficiency, tpr, fpr))

    return dict(auc=roc_auc_score(test_y, test), accuracy=np.mean((test >= 0) == test_y),
                calibrated_accuracy=np.mean((test >= threshold) == test_y),
                rej30=rejection(.3), rej50=rejection(.5), threshold=threshold,
                spearman=spearmanr(test, -multiplicity).statistic if multiplicity is not None else "")


def matrix(x, scaler):
    """Build the evaluation design in batches to limit temporary storage."""
    mean, std = scaler
    result = np.empty((len(x), len(TERMS)))
    for start in range(0, len(x), 4096):
        sl = slice(start, start + 4096)
        result[sl] = design((x[sl] - mean) / std)
    return result


def direct_features(x):
    out = np.empty((len(x), 17))
    for start in range(0, len(x), 32768):
        sl = slice(start, start + 32768)
        out[sl] = invariants(x[sl])[:, 1:]
    return out


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, strict=False):
    """Paired AUC contrasts in Section 4.8.3 and Appendix B.3."""
    groups = {}
    for r in rows:
        groups.setdefault((r["n_train"], r["method"]), {})[r["seed"]] = r["auc"]
    for (n, method), values in groups.items():
        references = ["converged" if method == "converged_weyl" else "raw"]
        if strict and method in ("so2", "invariant_logistic"):
            references.append("exact_weyl")
        for reference in references:
            base = groups[n, reference]
            diff = np.array([v - base[s] for s, v in values.items()])
            k = len(diff)
            half = t.ppf(.975, k-1) * diff.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
            yield dict(n_train=n, method=method, seeds=k, auc=np.mean(list(values.values())),
                       reference=reference, delta=diff.mean(), low=diff.mean()-half, high=diff.mean()+half)


def run(args):
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    x, y = {}, {}
    for split in ("train", "val", "test"):
        x[split], y[split] = (np.load(args.cache / f"{split}_{k}.npy") for k in ("features", "labels"))
    test, test_y = x["test"], y["test"]
    print(f"Multiplicity-only test AUC: {roc_auc_score(test_y, -test[:, 0]):.6f}", flush=True)
    if not args.strict:
        params = json.loads((args.cache / "scaler.json").read_text())
        scaler = tuple(np.array(params[k]) for k in ("mean", "std"))
        val, val_y = x["val"], y["val"]
        both = np.vstack((val, test))
        z = matrix(both, scaler)
        inv = invariants(both)
        if args.controls:
            columns = column_scaling(x["train"], y["train"], scaler)
        else:
            direct = direct_features(x["train"])
            inv_mean, inv_std = scale(direct)
            direct = (direct - inv_mean) / inv_std
    rows = []
    for seed in args.seeds:
        for n in args.sizes:
            print(f"seed {seed}, size {n}", flush=True)
            ids = (slice(None) if n == len(x["train"]) and not args.strict
                   else balanced_indices(y["train"], seed, n))
            if args.strict:
                by_class = ids.reshape(2, -1)
                hold = np.arange(n // 2) % 5 == 0
                ids, held = by_class[:, ~hold].ravel(), by_class[:, hold].ravel()
                val, val_y = x["train"][held], y["train"][held]
                both = np.vstack((val, test))
                scaler = scale(x["train"][ids])
                z, inv = matrix(both, scaler), invariants(both)
                fit_inv = direct_features(x["train"][ids])
                inv_mean, inv_std = scale(fit_inv)
                fit_inv = (fit_inv - inv_mean) / inv_std
            elif not args.controls:
                fit_inv = direct[ids]
            train, labels = x["train"][ids], y["train"][ids]
            coef = adam(train, labels, val, val_y, seed, args.epochs, args.device, scaler)
            scores = {"raw": z @ coef, "exact_weyl": inv @ project(coef, *scaler)}
            if args.controls:
                scores.update(projection_controls(coef, scaler, both, z, len(val), seed))
                for penalty in (1e-5, 1e-3, 1e-2, .1, 1.):
                    fit = adam(train, labels, val, val_y, seed, args.epochs, args.device, scaler, penalty)
                    scores[f"raw_lambda_{penalty:g}"] = z @ fit
                order = np.argsort(ids)
                fit = converged_fit(train[order], labels[order], scaler, columns, z, val_y)
                scores["converged"] = z @ fit
                scores["converged_weyl"] = inv @ project(fit, *scaler)
            else:
                for method, mats in banks(WINDOWS if args.windows else WINDOWS[:1], args.strict):
                    scores[method] = z @ average(coef, *scaler, mats)
                all_inv = (inv[:, 1:] - inv_mean) / inv_std
                val_inv = all_inv[:len(val)]
                for method, w in [
                    ("invariant_logistic", logistic(fit_inv, labels, val_inv, val_y)),
                    ("invariant_adam", adam(fit_inv, labels, val_inv, val_y, seed, args.epochs, "cpu")),
                ]:
                    scores[method] = all_inv @ w[1:] + w[0]
            for method, score in scores.items():
                mult = test[:, 0] if method == "exact_weyl" else None
                direct_fit = not args.strict and method.startswith("invariant_")
                results = [metrics(s, val_y, test_y, mult, direct_fit) for s in np.atleast_2d(score)]
                row = results[0]
                if len(results) > 1:  # Average metrics, not logits, over random subspaces.
                    row = {k: np.mean([r[k] for r in results]) if k not in ("threshold", "spearman")
                           else "" for k in row}
                rows.append(dict(n_train=n, seed=seed, method=method, **row))
            save(args.output / "metrics.csv", rows)
    save(args.output / "auc.csv", list(summarize(rows, args.strict)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("results/cache"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--strict", action="store_true", help="Hold out every fifth training jet per class")
    modes.add_argument("--controls", action="store_true", help="Run the small-size controls")
    modes.add_argument("--windows", action="store_true", help="Include all four boost windows")
    args = parser.parse_args()
    if args.device is None:
        args.device = "cpu" if args.strict or not torch.cuda.is_available() else "cuda"
    if args.sizes is None:
        args.sizes = SIZES[:6] if args.strict or args.controls else SIZES
    if args.epochs < 1 or ((args.strict or args.controls) and max(args.sizes) > 8192):
        parser.error("Use positive epochs and sizes up to 8192 for strict budgets and controls")
    run(args)
