"""Recompute the jet tables and paired AUC differences from per-seed measurements."""
import argparse
import csv
import json
from operator import itemgetter
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "averaging"))
from particlenet import paired, save, summarize


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def index(rows, *names):
    """Group by study settings, then by seed for paired comparisons."""
    groups = {}
    settings = itemgetter(*names)
    for row in rows:
        key = settings(row)
        by_seed = groups.setdefault(key, {})
        seed = int(row["seed"])
        if seed in by_seed:
            raise ValueError(f"Duplicate seed {seed} for {key}")
        by_seed[seed] = row
    return groups


def comparison(args):
    args.out.mkdir(parents=True, exist_ok=True)
    pn = read(args.particlenet)
    methods = index(pn, "method")
    if any(group.keys() != methods["raw"].keys() for group in methods.values()):
        raise ValueError("ParticleNet methods must cover the same seeds")
    pn.sort(key=lambda row: int(row["seed"]))
    for row in pn:
        for key in row.keys() - {"method"}:
            row[key] = float(row[key])
    save(args.out / "table6.csv", list(summarize(pn)))

    if args.lorentznet.is_dir():
        runs = [json.loads(p.read_text()) for p in sorted(args.lorentznet.glob("*/run.json"))]
        if not runs:
            raise ValueError("No trained LorentzNet runs found")
    else:
        runs = read(args.lorentznet)
    for row in runs:
        row["n_train"] = int(row["n_train"])
    full, small = [], []
    for method in ("raw", "lab_four_views", "collider_aligned_k4"):
        full.append(summary(f"ParticleNet-Lite {method}", methods[method].values(), "rej_50"))
    poly = index(read(args.polynomial), "method", "n_train")
    for (variant, recipe, size), group in index(runs, "variant", "recipe", "n_train").items():
        if recipe != "subset":
            full.append(summary(f"LorentzNet {variant} {recipe}", group.values(), "rej50"))
        elif variant == "massive":
            seeds = sorted(group)
            auc = [float(group[s]["auc"]) for s in seeds]
            gap = np.mean([float(group[s]["validation_auc_gap"]) for s in seeds])
            for method in ("exact_weyl", "invariant_logistic"):
                reference = poly[method, str(size)]
                baseline = [float(reference[s]["auc"]) for s in seeds]
                small.append(dict(n_train=size, seeds=len(seeds), reference=method,
                                  auc=np.mean(auc), validation_auc_gap=gap, **paired(auc, baseline)))
    save(args.out / "table7.csv", full)
    if small:
        save(args.out / "subsets.csv", sorted(small, key=lambda r: r["n_train"]))
    print(f"Wrote performance summaries to {args.out}")


def summary(model, rows, rejection):
    auc = [float(row["auc"]) for row in rows]
    return dict(model=model, seeds=len(auc), auc=np.mean(auc),
                auc_sd=np.std(auc, ddof=1) if len(auc) > 1 else "",
                rej50=np.mean([float(row[rejection]) for row in rows]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particlenet", type=Path, default=HERE / "reference/particlenet.csv")
    parser.add_argument("--lorentznet", type=Path, default=HERE / "reference/lorentznet.csv",
                        help="Reference CSV or directory containing trained runs")
    parser.add_argument("--polynomial", type=Path, default=HERE / "polynomial/figure6.csv")
    parser.add_argument("--out", type=Path, default=Path("results/comparison"))
    comparison(parser.parse_args())
