"""Generate the synthetic Lorentz results for Section 4.8.1."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from controls import RIDGE_ALPHAS, calibration_maps, random_projection_mses, random_subspaces, ridge_paths
from core import (
    NOISE_SD, base_models, boost_variances, euclidean_o4, exact_o3,
    fit_ridge, gaussian_mse, gram_features, population_l2_gram, sample_case,
    sample_spatial_matrix, spatial_actions, transform_coefficients, weyl,
)

SIZES = (100, 300, 1000, 3000, 5000)
DISTRIBUTIONS = (0.0, 1.0)


def regression(seeds, quick):
    for seed in seeds:
        for s in DISTRIBUTIONS:
            for n in SIZES[:2] if quick else SIZES:
                case = sample_case(seed, n, s)
                models = base_models(case)
                diagnostics = boost_variances(case, models)
                for name, coef in models.items():
                    mse = np.mean((case.y_test - case.raw_test @ coef) ** 2)
                    yield seed, s, n, name, "test_mse", mse
                    yield seed, s, n, name, "boost_variance", diagnostics[name]


def controls(seeds, quick):
    for seed in seeds:
        # Controls at the isotropic training sizes quoted in the text.
        case = sample_case(seed, 300, 0.0)
        beta = fit_ridge(case.raw_train, case.y_train)
        cv_mse, grid = ridge_paths(case)
        yield seed, 0, 300, "ridge_cv", "test_mse", cv_mse
        for alpha, mse in zip(RIDGE_ALPHAS, grid):
            yield seed, 0, 300, f"ridge_{alpha:g}", "test_mse", mse
        random = random_projection_mses(case, beta, random_subspaces(seed))
        yield seed, 0, 300, "random_22", "test_mse", random.mean()
        predicted = case.raw_test @ euclidean_o4(beta)
        yield seed, 0, 300, "euclidean_o4", "test_mse", np.mean((case.y_test - predicted)**2)

        case = sample_case(seed, 100, 0.0)
        beta = fit_ridge(case.raw_train, case.y_train)
        projection = population_l2_gram(beta, case.s)
        test = gram_features(case.x_test)
        for size, matrix in calibration_maps(seed, case.s).items():
            distance = np.sqrt(np.mean((test @ (matrix @ beta - projection))**2))
            yield seed, 0, 100, f"l2_{size}", "rms_from_population", distance


def anisotropy(seeds, quick):
    for seed in seeds:
        for s in np.arange(0, 1.51, 0.25):
            for n in SIZES[:3]:
                case = sample_case(seed, n, s)
                beta = fit_ridge(case.raw_train, case.y_train)
                for name, coef in (("baseline", beta), ("weyl", weyl(beta))):
                    mse = np.mean((case.y_test - case.raw_test @ coef) ** 2)
                    yield seed, s, n, name, "test_mse", mse


def spatial(seeds, quick):
    """Compare population MSE to R(Qf) + E[(f-Qf)^2]/k for k Haar draws."""
    counts = np.array([1, 2, 4, 8, 16, 32, 64])
    for seed in seeds:
        for s in DISTRIBUTIONS:
            for n in SIZES[:1] if quick else SIZES:
                case = sample_case(seed, n, s)
                beta = fit_ridge(case.raw_train, case.y_train)
                projected = exact_o3(beta)
                risk = gaussian_mse(projected - case.target, s) + NOISE_SD**2
                theory = risk + gaussian_mse(beta - projected, s) / counts
                rng = np.random.default_rng(np.random.SeedSequence([seed, round(s * 1000), n, 6200]))
                estimates = []
                for _ in range(1 if quick else 8):
                    draws = spatial_actions(sample_spatial_matrix(rng, 32, counts[-1]))
                    transformed = transform_coefficients(beta, draws)
                    means = np.cumsum(transformed, axis=1)[:, counts - 1] / counts[:, None]
                    estimates.append(gaussian_mse(means - case.target, s) + NOISE_SD**2)
                    # Preserve the random stream after the independent invariance probes.
                    rng.normal(size=(32, 3, 3))
                for k, measured, predicted in zip(counts, np.mean(estimates, axis=(0, 1)), theory):
                    yield seed, s, n, f"o3_{k}", "population_risk", measured
                    yield seed, s, n, f"o3_{k}", "risk_law", predicted


def run(study, output, quick):
    """Keep the individual results and two-sided pointwise Student-t intervals."""
    groups = defaultdict(list)
    seeds = range(2 if quick else 20)
    columns = ("s", "n_train", "model", "metric")
    with (output / f"{study.__name__}_seeds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("seed", *columns, "value"))
        for seed, *group, value in study(seeds, quick):
            writer.writerow((seed, *group, value))
            groups[tuple(group)].append(value)
    path = output / f"{study.__name__}.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow((*columns, "sigma_ratio", "count", "mean", "ci95_low", "ci95_high"))
        for key, values in groups.items():
            s = key[0]
            ratio = (1 + 0.5*s) / (1 - 0.3*s)
            count = len(values)
            mean = np.mean(values)
            margin = t.ppf(0.975, count - 1) * np.std(values, ddof=1) / np.sqrt(count)
            writer.writerow((*key, ratio, count, mean, mean - margin, mean + margin))
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    studies = {f.__name__: f for f in (regression, controls, anisotropy, spatial)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *studies], nargs="?", default="all")
    parser.add_argument("--quick", action="store_true", help="smoke test with two seeds")
    parser.add_argument("--output", type=Path, help="directory for seed and summary CSVs")
    args = parser.parse_args()
    output = args.output or Path("results_quick" if args.quick else "results")
    output.mkdir(parents=True, exist_ok=True)
    for name, study in studies.items():
        if args.study in ("all", name):
            run(study, output, args.quick)
