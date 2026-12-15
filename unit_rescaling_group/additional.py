"""Frame choices, shift severity, coefficient controls, and calibration size."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from data import rng
from features import allowed, change_units, design, dictionary, output_factor, rescaled_design
from models import PENALTIES, bernoulli_kl, fit_linear, nrmse
from projections import empirical_l2, frame_sections
from run import (TEST_UNITS, TRAINING_UNITS, fit_models, fitting_data, fitting_designs,
                 physical_data, row_units, test_units, write_csv)


STUDY = "compare-methods"  # Share the baseline data and unit draws with Table 4.
SHIFTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
CALIBRATION = (30, 100, 300, 1000, 3000, 10000, 30000, 100000)


def frames(X, train, U, v, exponents, beta):
    """Return predictions, in-range shares and distances to the training box."""
    low, high = np.log10(train).min(axis=0), np.log10(train).max(axis=0)
    tol = 64 * np.finfo(float).eps * np.maximum(1, np.maximum(abs(low), abs(high)))
    names = ("rho", "mu", "V", "A", "ell") if X.shape[1] == 5 else ("rho", "mu", "V", "ell")
    log_x = np.log(X)

    def canonical(log_g):
        g = np.exp(log_g)
        points = change_units(X, U, g)
        prediction = output_factor(v, g) * (design(points, exponents) @ beta)
        y = np.log10(points)
        excess = np.maximum(low - y, y - high)
        distance = np.where(excess <= tol, 0, excess).max(axis=1)
        return prediction, distance == 0, distance

    result = {}
    for pivot in frame_sections(U):
        key = "pivot_" + "_".join(names[i] for i in pivot)
        result[key] = canonical(log_x[:, pivot] @ np.linalg.inv(U[:, pivot]))
    predictions, inside, distance = [np.column_stack(items) for items in zip(*result.values())]
    # Use a continuous fallback only when every pivot is outside the box.
    near = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / 0.1)
    weights = np.where(inside.any(axis=1, keepdims=True), inside, near)
    weights /= weights.sum(axis=1, keepdims=True)
    result["frame_average"] = (predictions.mean(axis=1), inside.mean(axis=1), None)
    result["range_weighted"] = ((weights * predictions).sum(axis=1), (weights * inside).sum(axis=1), None)
    result["least_squares"] = canonical((log_x - np.log(train).mean(axis=0)) @ np.linalg.pinv(U))
    return result


def control_coefficients(task, seed, data, Phi, beta, draws):
    """Mask a frozen fit or refit it with a fixed penalty."""
    generator = rng(STUDY, task, seed, "weyl_controls", "uniform_feature_subsets")
    scale = np.sqrt(np.mean(Phi["train"]**2, axis=0))
    largest = np.argsort(-np.abs(beta * scale), kind="stable")[:10]
    result = {"magnitude_mask": np.zeros_like(beta)}
    result["magnitude_mask"][largest] = beta[largest]
    target = "y_observed" if task == "regression" else "labels"
    for penalty in PENALTIES:
        result[f"penalty_{penalty:g}"], _ = fit_linear(
            Phi["train"], data["train"][target], Phi["validation"], data["validation"][target],
            task=task, penalties=(penalty,))
    for i in range(draws):
        indices = generator.choice(len(beta), size=10, replace=False)
        masked = np.zeros_like(beta)
        masked[indices] = beta[indices]
        result[f"mask_{i}"] = masked
    return csr_matrix(np.stack(list(result.values())))


def calibration(task, seed, training, U, v, exponents, beta, test, score, sizes):
    """Use nested prefixes of disjoint fitting and validation samples."""
    pool = {"calibration": physical_data(STUDY, task, seed, "calibration", max(sizes))}
    phi = fitting_designs(pool, STUDY, task, seed, training, U, v, exponents)["calibration"]
    mask = allowed(U, exponents, v)
    test_phi = design(test["X"], exponents[mask])
    predictions = {}
    split = int(0.8 * len(phi))
    for size in sizes:
        cut = int(0.8 * size)
        sample = np.concatenate((phi[:cut], phi[split:split + size - cut]))
        coef, _ = empirical_l2(sample, beta, mask)
        predictions[size] = test_phi @ coef[mask]
    reference = predictions[max(sizes)]
    for size, prediction in predictions.items():
        relative = np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
        yield f"l2_{size}", "relative_distance", relative
        yield f"l2_{size}", "error", score(prediction)


def study_rows(task, seed, training, study, quick):
    n, n_test, n_units = (256, 256, 2) if quick else (2000, 10000, 16)
    data = fitting_data(STUDY, task, seed, n, n, 512 if quick else 10000)
    U, v, exponents = dictionary(task)
    Phi = fitting_designs(data, STUDY, task, seed, training, U, v, exponents)
    models, _ = fit_models(task, data, Phi, U, v, exponents, n)
    beta = models["baseline"][1]
    train = change_units(data["train"]["X"], U, row_units(STUDY, task, seed, "train", n, training))
    score_fn, target = (nrmse, "y_star") if task == "regression" else (bernoulli_kl, "logits_star")
    if study == "controls":
        coefficients = control_coefficients(task, seed, data, Phi, beta, 4 if quick else 200)
    shifts = SHIFTS if study == "shift" and not quick else TEST_UNITS.values()
    for s in shifts:
        test = physical_data(STUDY, task, seed, f"ID_independent_severity_{s:g}", n_test,
                             independent_test=True)
        X, y = test["X"], test[target]
        units = [g for _, g in test_units(STUDY, task, seed, s, n_units)]

        def score(prediction):
            return score_fn(prediction, y)

        if study == "frames":
            base = frames(X, train, U, v, exponents, beta)
            scores, deviations = defaultdict(list), defaultdict(list)
            for g in units:
                shifted = frames(change_units(X, U, g), train, U, v, exponents, beta)
                for name, (prediction, _, _) in shifted.items():
                    converted = output_factor(v, g) * prediction
                    reference = base[name][0]
                    scores[name].append(score(converted))
                    deviations[name].append(np.linalg.norm(converted - reference) / np.linalg.norm(reference))
            for name, (prediction, inside, distance) in base.items():
                yield s, name, "error", np.mean(scores[name])
                yield s, name, "in_range", inside.mean()
                yield s, name, "equivariance_error", max(deviations[name])
                if name == "pivot_rho_mu_V" and task == "regression" and training == "fixed_units" and s == 0:
                    for label, keep in (("inside", inside), ("outside_0.25_0.5", (distance > 0.25) & (distance <= 0.5))):
                        if keep.any():
                            yield s, name, label, score_fn(prediction[keep], y[keep])
        elif study == "shift":
            for name in ("baseline", "weyl_projection", "empirical_l2"):
                powers, coef = models[name]
                factors = np.exp(np.log(units) @ (v - powers @ U.T).T)
                predictions = design(X, powers) @ (coef[:, None] * factors.T)
                yield s, name, "error", np.mean([score(column) for column in predictions.T])
        elif study == "controls":
            design_test = design(X, exponents)
            scores = []
            for g in units:
                shifted = rescaled_design(design_test, U, exponents, v, g)
                scores.append([score(p) for p in coefficients @ shifted.T])
            means = np.mean(scores, axis=0)
            yield s, "magnitude_mask", "error", means[0]
            for penalty, value in zip(PENALTIES, means[1:]):
                yield s, f"penalty_{penalty:g}", "error", value
            weyl = score(design_test @ models["weyl_projection"][1])
            for value in means[1 + len(PENALTIES):]:
                yield s, "random_mask", "error", value
                yield s, "random_mask", "beats_weyl", float(value < weyl)
        else:
            sizes = CALIBRATION[:4] if quick else CALIBRATION
            for name, metric, value in calibration(task, seed, training, U, v, exponents, beta, test, score, sizes):
                yield s, name, metric, value
            break  # Distances in Appendix C use the fixed-unit test set.


def run(study, seeds, output, quick):
    groups = defaultdict(lambda: defaultdict(list))
    for seed in range(seeds):
        for task in ("regression", "classification"):
            for training in TRAINING_UNITS:
                print(study, seed, task, training, flush=True)
                for s, name, metric, value in study_rows(task, seed, training, study, quick):
                    groups[task, training, s, name, metric][seed].append(float(value))
    summary = []
    rates = defaultdict(dict)
    for (task, training, s, name, metric), group in groups.items():
        observations = np.array(list(group.values()))
        means = observations.mean(axis=1)
        summary.append(dict(task=task, training_units=training, shift_decades=s, method=name,
                            metric=metric, seeds=len(group), mean=means.mean(),
                            sample_sd=means.std(ddof=1) if len(means) > 1 else 0,
                            median=np.median(observations), maximum=observations.max()))
        if metric == "relative_distance" and means.mean() > 0:
            rates[task, training][int(name.removeprefix("l2_"))] = means.mean()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    if rates:
        rows = []
        for (task, training), curve in rates.items():
            slope = np.polyfit(np.log(list(curve)), np.log(list(curve.values())), 1)[0]
            rows.append(dict(task=task, training_units=training, exponent=-slope))
        write_csv(output / "rates.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["frames", "shift", "controls", "calibration"])
    parser.add_argument("--quick", action="store_true", help="one seed and reduced sample sizes")
    parser.add_argument("--seeds", type=int, help="number of seeds (10 by default)")
    parser.add_argument("--output", type=Path, help="directory for summary.csv")
    args = parser.parse_args()
    if args.seeds is not None and args.seeds <= 0:
        parser.error("--seeds must be positive")
    folder = args.output or Path("results") / (args.study + ("_quick" if args.quick else ""))
    run(args.study, args.seeds or (1 if args.quick else 10), folder, args.quick)
