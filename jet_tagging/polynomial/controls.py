"""Least-squares projections and the column scaling used in Section 4.8.3."""
import numpy as np
from scipy.linalg import eigh, lstsq

from data import balanced_indices
from projection import design, invariants, project


def column_scaling(train, labels, scaler):
    """Scale the 815 columns on a fixed balanced 200k-jet sample for L-BFGS."""
    ids = np.sort(balanced_indices(labels, 42, 200_000))
    mean, std = scaler
    x = np.empty((len(ids), 815))
    for start in range(0, len(ids), 4096):
        sl = slice(start, start + 4096)
        x[sl] = design((train[ids[sl]] - mean) / std)[:, 1:]
    return x.mean(0), x.std(0)


def fit_projection(features, calibration, target):
    """Least-squares projection of baseline logits on unlabeled validation jets."""
    x = features[calibration]
    norm = np.linalg.norm(x, axis=0)
    norm[norm == 0] = 1
    weight = lstsq(x / norm, target)[0] / norm
    return features @ weight


def projection_controls(coef, scaler, both, z, n_val, seed):
    mean, std = scaler
    result = {"o4": invariants(both, euclidean=True) @ project(coef, mean, std, euclidean=True)}
    calibration = np.random.default_rng([20261127, seed, 1]).permutation(n_val)[:100_000]
    target = z[calibration] @ coef
    centered = z[calibration, 1:]
    center = centered.mean(0)
    centered -= center
    covariance = centered.T @ centered / (len(centered) - 1)
    axes = eigh(covariance, subset_by_index=(815 - 18, 814))[1]
    pca = np.column_stack((np.ones(len(z)), z[:, 1:] @ axes - center @ axes))
    result["pca"] = fit_projection(pca, calibration, target)
    rng = np.random.default_rng([20261127, seed, 2])
    # Match the original stream after the Euclidean projection check on 128
    # test examples and twelve QR rotations. These draws use no labels.
    rng.choice(len(z) - n_val, 128, replace=False)
    rng.standard_normal((12, 4, 4))
    result["random"] = []
    for _ in range(20):
        directions = np.linalg.qr(rng.standard_normal((816, 18)))[0]
        result["random"].append(fit_projection(z @ directions, calibration, target))

    return result
