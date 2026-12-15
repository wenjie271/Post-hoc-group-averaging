"""Attribution controls and empirical Gaussian L² projection."""

import numpy as np
from scipy import linalg
from sklearn.model_selection import KFold

from core import (
    GRAM_FEATURE_COUNT,
    RAW_FEATURE_COUNT,
    gram_features,
    raw_features,
    sample_inputs,
)


RIDGE_ALPHAS = np.logspace(-8, 2, 21)
RANDOM_DRAWS = 64
CALIBRATION_SIZES = (300, 1000, 10000, 100000)


def _ridge_path_features(train, labels, predict):
    """Predict at every strength using one thin SVD of the training design."""
    u, singular, vt = linalg.svd(train, full_matrices=False, check_finite=False)
    weights = singular[:, None] / (singular[:, None] ** 2 + RIDGE_ALPHAS)
    coefs = vt.T @ (weights * (u.T @ labels)[:, None])
    return predict @ coefs


def ridge_paths(case):
    """Fit five shuffled training-only folds, and refit all candidate strengths."""
    train, labels = case.raw_train, case.y_train
    folds = KFold(n_splits=5, shuffle=True, random_state=200000 + case.seed)
    cv_squared_error = np.zeros(RIDGE_ALPHAS.size)
    for fit, validation in folds.split(train):
        predictions = _ridge_path_features(
            train[fit], labels[fit], train[validation]
        )
        cv_squared_error += np.sum((predictions - labels[validation, None]) ** 2, axis=0)

    predictions = _ridge_path_features(train, labels, case.raw_test)
    test_mse = np.mean((predictions - case.y_test[:, None]) ** 2, axis=0)
    return test_mse[np.argmin(cv_squared_error)], test_mse


def random_subspaces(seed):
    """Draw orthonormal bases of uniform 22-dimensional monomial subspaces."""
    rng = np.random.default_rng(np.random.SeedSequence([300001, seed]))
    directions = rng.standard_normal((RANDOM_DRAWS, RAW_FEATURE_COUNT, GRAM_FEATURE_COUNT))
    bases, _ = np.linalg.qr(directions, mode="reduced")
    return bases


def random_projection_mses(case, baseline, subspaces):
    """Predict with each Euclidean least-squares coefficient projection Q Qᵀ β."""
    coordinates = np.einsum("bpi,p->bi", subspaces, baseline)
    projected = np.einsum("bpi,bi->pb", subspaces, coordinates)
    predictions = case.raw_test @ projected
    return np.mean((predictions - case.y_test[:, None]) ** 2, axis=0)


def calibration_maps(seed, s):
    """Fit each nested calibration prefix's 22-by-325 least-squares map.

    With Z the invariant features and X the raw features, solve the normal
    equations (ZᵀZ) B = ZᵀX by Cholesky, accumulating the two products in
    blocks. For any frozen raw fit β, Bβ is its invariant least-squares fit.
    """
    rng = np.random.default_rng(np.random.SeedSequence([400001, seed, round(100 * s)]))
    gram_cross = np.zeros((GRAM_FEATURE_COUNT, GRAM_FEATURE_COUNT))
    raw_cross = np.zeros((GRAM_FEATURE_COUNT, RAW_FEATURE_COUNT))
    maps = {}
    seen = 0
    for size in CALIBRATION_SIZES:
        while seen < size:
            batch_size = min(size - seen, 10000)
            inputs = sample_inputs(batch_size, s, rng)
            grams = gram_features(inputs)
            raw = raw_features(inputs)
            gram_cross += grams.T @ grams
            raw_cross += grams.T @ raw
            seen += batch_size
        maps[size] = linalg.solve(gram_cross, raw_cross, assume_a="pos")
    return maps
