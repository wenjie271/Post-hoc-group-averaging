"""Two-sample classifier and Gaussian MMD for the distribution-shift experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from averaging.transforms import rest_views
from data import aggregates, iter_jets
from polynomial.projection import truncated_normal, unpack

WINDOWS = [(0.05, 0.2), (0.1, 0.2), (0.3, 0.2), (0.3, 0.3)]
METHODS = [("so2", None, None), ("so3", None, None)] + [
    (axis, s, b) for s, b in WINDOWS for axis in ("longitudinal", "transverse")
] + [("collider", None, None)]


def rotation_z(angle):
    matrix = np.broadcast_to(np.eye(4), (len(angle), 4, 4)).copy()
    matrix[:, 1, 1] = matrix[:, 2, 2] = np.cos(angle)
    matrix[:, 2, 1] = np.sin(angle)
    matrix[:, 1, 2] = -np.sin(angle)
    return matrix


def boost(rho, axis):
    matrix = np.empty((len(rho), 4, 4))
    matrix[:, 0, 0] = np.cosh(rho)
    matrix[:, 0, 1:] = matrix[:, 1:, 0] = np.sinh(rho)[:, None] * axis
    matrix[:, 1:, 1:] = np.eye(3) + (np.cosh(rho) - 1)[:, None, None] * (
        axis[:, :, None] * axis[:, None, :])
    return matrix


def move(features, rng, method, sigma, bound):
    """Draw one matrix per source jet, unlike the shared lists used for averaging."""
    n, a, b = unpack(features)
    count = len(n)
    axis = np.broadcast_to([0., 0., 1.], (count, 3))
    if method == "so2":
        matrix = rotation_z(rng.uniform(0, 2 * np.pi, count))
    elif method == "so3":
        matrix = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
        matrix[:, 1:, 1:] = Rotation.random(count, random_state=rng).as_matrix()
    elif method == "collider":
        e, x, y, z = a.T
        matrix = boost(-np.arctanh(z / e), axis) @ rotation_z(-np.arctan2(y, x))
    else:
        rho = truncated_normal(rng, count, sigma, bound)
        if method == "transverse":
            phi = rng.uniform(0, 2 * np.pi, count)
            axis = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(count)))
        matrix = boost(rho, axis)
    moved = matrix @ b @ matrix.swapaxes(1, 2)
    i, j = np.triu_indices(4)
    return np.column_stack((n, (matrix @ a[..., None])[..., 0], moved[:, i, j]))


def rest_aggregates(data, original):
    # Work on all particles here, including those beyond the network's top 100.
    views = np.empty((4, *original.shape))
    start = 0
    for p4, mask, _ in iter_jets(data, "test", batch_size=2048):
        rows = slice(start, start + len(p4))
        np.testing.assert_array_equal(aggregates(p4, mask).astype(np.float32), original[rows])
        for i, view in enumerate(rest_views(p4, mask)):
            views[i, rows] = aggregates(view.astype(np.float64), mask)
        start += len(p4)
    return views


def kernel(x, y, bandwidth2):
    xx = np.einsum("bid,bid->bi", x, x)
    yy = np.einsum("bid,bid->bi", y, y)
    d = np.maximum(xx[:, :, None] + yy[:, None, :] - 2 * (x @ y.swapaxes(1, 2)), 0.)
    return sum(np.exp(-d / (2 * s * bandwidth2)) for s in (0.25, 1., 4.)).mean((1, 2)) / 3


def compare(x, y, order, seed, bandwidth2):
    """Use disjoint source jets across classes and across training and test sets."""
    a, b, c, d = order.reshape(4, -1)
    labels = np.repeat([0, 1], len(a))
    model = HistGradientBoostingClassifier(max_iter=160, min_samples_leaf=50,
        max_leaf_nodes=31, learning_rate=0.1, l2_regularization=1.,
        early_stopping=False, random_state=seed)
    model.fit(np.concatenate((x[a], y[c])), labels)
    scores = model.predict_proba(np.concatenate((x[b], y[d])))[:, 1]
    # Independent halves of 200-jet blocks give an unbiased MMD² estimate.
    u, v = order.reshape(2, -1)
    X, Y = (arr[idx].reshape(-1, 2, 100, 15) for arr, idx in ((x, u), (y, v)))
    mmd2 = []
    for i in range(0, len(X), 8):
        x0, x1 = X[i:i+8].swapaxes(0, 1)
        y0, y1 = Y[i:i+8].swapaxes(0, 1)
        mmd2.extend(kernel(x0, x1, bandwidth2) + kernel(y0, y1, bandwidth2)
                    - kernel(x0, y1, bandwidth2) - kernel(y0, x1, bandwidth2))
    return roc_auc_score(labels, scores), np.mean(mmd2)


def transformed_samples(original, frames, streams):
    for key, stream in zip(METHODS, streams):
        rng = np.random.default_rng(stream.spawn(1)[0])
        yield key, move(original, rng, *key)
    # The separate rest-frame study used the second child of the run seed.
    draws = np.random.default_rng(streams[0]).integers(4, size=len(original))
    yield ("rest_pca", None, None), frames[draws, np.arange(len(original))]


def run(args):
    original = np.load(args.cache / "test_features.npy").astype(np.float64)
    train = np.load(args.cache / "train_features.npy", mmap_mode="r")
    scaler = json.loads((args.cache / "scaler.json").read_text())
    mean, std = np.array(scaler["mean"]), np.array(scaler["std"])
    pilot = train[np.random.default_rng(42).choice(len(train), 1024, replace=False)]
    bandwidth2 = np.median(pdist((pilot - mean) / std, metric="sqeuclidean"))
    x = (original - mean) / std
    frames = rest_aggregates(args.data, original)
    results = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "method", "sigma", "bound", "classifier_auc", "mmd_squared"])
        for seed in args.seeds:
            split, *streams = np.random.SeedSequence(seed).spawn(1 + len(METHODS))
            order = np.random.default_rng(split).permutation(len(x))
            for key, y in transformed_samples(original, frames, streams):
                pair = compare(x, (y - mean) / std, order, seed, bandwidth2)
                writer.writerow([seed, *key, *pair])
                results.setdefault(key, []).append(pair)
            stream.flush()
    for key, pairs in results.items():
        auc, mmd = np.mean(pairs, axis=0)
        print(*key, f"AUC {auc:.5f}, MMD² {mmd:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("results/cache"))
    parser.add_argument("--seeds", type=int, nargs="+", default=range(42, 52))
    parser.add_argument("--output", type=Path, default=Path("results/shift.csv"))
    run(parser.parse_args())
