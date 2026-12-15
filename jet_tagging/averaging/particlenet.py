"""Apply post-hoc averages to external ParticleNet-Lite checkpoints (Table 6)."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import t
from sklearn.metrics import roc_auc_score, roc_curve

from transforms import collider_views, eta, groups, reflections, rest_views, transform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import iter_jets

CONTRASTS = [
    ("lab_identity", "raw"),
    ("lab_identity_reflect_z", "lab_identity"),
    ("collider_aligned_k4", "lab_four_views"),
]


def features(p4, mask, reflect_eta=True):
    """Recompute the seven no-PID features for the retained particles."""
    energy, x, y, z = np.moveaxis(p4, -1, 0)
    E, X, Y, Z = [a.sum(axis=1, keepdims=True) for a in (energy, x, y, z)]
    jet_eta = eta(X, Y, Z)
    deta = eta(x, y, z) - jet_eta
    if reflect_eta:
        deta *= np.where(jet_eta < 0, -1., 1.)
    dphi = (np.arctan2(y, x) - np.arctan2(Y, X) + np.pi) % (2 * np.pi) - np.pi
    pt = np.hypot(x, y)
    logs = [np.log(np.maximum(a, 1e-20)) for a in
            (pt, energy, pt / np.maximum(np.hypot(X, Y), 1e-20), energy / np.maximum(E, 1e-20))]
    values = np.stack([deta, dphi, *logs, np.hypot(deta, dphi)], axis=-1)
    values = values.astype(np.float32) * mask[..., None]
    return {"points": values[..., :2], "features": values, "mask": mask[..., None].astype(np.float32)}


def load_predictor(model_dir, weights):
    """Expose both the trained softmax and the gap between its two input logits."""
    sys.path.insert(0, str(model_dir / "tf-keras"))
    import tensorflow as tf
    from tf_keras_model import get_particle_net_lite

    tf.keras.backend.clear_session()
    shapes = {"points": (100, 2), "features": (100, 7), "mask": (100, 1)}
    model = get_particle_net_lite(num_classes=2, input_shapes=shapes)
    model.load_weights(str(weights))
    head = model.layers[-1]
    linear = tf.keras.layers.Dense(2)
    logits = linear(head.input)
    linear.set_weights(head.get_weights())
    readout = tf.keras.Model(model.inputs, [model.output, logits[:, 1] - logits[:, 0]])

    @tf.function(reduce_retracing=True)
    def predict(inputs):
        return readout(inputs, training=False)

    def evaluate(inputs):
        probs, gap = predict(inputs)
        return probs.numpy(), gap.numpy()
    return evaluate


def score_batch(p4, mask, predict, views):
    """Average probabilities for group draws and pre-softmax gaps for frames."""
    prob, gap = predict(features(p4, mask))
    yield "raw", prob[:, 1], prob[:, 1] >= prob[:, 0], gap
    for name, draws in views:
        total = np.zeros_like(prob, dtype=np.float64)
        for view in draws:
            total += predict(features(transform(p4, view), mask))[0]
        avg = (total / len(draws)).astype(np.float32)
        yield name, avg[:, 1], avg[:, 1] >= avg[:, 0], None

    def frame_scores(frames):
        return np.stack([predict(features(v, mask, reflect_eta=False))[1] for v in frames])

    def average(name, gaps):
        mean = gaps.mean(axis=0, dtype=np.float64).astype(np.float32)
        return name, expit(mean.astype(np.float64)).astype(np.float32), mean >= 0, mean

    lab = frame_scores(reflections(p4))
    yield average("lab_identity", lab[:1])
    yield average("lab_identity_reflect_z", lab[[0, 2]])
    yield average("lab_four_views", lab)

    collider = collider_views(p4, mask)
    for name, frames in [("collider_aligned", collider), ("rest_pca", rest_views(p4, mask, collider))]:
        gaps = frame_scores(frames)
        yield average(name + "_k1", gaps[:1])
        yield average(name + "_k4", gaps)


def metrics(y, probability, prediction, baseline):
    # For each signal efficiency use the first (smallest) background efficiency.
    fpr, tpr, _ = roc_curve(y, probability, drop_intermediate=False)
    efficiencies, first = np.unique(tpr, return_index=True)
    f30, f50 = np.interp([.3, .5], efficiencies, fpr[first])
    fixed = np.count_nonzero((baseline != y) & (prediction == y))
    broken = np.count_nonzero((baseline == y) & (prediction != y))
    return dict(auc=roc_auc_score(y, probability), accuracy=np.mean((probability >= .5) == y),
                rej_30=1/f30 if f30 else np.inf, rej_50=1/f50 if f50 else np.inf,
                n_minus_plus=fixed, n_plus_minus=broken, net_correct=fixed - broken)


def evaluate(args, predict, seed):
    views = list(groups(args.views))
    labels, scores, predictions, gaps = [], {}, {}, {}
    remaining = args.limit
    for p4, mask, y in iter_jets(args.data, "test", batch_size=1024, top=100):
        p4, mask, y = p4[:remaining], mask[:remaining], y[:remaining]
        labels.append(y)
        for method, prob, pred, gap in score_batch(p4, mask, predict, views):
            scores.setdefault(method, []).append(prob)
            predictions.setdefault(method, []).append(pred)
            if gap is not None:
                gaps.setdefault(method, []).append(gap)
        remaining -= len(y)
        if remaining <= 0:
            break
    y = np.concatenate(labels)
    if len(np.unique(y)) != 2:
        raise ValueError("AUC requires both classes. Increase --limit to include quarks and gluons.")
    raw = np.concatenate(predictions["raw"])
    # In the frame experiment the raw probability was also reconstructed
    # from log-odds. Its float32 ties can differ from the native softmax.
    gap = np.concatenate(gaps["raw"])
    raw_gap = gap >= 0
    frame_prob = expit(gap.astype(np.float64)).astype(np.float32)
    frame_baseline = metrics(y, frame_prob, raw_gap, raw_gap)
    rows = []
    for method, values in scores.items():
        # Match the raw log-odds decision for the frame and reflection controls.
        base = raw_gap if method in gaps and method != "raw" else raw
        row = metrics(y, np.concatenate(values), np.concatenate(predictions[method]), base)
        rows.append(dict(seed=seed, method=method, **row))
    rows.append(dict(seed=seed, method="frame_raw", **frame_baseline))
    # The three text comparisons rank jets directly by their log-odds.
    methods = {name for pair in CONTRASTS for name in pair}
    auc = {name: roc_auc_score(y, np.concatenate(gaps[name])) for name in methods}
    return rows, auc


def paired(values, reference):
    diff = np.asarray(values) - reference
    mean = diff.mean()
    if len(diff) == 1:
        return dict(delta=mean, ci95_low="", ci95_high="")
    width = t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return dict(delta=mean, ci95_low=mean - width, ci95_high=mean + width)


def summarize(rows):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for metric in ("auc", "accuracy", "rej_30", "rej_50", "n_minus_plus", "n_plus_minus", "net_correct"):
        for method in methods:
            if method == "frame_raw":
                continue
            frame = method.startswith(("lab_", "collider_", "rest_"))
            baseline = "frame_raw" if frame else "raw"
            raw = np.array([r[metric] for r in rows if r["method"] == baseline])
            vals = np.array([r[metric] for r in rows if r["method"] == method])
            stats = paired(vals, raw) if np.isfinite([vals, raw]).all() else dict(delta="", ci95_low="", ci95_high="")
            sd = vals.std(ddof=1) if len(vals) > 1 and np.isfinite(vals).all() else ""
            yield dict(method=method, metric=metric, mean=vals.mean(), sample_sd=sd, **stats)


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="External ParticleNet checkout")
    parser.add_argument("--data", type=Path, required=True, help="EnergyFlow NPZ directory")
    parser.add_argument("--weights", type=Path, nargs="+", required=True, help="Ordered by consecutive training seed")
    parser.add_argument("--first-seed", type=int, default=42)
    parser.add_argument("--views", type=int, default=128, help="Draws per rotation or boost method")
    parser.add_argument("--limit", type=int, default=200000, help="Test jets")
    parser.add_argument("--out", type=Path, default=Path("results/particlenet"))
    args = parser.parse_args()
    if not (1 <= args.limit <= 200000 and args.views >= 1):
        parser.error("Use 1 to 200000 jets and at least one view")
    if len(set(p.resolve() for p in args.weights)) != len(args.weights):
        parser.error("Use distinct checkpoint files")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, aucs = [], []
    for seed, path in enumerate(args.weights, start=args.first_seed):
        print(f"Evaluating seed {seed}", flush=True)
        batch, auc = evaluate(args, load_predictor(args.model_dir, path), seed)
        rows.extend(batch)
        aucs.append(auc)
        save(args.out / "per_seed.csv", rows)
    save(args.out / "summary.csv", list(summarize(rows)))
    save(args.out / "contrasts.csv", [
        dict(method=a, reference=b, **paired([r[a] for r in aucs], [r[b] for r in aucs]))
        for a, b in CONTRASTS])


if __name__ == "__main__":
    main()
