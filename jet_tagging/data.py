"""EnergyFlow Pythia QG splits and the polynomial tagger's aggregate cache."""
import argparse
import json
from pathlib import Path

import numpy as np

SHARDS = {"train": range(16), "test": range(16, 18), "val": range(18, 20)}
MASS = {0: 0., 11: 0.000511, 13: 0.10566, 22: 0., 130: 0.49761,
        211: 0.13957, 321: 0.49368, 2112: 0.93957, 2212: 0.93827}


def four_vectors(raw, top=None, massless=False):
    """Use the network's float32 ranking path or the full float64 polynomial path."""
    if top is not None:
        # Use the global padded width before sorting, including for ties.
        if not 1 <= top <= 148 or raw.shape[1] > 148:
            raise ValueError("Unexpected particle count for the 20 Pythia shards")
        padded = np.zeros((len(raw), 148, 4), np.float32)
        padded[:, :raw.shape[1]] = raw
        raw = padded
    else:
        raw = raw.astype(np.float64, copy=False)
    pt, y, phi, pid = np.moveaxis(raw, -1, 0)
    if massless:
        mt, valid = pt, pt > 0
    else:
        pid = np.abs(pid.astype(np.int32))
        unknown = set(np.unique(pid)) - MASS.keys()
        if unknown:
            raise ValueError(f"Unknown PDG IDs: {unknown}")
        mass = np.zeros_like(pt)
        for key, value in MASS.items():
            if value:
                mass[pid == key] = value
        mt = np.sqrt(pt * pt + mass * mass)
        valid = pid != 0
        if top is not None:
            valid &= pt > 0
    p4 = np.stack((mt * np.cosh(y), pt * np.cos(phi),
                   pt * np.sin(phi), mt * np.sinh(y)), axis=-1)
    if top is not None:
        score = np.where(valid, np.hypot(p4[..., 1], p4[..., 2]), -np.inf)
        rows = np.arange(len(score))[:, None]
        ids = np.argpartition(-score, top - 1, axis=1)[:, :top]
        ids = ids[rows, np.argsort(-score[rows, ids], axis=1)]
        p4, valid = p4[rows, ids], valid[rows, ids]
    return p4 * valid[..., None], valid


def load_shard(data_dir, shard):
    name = f"QG_jets_{shard}.npz" if shard else "QG_jets.npz"
    with np.load(Path(data_dir) / name) as z:
        jets, labels = z["X"], z["y"]
    if len(jets) != 100_000 or labels.shape != (100_000,) or jets.shape[2] != 4:
        raise ValueError(f"Unexpected QG shard format in {name}")
    return jets, labels.astype(np.int64)


def iter_jets(data_dir, split, batch_size=1024, top=None):
    """Yield (E, px, py, pz), valid constituent mask, and quark label in file order."""
    for shard in SHARDS[split]:
        jets, labels = load_shard(data_dir, shard)
        for start in range(0, len(jets), batch_size):
            rows = slice(start, start + batch_size)
            p4, valid = four_vectors(jets[rows], top)
            yield p4, valid, labels[rows]
        del jets


def balanced_indices(labels, seed, size):
    """Independent class permutations with nested prefixes for a given seed."""
    streams = np.random.SeedSequence(20_260_901 + seed).spawn(2)
    if size <= 0 or size % 2:
        raise ValueError("Expected a positive even subset size")
    subsets = []
    for label, stream in enumerate(streams):
        ids = np.flatnonzero(labels == label).astype(np.int32)
        if len(ids) < size // 2:
            raise ValueError("Insufficient examples of this class")
        np.random.default_rng(stream).shuffle(ids)
        subsets.append(ids[:size // 2])
    return np.concatenate(subsets)


def aggregates(p4, mask):
    """Return multiplicity, total four-momentum and upper triangle of the second moment."""
    second = np.einsum("npi,npj->nij", p4, p4, optimize=True)
    i, j = np.triu_indices(4)
    return np.column_stack((mask.sum(1), p4.sum(1), second[:, i, j]))


def prepare(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    count, mean, m2 = 0, np.zeros(15), np.zeros(15)
    for split in SHARDS:
        xs, ys = [], []
        for p4, mask, labels in iter_jets(data_dir, split, batch_size=10_000):
            x = aggregates(p4, mask).astype(np.float32)
            xs.append(x)
            ys.append(labels.astype(np.uint8))
            if split == "train":
                # Merge population moments of the rounded features in float64.
                values = x.astype(np.float64)
                batch_mean = values.mean(0)
                delta = batch_mean - mean
                total = count + len(x)
                mean += delta * (len(x) / total)
                m2 += ((values - batch_mean) ** 2).sum(0) + delta**2 * (count * len(x) / total)
                count = total
        y = np.concatenate(ys)
        if not np.array_equal(np.bincount(y), [len(y) // 2] * 2):
            raise ValueError(f"Unexpected class balance in {split}")
        np.save(output / f"{split}_features.npy", np.concatenate(xs))
        np.save(output / f"{split}_labels.npy", y)
        print(f"{split}: {len(y)} jets")
    scaler = {"mean": mean.tolist(), "std": np.sqrt(m2 / count).tolist()}
    (output / "scaler.json").write_text(json.dumps(scaler, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing QG_jets*.npz")
    parser.add_argument("output", type=Path, help="Directory for arrays and training-split scaling")
    args = parser.parse_args()
    prepare(args.data_dir, args.output)
