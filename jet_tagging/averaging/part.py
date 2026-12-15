"""Particle Transformer probability averages on the external Weaver QG split."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import roc_auc_score

from transforms import eta, groups, transform


def transform_event(p4, view):
    """Update kinematics in the original particle order, preserving PID features."""
    energy, x, y, z = transform(p4, view).T
    E, X, Y, Z = (float(a.sum()) for a in (energy, x, y, z))
    jet_eta, jet_phi = eta(X, Y, Z), math.atan2(Y, X)
    momentum = math.sqrt(X*X + Y*Y + Z*Z)
    deta = (eta(x, y, z) - jet_eta) * (-1 if jet_eta < 0 else 1)
    dphi = (np.arctan2(y, x) - jet_phi + np.pi) % (2*np.pi) - np.pi
    return dict(jet_pt=math.sqrt(X*X + Y*Y), jet_eta=jet_eta, jet_phi=jet_phi,
                jet_energy=E, jet_mass=math.sqrt(max(E*E - momentum**2, 0.)),
                part_px=x, part_py=y, part_pz=z, part_energy=energy,
                part_deta=deta, part_dphi=dphi)


def write_view(source, dest, view):
    import pyarrow as pa
    import pyarrow.parquet as pq

    file = pq.ParquetFile(source)
    schema = file.schema_arrow
    with pq.ParquetWriter(dest, schema, compression="LZ4") as writer:
        for batch in file.iter_batches(batch_size=4096):
            data = batch.to_pydict()
            for i in range(batch.num_rows):
                p4 = np.array([data[k][i] for k in ("part_energy", "part_px", "part_py", "part_pz")],
                              dtype=np.float64).T.copy()
                for key, val in transform_event(p4, view).items():
                    data[key][i] = val.astype(np.float32).tolist() if isinstance(val, np.ndarray) else val
            writer.write_table(pa.Table.from_pydict(data, schema=schema))


def predict(args, files, view=None):
    import uproot

    with TemporaryDirectory(dir=args.out.parent.resolve()) as tmp:
        if view is not None:
            for src in files:
                write_view(src, Path(tmp) / src.name, view)
            files = [Path(tmp) / src.name for src in files]
        output = Path(tmp) / "pred.root"
        subprocess.run([
            sys.executable, "-m", "weaver.train", "--predict", "--data-test", *map(str, files),
            "--data-config", "data/QuarkGluon/qg_kinpid.yaml",
            "--network-config", "networks/example_ParticleTransformer_finetune.py",
            "--model-prefix", str(args.prefix.resolve()), "--num-workers", "1", "--batch-size", "512",
            "--predict-output", str(output), "--use-amp", "--gpus", "0", "--predict-gpus", "0"
        ], cwd=args.repo, check=True)
        with uproot.open(output) as root:
            tree = root["Events"]
            y = 1 - tree["_label_"].array(library="np").astype(np.int64)
            q = tree["score_jet_isQ"].array(library="np").astype(float)
            g = tree["score_jet_isG"].array(library="np")
    bad = np.isnan(q) | np.isnan(g)
    if bad.any():
        print(f"Replacing {bad.sum()} NaN probability pairs with equal class scores")
        q[bad] = .5
    return y, q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="External particle_transformer checkout")
    parser.add_argument("--data", type=Path, required=True, help="Directory with test_file_0/1.parquet")
    parser.add_argument("--prefix", type=Path, required=True, help="Weaver checkpoint prefix ending in net")
    parser.add_argument("--out", type=Path, default=Path("results/part.csv"))
    args = parser.parse_args()
    files = [args.data.resolve() / f"test_file_{i}.parquet" for i in (0, 1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    labels, raw = predict(args, files)
    if len(labels) != 199998 or labels.sum() != 99998:
        raise ValueError("Expected the original two-file ParT test set")
    with args.out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "auc"])
        writer.writerow(["raw", roc_auc_score(labels, raw)])
        for name, views in groups(32, wide=False):
            total = np.zeros_like(raw)
            for view in views:
                y, probabilities = predict(args, files, view)
                if not np.array_equal(labels, y):
                    raise ValueError("Inconsistent test order")
                total += probabilities
            writer.writerow([name, roc_auc_score(labels, total / len(views))])
            file.flush()


if __name__ == "__main__":
    main()
