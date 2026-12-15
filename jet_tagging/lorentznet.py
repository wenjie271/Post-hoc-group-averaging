"""No-PID experiments with the external LorentzNet implementation."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from data import SHARDS, balanced_indices, four_vectors, load_shard

FULL = 1_600_000
BATCH = 128
BUDGET = 138_404


def schedule(size, budget):
    """Optimizer-step endpoints where the validation accuracy is measured."""
    if budget:
        if size != FULL:
            raise ValueError("The time-matched comparison uses the full training set")
        return [round(BUDGET * i / 5) for i in range(1, 6)]
    steps = size // BATCH
    stage = steps * max(1, math.ceil(3000 / (35 * steps)))
    ends = [stage * i for i in range(1, 36)]
    return ends if size == FULL else sorted(set(ends + [1, 4, 16, 32]))


def rate(step, total, budget):
    if budget:
        warm = round(0.15 * total)
        if step < warm:
            return 0.001 * (step + 1) / warm
        phase = (step + 1 - warm) / (total - warm)
        return 0.0005 * (1 + math.cos(math.pi * phase))
    epoch = step // (total // 35)
    if epoch < 4:
        return 0.001 * ((epoch + 1) / 5)
    start, length = (4, 4) if epoch < 8 else (8, 8) if epoch < 16 else (16, 16)
    phase = (min(31, epoch) - start) / length
    return 0.0005 * (1 + math.cos(math.pi * phase)) * 0.5 ** max(0, epoch - 31)


def load(args, split, device):
    """Use the polynomial study's nested subsets, retaining their exact ordering."""
    size = args.size if split == "train" else 200_000
    if split == "val" and (args.size < FULL or args.budget):
        size = 20_000
    if split == "train" and size < FULL:
        labels = np.load(args.cache / "train_labels.npy")
        indices = balanced_indices(labels, args.seed, size)
    else:
        indices = np.arange(size)
    p4 = np.empty((size, 100, 4), np.float32)
    mask = np.empty((size, 100), bool)
    y = np.empty(size, np.int64)
    for offset, shard in enumerate(SHARDS[split]):
        local = indices - 100_000 * offset
        positions = np.flatnonzero((local >= 0) & (local < 100_000))
        if not len(positions):
            continue
        raw, target = load_shard(args.data, shard)
        for i in range(0, len(positions), 2048):
            dest = positions[i:i + 2048]
            src = local[dest]
            p4[dest], mask[dest] = four_vectors(raw[src], top=100, massless=args.massless)
            y[dest] = target[src]
        del raw
    if split == "train" and size < FULL:
        np.testing.assert_array_equal(y, labels[indices])
    return tuple(torch.as_tensor(a, device=device) for a in (p4, mask, y))


def forward(model, data, index, matrix=None):
    p4, mask = data[0][index], data[1][index]
    width = mask.shape[1]
    valid = mask[:, :, None] & mask[:, None, :]
    valid.diagonal(dim1=1, dim2=2).fill_(False)
    batch, i, j = valid.nonzero(as_tuple=True)
    edges = (batch * width + i, batch * width + j)
    x = p4.reshape(-1, 4).to(next(model.parameters()).dtype)
    if matrix is not None:
        x = x @ matrix.T
    mask = mask.reshape(-1, 1)
    return model(mask.to(x.dtype), x, edges, mask, None, width)


@torch.inference_mode()
def predict(model, split, batch_size=BATCH, matrix=None):
    model.eval()
    logits = torch.cat([forward(model, split, slice(i, i + batch_size), matrix)
                        for i in range(0, len(split[2]), batch_size)])
    gap = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return gap, logits.softmax(1).cpu().numpy()


def fit(model, train, val, budget):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    size = len(train[2])
    ends = schedule(size, budget)
    labels = val[2].cpu().numpy()
    best, peak_auc = -1, 0
    t0 = time.perf_counter()
    model.train()
    for step in range(ends[-1]):
        epoch, index = divmod(step, size // BATCH)
        if index == 0:
            # As in the original distributed sampler, the pass number seeds the shuffle.
            order = torch.randperm(size, generator=torch.Generator().manual_seed(epoch))
            batches = order.view(-1, BATCH).to(train[2].device)
        ids = batches[index]
        opt.param_groups[0]["lr"] = rate(step, ends[-1], budget)
        opt.zero_grad(set_to_none=True)
        logits = forward(model, train, ids)
        torch.nn.functional.cross_entropy(logits, train[2][ids]).backward()
        opt.step()
        if step + 1 in ends:
            gap, prob = predict(model, val)
            acc = np.mean(prob.argmax(1) == labels)
            auc = roc_auc_score(labels, gap)
            peak_auc = max(peak_auc, auc)
            if acc > best:
                best, best_step, selected_auc = acc, step + 1, auc
                weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.train()
    model.load_state_dict(weights)
    return dict(steps=ends[-1], selected_step=best_step, validation_accuracy=best,
                validation_auc_gap=peak_auc-selected_auc, train_hours=(time.perf_counter()-t0)/3600)


def boost_check(model, test):
    """Compare the same ordered constituents in two frames in both precisions."""
    labels = test[2].cpu().numpy()
    result = {}
    for dtype in (torch.float32, torch.float64):
        model.to(dtype=dtype)
        matrix = torch.eye(4, device=test[0].device, dtype=dtype)
        # Passive longitudinal boost with beta = 0.6 and gamma = 1.25.
        matrix[0, 0] = matrix[3, 3] = 1.25
        matrix[0, 3] = matrix[3, 0] = -0.75
        before, _ = predict(model, test, 100)
        after, _ = predict(model, test, 100, matrix)
        result[str(dtype)] = dict(flip_rate=np.mean((before > 0) != (after > 0)),
            delta_accuracy=np.mean((after > 0) == labels) - np.mean((before > 0) == labels),
            delta_auc=roc_auc_score(labels, after) - roc_auc_score(labels, before))
    return result


def run(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from models import LorentzNet

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LorentzNet(n_scalar=1, n_hidden=72, n_class=2, n_layers=6,
                       c_weight=0.001, dropout=0.2).to(device)
    variant = "massless" if args.massless else "massive"
    recipe = "budget" if args.budget else "full" if args.size == FULL else "subset"
    out = args.output / f"{variant}_{recipe}_{args.size}_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    row = dict(variant=variant, recipe=recipe, n_train=args.size, seed=args.seed,
               device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu")
    if args.weights:
        model.load_state_dict(torch.load(args.weights, weights_only=True, map_location=device))
    else:
        train = load(args, "train", device)
        val = load(args, "val", device)
        row.update(fit(model, train, val, args.budget))
        torch.save(model.state_dict(), out / "selected.pt")
        del train, val
    start = time.perf_counter()
    test = load(args, "test", device)
    gap, prob = predict(model, test)
    row["inference_s"] = time.perf_counter() - start
    labels = test[2].cpu().numpy()
    prob = prob[:, 1]
    # Table 7 uses probabilities and the first FPR at each TPR. The paired
    # subset comparisons use logit gaps, as in the polynomial experiment.
    fpr, tpr, _ = roc_curve(labels, prob, drop_intermediate=False)
    tpr, first = np.unique(tpr, return_index=True)
    row.update(auc=roc_auc_score(labels, prob if args.size == FULL else gap),
               rej50=1 / np.interp(0.5, tpr, fpr[first]))
    if args.boost_check:
        row["boost_z"] = boost_check(model, test)
    text = json.dumps(row, indent=2, allow_nan=False)
    print(text)
    (out / ("evaluation.json" if args.weights else "run.json")).write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Upstream directory with models.py")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/lorentznet"))
    parser.add_argument("--cache", type=Path, default=Path("results/cache"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, choices=[2**k for k in range(8, 20)] + [FULL], default=FULL)
    parser.add_argument("--budget", action="store_true", help="Use 138404 steps on the full set")
    parser.add_argument("--massless", action="store_true")
    parser.add_argument("--weights", type=Path, help="Evaluate an already selected state dict")
    parser.add_argument("--boost-check", action="store_true")
    args = parser.parse_args()
    if args.budget and args.size != FULL:
        parser.error("--budget requires the full training set")
    run(args)
