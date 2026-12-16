"""Errors of group-averaged rollouts and the fields of the snapshot figures, for everything in args.py.

    python errors.py      # resumable: rerunning continues unfinished files and skips complete ones

Flow:
    check every experiment (2D cartesian, start frames, ops are symmetries of the domain, existing result
        files have the same settings)
    for each experiment (dataset, starts, ops, rollout length):
        load the pretrained model
        for each start and group (deterministic ops | random ops of seed s):
            for each trajectory not yet done:
                roll out all ops of the group that still need it, together (batched)
                VRMSE and spread of every frame against the reference
                every config.checkpoint_minutes, and on Ctrl+C or an error: save (a rerun resumes)
            save
    snapshot fields of args.snapshots

Result files, one per op (and seed), in config.out_dir:
    <dataset>/t<start>_<op>.pt           deterministic op, e.g. t10_d4.pt
    <dataset>/t<start>_<op>_seed<s>.pt   random op, e.g. t10_t2_n1_seed0.pt
Each is a dict with
    errors     {"VRMSE": Tensor[trajectory, time, field], "spread": Tensor[trajectory, time, field]}
               time t belongs to frame start + t; the first n_steps_input entries are the input
               frames (error ~0). spread: variance of the averaged predictions in VMSE units (= the
               orbit variance); NaN for input frames and ops with a single element.
    op, op_spec, seed, dataset, start, n_pred, n_trajectories, metrics, field_names,
    trajectory_types (source file of each trajectory), done, settings (of the run that finished the file)
Snapshot files <dataset>/snapshots.npz: see snapshots().
"""

import time
import zlib
from dataclasses import asdict, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from the_well.data.utils import flatten_field_names
from tqdm import tqdm

import args
import config as cfg
from evaluation import GroupAveragedModel, load_trajectory, open_dataset, rollout_errors, rollout_fields, setup_device
from funcs import symmetry_violations

# --------------------------------------------------------------------------------------
# Result files
# --------------------------------------------------------------------------------------


def n_predicted(exp: dict, start: int, ds) -> int:
    """Number of predicted frames from start: max_rollout_steps, or fewer if the trajectory ends."""
    return min(ds.n_steps_per_trajectory[0] - start - cfg.n_steps_input, exp["max_rollout_steps"])


def result_path(dataset: str, start: int, op, seed) -> Path:
    """Result file of one op, e.g. <out_dir>/<dataset>/t10_t2_n1_seed0.pt (seed None: deterministic op)."""
    name = f"t{start}_{op.label}" if seed is None else f"t{start}_{op.label}_seed{seed}"
    return Path(cfg.out_dir) / dataset / f"{name}.pt"


def run_groups(exp: dict) -> list:
    """(seed, ops) groups that are rolled out together: the deterministic ops, and the random ops per seed.

    Example: [(None, [none, d4]), (0, [t2_n1, t2_n1_frozen]), (1, [t2_n1, t2_n1_frozen]), ...]"""
    deterministic = [op for op in exp["ops"] if not op.random]
    random = [op for op in exp["ops"] if op.random]
    groups = [(None, deterministic)] if deterministic else []
    if random:
        groups += [(seed, random) for seed in args.seeds]
    return groups


def result_header(exp: dict, start: int, op, ds) -> dict:
    """The settings stored in a result file that its errors depend on."""
    return {"op": op.label, "n_pred": n_predicted(exp, start, ds), "n_trajectories": len(ds), "metrics": ["VRMSE"]}


def load_results(path: Path, header: dict):
    """The stored results at path, or None if there are none.

    Raises if they were computed with settings other than header."""
    if not path.exists():
        return None
    results = torch.load(path, weights_only=True)
    stored = {key: results[key] for key in header}
    if stored != header:
        raise FileExistsError(
            f"{path} was computed with other settings; delete it or change config.out_dir.\n"
            f"  stored:   {stored}\n  expected: {header}"
        )
    return results


def save(results: dict, path: Path) -> None:
    """Save results to path; writes a temporary file first, so path is never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(results, tmp)
    tmp.replace(path)


def trajectory_types(ds) -> list[str]:
    """Source file (= physical parameters) of each trajectory, e.g. "gray_scott_reaction_diffusion_gliders_F_0.014_k_0.054"."""
    return [Path(path).stem for path, n in zip(ds.files_paths, ds.n_trajectories_per_file) for _ in range(n)]


def check_experiment(exp: dict) -> None:
    """Raise if the dataset is not 2D cartesian, a start frame leaves nothing to predict, an op is not
    a symmetry of the domain, or an existing result file has other settings."""
    name = exp["dataset"]
    ds = open_dataset(name)
    meta = ds.metadata
    if meta.n_spatial_dims != 2 or meta.grid_type != "cartesian":
        raise ValueError(f"{name}: only 2D cartesian datasets are supported")
    for start in exp["starts"]:
        if n_predicted(exp, start, ds) < 1:
            raise ValueError(f"{name}: start {start} leaves no frame to predict")
    boundary_conditions = ds[0]["boundary_conditions"]
    for op in exp["ops"]:
        problems = symmetry_violations(op, boundary_conditions, meta.spatial_resolution)
        if problems:
            raise ValueError(f"{name}: {op.label} is not a symmetry of the domain: " + "; ".join(problems))
    for start in exp["starts"]:
        for seed, ops in run_groups(exp):
            for op in ops:
                load_results(result_path(name, start, op, seed), result_header(exp, start, op, ds))


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------


def rollout_rng(seed: int, trajectory: int, start: int, op) -> np.random.Generator:
    """Random generator of the group elements of one rollout of a random op. It depends only on these
    arguments, so the results do not depend on which other runs were done before. A frozen op uses the
    generator of its unfrozen op, so its one draw is the first draw of that op (same seed): both have the
    same first predicted frame."""
    return np.random.default_rng([seed, trajectory, start, zlib.crc32(replace(op, frozen=False).label.encode())])


def run_settings(model, device) -> dict:
    """The software and hardware of a run, stored in the files it finishes."""
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "the_well": version("the_well"),
        "tf32": cfg.tf32 and device.type == "cuda",
        "compiled": model.compiled,
        "max_rows": model.max_rows,
        "model_repo": cfg.model_repo.format(dataset=model.metadata.dataset_name),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }


def run_group(exp, start, seed, ops, ds, model) -> None:
    """Errors of ops (one seed, or the deterministic ops) for every trajectory from start frame start.
    Each op is saved to its own file; unfinished files are resumed."""
    name = exp["dataset"]
    paths = [result_path(name, start, op, seed) for op in ops]
    results = []
    for op, path in zip(ops, paths):
        header = result_header(exp, start, op, ds)
        stored = load_results(path, header)
        if stored is None:
            stored = {
                **header,
                "dataset": name,
                "start": start,
                "seed": seed,
                "op_spec": asdict(op),
                "field_names": flatten_field_names(ds.metadata, include_constants=False),
                "trajectory_types": trajectory_types(ds),
                "done": [],  # trajectories done
                "errors": {},  # {"VRMSE" | "spread": Tensor[trajectory, time, field]}, NaN where not done
            }
        results.append(stored)
    n_traj, n_pred = results[0]["n_trajectories"], results[0]["n_pred"]
    todo = [i for i in range(n_traj) if any(i not in r["done"] for r in results)]
    # only the ops computed in this run are saved (and get this run's settings); complete files stay untouched
    unfinished = [(r, path) for r, path in zip(results, paths) if len(r["done"]) < n_traj]
    group = "deterministic ops" if seed is None else f"seed {seed}"
    if not todo:
        print(f"t{start}, {group}: complete, skipping")
        return

    print(f"t{start}, {group}: {[r['op'] for r, _ in unfinished]}, {len(todo)}/{n_traj} trajectories to do, "
          f"{n_pred} predicted frames each")
    last_save = time.time()
    steps = tqdm(total=cfg.n_steps_input + n_pred, desc="  frames", leave=False)
    try:
        for traj in tqdm(todo, desc=f"{name} t{start} {group}", unit="traj"):
            needed = [k for k, r in enumerate(results) if traj not in r["done"]]
            frames, constants = load_trajectory(ds, traj, model.device)
            ops_now = [ops[k] for k in needed]
            rngs = [rollout_rng(seed, traj, start, op) if op.random else None for op in ops_now]
            steps.reset()
            errors = rollout_errors(model, frames, constants, start, n_pred, ops_now, rngs, steps)
            for j, k in enumerate(needed):
                for key, e in errors.items():  # e: (op, time, field)
                    if key not in results[k]["errors"]:
                        results[k]["errors"][key] = torch.full((n_traj, *e.shape[1:]), torch.nan)
                    results[k]["errors"][key][traj] = e[j]
                results[k]["done"].append(traj)
            if time.time() - last_save > 60 * cfg.checkpoint_minutes:
                for r, path in unfinished:
                    save(r, path)
                last_save = time.time()
    except BaseException:  # Ctrl+C or an error: keep the finished trajectories
        for r, path in unfinished:
            save(r, path)
        print(f"\nStopped: finished trajectories saved to {paths[0].parent}")
        raise
    finally:
        steps.close()

    settings = run_settings(model, model.device)
    for r, path in unfinished:
        r["settings"] = settings
        save(r, path)
    print(f"  saved {len(unfinished)} files to {paths[0].parent}")


def run_experiment(exp: dict, device) -> None:
    """Compute all result files of an experiment."""
    name = exp["dataset"]
    ds = open_dataset(name)
    model = GroupAveragedModel(name, ds.metadata, device)
    print(f"\n{name}: {len(ds)} trajectories, grid {tuple(ds.metadata.spatial_resolution)}, starts {exp['starts']}, "
          f"max_rollout_steps {exp['max_rollout_steps']}, ops {[op.label for op in exp['ops']]}")
    for start in exp["starts"]:
        for seed, group_ops in run_groups(exp):
            run_group(exp, start, seed, group_ops, ds, model)


# --------------------------------------------------------------------------------------
# Snapshot figures
# --------------------------------------------------------------------------------------


def snapshots(dataset: str, spec: dict, device) -> None:
    """Fields of the snapshot figure of a dataset (args.snapshots), saved to <out_dir>/<dataset>/snapshots.npz:
    "predictions" (op, time, X, Y) of the field spec["field"] for the ops of spec, "reference" (time, X, Y),
    the grid "x", "y" (X, Y), and "spec" (the spec it was computed with). Random ops use the group elements of
    the result files of seed spec["seed"]. Skipped if the file exists with the same spec."""
    path = cfg.snapshot_file(dataset)
    spec_text = repr(spec)
    if path.exists() and str(np.load(path)["spec"]) == spec_text:
        print(f"{dataset}: snapshots complete, skipping")
        return
    ds = open_dataset(dataset, return_grid=True)
    model = GroupAveragedModel(dataset, ds.metadata, device)
    traj, start, times, field = spec["trajectory"], spec["start"], spec["times"], spec["field"]
    frames, constants = load_trajectory(ds, traj, device)
    rngs = [rollout_rng(spec["seed"], traj, start, op) if op.random else None for op in spec["ops"]]
    n_pred = max(times) - cfg.n_steps_input + 1
    fields = rollout_fields(model, frames, constants, start, n_pred, spec["ops"], rngs)  # (op, time, X, Y, F)
    grid = ds[traj]["space_grid"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=fields[:, times, :, :, field].numpy(),
                        reference=frames[[start + t for t in times], :, :, field].cpu().numpy(),
                        x=grid[..., 0].numpy(), y=grid[..., 1].numpy(), spec=spec_text)
    print(f"{dataset}: snapshots saved to {path}")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    seen = set()
    for exp in args.experiments:
        for start in exp["starts"]:
            for op in exp["ops"]:
                key = (exp["dataset"], start, op.label)
                if key in seen:
                    raise ValueError(f"{key} appears in two experiments; each op can have only one rollout length")
                seen.add(key)
    for exp in args.experiments:  # check everything before the long computation starts
        check_experiment(exp)

    device = setup_device()
    print(f"device {device}, results in {cfg.out_dir}")
    with torch.inference_mode():
        for exp in args.experiments:
            run_experiment(exp, device)
        for dataset, spec in args.snapshots.items():
            snapshots(dataset, spec, device)


if __name__ == "__main__":
    main()
