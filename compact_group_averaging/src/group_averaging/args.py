"""What is computed (errors.py, errors_statistics.py) and shown (production.py).

Ops (each op is rolled out from every start, for every trajectory; random ops once per seed):
    Op("none")                  the plain model M (baseline)
    Op("d1", ax=a)              average over identity + reflection of axis a (0 = x, 1 = y)
    Op("d4")                    average over rotations and reflections (8 elements)
    Op("s1", n=k, ax=a)         k random periodic shifts along axis a, new ones every step
    Op("t2", n=k)               k random periodic 2D shifts, new ones every step
    Op(..., n=1, frozen=True)   one random element for the whole rollout; it is the first element of
                                the unfrozen op of the same seed (errors.rollout_rng)

experiments: the rollouts. Keys: dataset, starts (a rollout starts from frames start..start+3),
    max_rollout_steps (predicted frames), ops. Each (dataset, start, op) appears in one experiment only.
seeds: one independent draw of all random group elements per seed, the same for every experiment.
excluded_trajectories: per dataset, left out of all statistics (they are still rolled out).
tables, snapshots, losses, nscan: the paper's tables and figures.
"""

from funcs import Op

seeds = [0, 1, 2, 3, 4]

experiments = [
    {
        "dataset": "active_matter",
        "starts": [10, 50],
        "max_rollout_steps": 25,
        "ops": [Op("none"), Op("d4"), Op("t2", n=1), Op("t2", n=1, frozen=True)],
    },
    {
        "dataset": "gray_scott_reaction_diffusion",  # the ops of the VRMSE-vs-t figure: 400 predicted frames
        "starts": [10, 50],
        "max_rollout_steps": 410,
        "ops": [Op("none"), Op("d4"), Op("t2", n=1)],
    },
    {
        "dataset": "gray_scott_reaction_diffusion",
        "starts": [10, 50],
        "max_rollout_steps": 60,
        "ops": [Op("t2", n=1, frozen=True)],
    },
    {
        "dataset": "gray_scott_reaction_diffusion",  # the n-scan of the VMSE figures
        "starts": [50],
        "max_rollout_steps": 60,
        "ops": [Op("t2", n=n) for n in [2, 4, 8, 16]],
    },
    {
        "dataset": "rayleigh_benard",
        "starts": [50, 100],
        "max_rollout_steps": 30,
        "ops": [Op("none"), Op("d1", ax=0), Op("s1", n=1, ax=0), Op("s1", n=1, ax=0, frozen=True)],
    },
    {
        "dataset": "turbulent_radiative_layer_2D",
        "starts": [0, 50],
        "max_rollout_steps": 25,
        "ops": [Op("none"), Op("s1", n=1, ax=0), Op("s1", n=8, ax=0), Op("s1", n=1, ax=0, frozen=True)],
    },
]

# Trajectories that converge to a spatially uniform steady state; their VRMSE is undefined
# (division by a vanishing spatial variance). Excluded in the paper's analysis (see its appendix).
excluded_trajectories = {
    "gray_scott_reaction_diffusion": [32, 33, 34, 35, 36, 37, 38, 39, 71],
}

# The VRMSE table (one subtable per dataset, in this order) and the asymmetry table (one row per group of
# the VRMSE table's rows, i.e. per mode and axis, e.g. S^1 n=1 and n=8 -> S^1).
#   columns      predicted frames shown (1 = first predicted frame)
#   rollout_sum  "Rollout" column: sum of the VRMSE of the first rollout_sum predicted frames
#   rows         the ops of the VRMSE table
tables = {
    "active_matter": {"columns": [1, 5, 10], "rollout_sum": 15,
                      "rows": [Op("none"), Op("d4"), Op("t2", n=1)]},
    "gray_scott_reaction_diffusion": {"columns": [1, 10, 50], "rollout_sum": 15,
                                      "rows": [Op("none"), Op("d4"), Op("t2", n=1)]},
    "rayleigh_benard": {"columns": [1, 10, 20], "rollout_sum": 15,
                        "rows": [Op("none"), Op("d1", ax=0), Op("s1", n=1, ax=0)]},
    "turbulent_radiative_layer_2D": {"columns": [1, 5, 10], "rollout_sum": 15,
                                     "rows": [Op("none"), Op("s1", n=1, ax=0), Op("s1", n=8, ax=0)]},
}

# Snapshot figures: the field of the baseline and of the averaged model (first and second op) next to the
# simulation, at the given time indices (index t = frame start + t; 0..3 are the input frames).
snapshots = {
    "active_matter": {"trajectory": 5, "start": 40, "seed": 0, "field": 0,
                      "ops": [Op("none"), Op("t2", n=1)], "times": [5, 10, 15, 20]},
    "gray_scott_reaction_diffusion": {"trajectory": 5, "start": 50, "seed": 0, "field": 0,
                                      "ops": [Op("none"), Op("t2", n=1)], "times": [5, 50, 200, 400]},
}

# VRMSE-vs-t figures: VRMSE of one field, mean over trajectories and seeds, for these ops.
losses = {
    "active_matter": {"start": 50, "field": 0, "ops": [Op("none"), Op("t2", n=1), Op("d4")]},
    "gray_scott_reaction_diffusion": {"start": 50, "field": 0, "ops": [Op("none"), Op("d4"), Op("t2", n=1)]},
}

# VMSE figures: VMSE vs 1/n at the first predicted frame, and the split of the gain for the largest n.
nscan = {"dataset": "gray_scott_reaction_diffusion", "start": 50, "ops": [Op("t2", n=n) for n in [1, 2, 4, 8, 16]]}
