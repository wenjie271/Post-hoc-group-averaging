"""
Correctness tests for the dynamics and the generated dataset.

Every test runs at D = 1, 2, 3 spatial dimensions (the D fixture). The physics
is identical at every D -- the reduced system never sees the dimension -- so a
test that changes its answer with D is reporting a bug in the encoding or the
group, not in the dynamics. T5 and T6 touch only the reduced system and are slow,
so they run at D=1 only; T16 is what makes that legitimate.

Run: uv run pytest            (add -s to see the per-check report)
"""

from __future__ import annotations

import numpy as np
import pytest

from relativistic_averaging import errors
from relativistic_averaging import dynamics as dyn
from relativistic_averaging import group as grp
from relativistic_averaging import predictors as prd
from relativistic_averaging import statistics
from relativistic_averaging.config import (Config, Params, encoded_width, n_samples,
                                           state_width, stride)

_D = 1
_D_INDEPENDENT = {"test_T5_chaos", "test_T6_boundedness"}


@pytest.fixture(params=[1, 2, 3], ids=lambda d: f"D{d}")
def D(request):
    """Spatial dimension of the test; sets the module-level _D the tests read."""
    global _D
    if request.param > 1 and request.function.__name__ in _D_INDEPENDENT:
        pytest.skip("D-independent (reduced system only); runs at D=1")
    _D = request.param
    return _D


def _check(name: str, ok: bool, detail: str) -> None:
    """Print one check and fail the test if it does not hold."""
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} D={_D}: {detail}")
    if not ok:
        pytest.fail(f"{name} (D={_D}): {detail}")


def _info(detail: str) -> None:
    """Print context that is not itself a pass/fail assertion."""
    print(f"  [INFO] {detail}")


def _uhat(D: int) -> np.ndarray:
    """A generic, deliberately non-axis-aligned ray direction. D -> (D,).

    Axis-aligned directions are exactly the case a component-index bug still
    passes, so tests that can choose a direction must not choose e_1.
    """
    ang = 0.7 + 0.4 * np.arange(D - 1)
    v = np.concatenate([[np.cos(ang[0])], np.sin(ang)]) if D > 1 else np.ones(1)
    return v / np.linalg.norm(v)


def _casimir_from_charges(u: np.ndarray, D: int) -> np.ndarray:
    """C rebuilt from the charge components. u: (..., >=2D+2) -> (...).

    C = (1/2) M_{mu nu} M^{mu nu} = -sum_j (M^{0j})^2 + sum_{0<i<j} (M^{ij})^2,
    the two signs coming from lowering one index of each pair with
    eta = diag(-1, +1, ..., +1). This is an independent route to casimir(),
    which contracts X and P directly.
    """
    c = dyn.charge_components(u, D)
    sign = np.array([-1.0] * D + [1.0] * (c.shape[-1] - D))
    return np.sum(sign * c * c, axis=-1)


def test_T1_equivariance(D):
    """Gamma^-1 F Gamma = F over the whole group.

    At D=1 this is the four components of O(1,1) times a boost. At D >= 2 the
    group is non-abelian, so a pure boost no longer probes it: rotations and
    rotation-composed-with-boost are added, and the composite case is the one
    that catches a Wigner-rotation or factor-order bug.

    Testing only on N_0 is not enough at D >= 2. There X is parallel to P, a
    symmetric measure-zero configuration in which a sign error confined to one
    spatial component can survive; an off-N_0 state is added to break it. Those
    orbits escape, so they are integrated over a short window and asserted
    finite -- a NaN would otherwise make every relative error compare false and
    the test pass vacuously.
    """
    print(f"T1 -- equivariance over O({_D},1)")
    params = Params()
    rng = np.random.default_rng(11)

    if _D == 1:
        S0 = dyn.init_ray(0.8, 0.3, 0.6, phi0=0.2)
        n_steps = int(round(30.0 / params.dtau))
        for g in ("I", "P", "T", "PT"):
            Lambda = grp.GroupElement(D=1, comp=g, xi=0.9).matrix()
            left = grp.apply_group(Lambda, dyn.rollout_physical(S0, params.dtau, n_steps, params)[-1])
            right = dyn.rollout_physical(grp.apply_group(Lambda, S0), params.dtau, n_steps, params)[-1]
            err = np.linalg.norm(left - right) / np.linalg.norm(right)
            _check("T1", err < 1e-11, f"g={g:<3s} rel_err={err:.3e} (< 1e-11)")
        _info("residual error is float noise amplified by the chaos, not a symmetry defect")
        return

    kinds = ("boost", "rotation", "rot@boost")
    for label, S0, tau_end, tol in (
            ("on-N_0", dyn.init_ray(0.8, 0.3, 0.6, uhat=_uhat(_D), phi0=0.2, D=_D), 30.0, 1e-11),
            ("off-N_0", _off_n0_state(_D), 5.0, 1e-11)):
        n_steps = int(round(tau_end / params.dtau))
        end = dyn.rollout_physical(S0, params.dtau, n_steps, params)[-1]
        worst, worst_case, finite = 0.0, "", True
        for g in ("I", "P", "T", "PT"):
            for kind in kinds:
                v = rng.normal(size=_D)
                ge = grp.GroupElement(
                    D=_D, comp=g, xi=0.0 if kind == "rotation" else 0.9,
                    uhat=v / np.linalg.norm(v),
                    R=None if kind == "boost" else grp.rotation_angle(1.1, _D))
                Lambda = ge.matrix()
                left = grp.apply_group(Lambda, end)
                right = dyn.rollout_physical(grp.apply_group(Lambda, S0), params.dtau,
                                             n_steps, params)[-1]
                err = np.linalg.norm(left - right) / np.linalg.norm(right)
                finite &= bool(np.isfinite(err))
                if np.isfinite(err) and err > worst:
                    worst, worst_case = err, f"{g}/{kind}"
        _check("T1", finite, f"{label}: every rollout stayed finite to tau={tau_end:g}")
        _check("T1", worst < tol,
               f"{label}: worst over 4 components x {len(kinds)} kinds = "
               f"{worst:.3e} ({worst_case}) (< {tol:g})")
    _info("residual error is float noise amplified by the chaos, not a symmetry defect")


def _off_n0_state(D: int) -> np.ndarray:
    """A state with X not parallel to P. D -> (2D+3,).

    Used only by T1: on N_0 the two Lorentz vectors are proportional, so a bug
    that scales one spatial component of both alike cannot be seen.
    """
    S = np.zeros(state_width(D))
    S[0], S[D + 1] = 0.3, 0.9
    S[1:D + 1] = np.linspace(0.2, -0.1, D)
    S[D + 2:2 * D + 2] = np.linspace(0.15, 0.4, D)
    S[2 * D + 2] = 0.2
    return S


def test_T2_conservation(D):
    """Every Noether charge is conserved and the Casimir identity holds.

    C = -L^2 is a D=1 accident; the identity that holds at every D is
    C = (1/2) M_{mu nu} M^{mu nu}, checked here against casimir()'s independent
    contraction of X and P. At D=1 it still evaluates to -L^2.
    """
    print("T2 -- conservation (physical reference integrator)")
    params = Params()
    S0 = (dyn.init_ray(0.8, 0.3, 0.6, phi0=0.2) if _D == 1 else
          _off_n0_state(_D))
    tau_end = 30.0 if _D == 1 else 5.0
    traj = dyn.rollout_physical(S0, params.dtau, int(round(tau_end / params.dtau)), params)

    charges = dyn.charge_components(traj, _D)
    dM = np.max(np.abs(charges - charges[0]))
    C = dyn.casimir(traj, _D)
    dC = np.max(np.abs(C - _casimir_from_charges(traj, _D)))
    _check("T2", dM < 1e-10, f"max|M(tau)-M(0)| over {charges.shape[-1]} "
                             f"component(s) = {dM:.3e} (< 1e-10)")
    _check("T2", dC < 1e-12, f"max|C - (1/2)M.M| = {dC:.3e} (< 1e-12)")
    if _D == 1:
        L = dyn.angular_momentum(traj)
        _check("T2", np.max(np.abs(C + L ** 2)) < 1e-12,
               f"max|C+L^2| = {np.max(np.abs(C + L ** 2)):.3e} (< 1e-12; D=1 only)")


def test_T3_N0_invariance(D):
    """Every charge M^{ij} vanishes on emitted data.

    Exact by construction on the generation path, since X and P are the same
    ray scaled, so this asserts on the output and catches the ray being
    recomputed inconsistently between X and P.
    """
    print("T3 -- N_0 invariance (assertion on emitted output)")
    params = Params()
    cfg = Config(D=_D, T_record=5.0)
    res = dyn.generate_trajectories(np.random.default_rng(0), params, cfg, 20)
    u = res["u"]
    rel = dyn.charge_norm(u, _D) / np.maximum(
        np.sum(u[..., :2 * _D + 2] ** 2, -1), np.finfo(float).tiny)
    _check("T3", np.max(rel) < 1e-14,
           f"max ||M|| / ||u||^2 over 20 trajectories = {np.max(rel):.3e} (< 1e-14)")


def test_T4_reduced_physical_consistency(D):
    """Integrating reduced then boosting out agrees with integrating physically.

    The tolerance must grow as exp(2*chi0) (the physical path's own
    conditioning) and as exp(Lambda_T*tau) (chaos amplifying float noise); a
    flat tolerance fails spuriously and must not be chased by shrinking dtau.
    """
    print("T4 -- reduced/physical consistency")
    params = Params()
    m0, lam_ref = 1.0, 0.15
    uhat = _uhat(_D)
    for chi0, tau_end in [(0.31, 10.0), (0.31, 30.0), (1.00, 30.0),
                          (3.00, 10.0), (3.00, 30.0)]:
        n_steps = int(round(tau_end / params.dtau))

        y, _ = dyn.reduced_advance(np.array([0.0, m0]), np.array([1e-9, 0.0]),
                                   0.0, params.dtau, n_steps, params)
        ray = dyn.unit_ray(np.asarray(chi0), uhat, _D)
        u_A = np.concatenate([y[0] * ray, y[1] * ray])

        S0 = dyn.init_ray(0.0, m0, chi0, uhat=uhat, phi0=0.0, D=_D)
        u_B = dyn.rollout_physical(S0, params.dtau, n_steps, params)[-1][0:2 * _D + 2]

        rel = np.linalg.norm(u_A - u_B) / np.linalg.norm(u_B)
        tol = 1e-13 * np.exp(2 * chi0) * np.exp(lam_ref * tau_end)
        _check("T4", rel < tol,
               f"chi0={chi0:.2f} tau={tau_end:5.1f}  rel={rel:.3e}  tol={tol:.3e}")
        _info(f"          ||M|| path A = {dyn.charge_norm(u_A, _D):.1e}, "
              f"path B = {dyn.charge_norm(u_B, _D):.1e}")


def test_T5_chaos(D):
    """Lambda_T is near zero without the drive and ~0.15 with it.

    Batched over 8 initial conditions: the Python step loop dominates the cost,
    so a batch is as cheap as one trajectory and gives a median instead of one
    noisy sample.
    """
    print("T5 -- maximal Lyapunov exponent")
    cfg = Config(D=_D, tau_burn=30.0, T_record=1500.0)
    rng = np.random.default_rng(5)
    m0 = rng.rayleigh(cfg.s, 8)
    y0 = np.stack([np.zeros(8), m0], -1)
    phi0 = rng.uniform(0, 2 * np.pi, 8)
    for kap, lo, hi in [(0.0, None, 0.005), (0.3, 0.08, 0.22)]:
        lam = dyn.lyapunov_exponent(y0, phi0, Params(kap=kap), cfg)
        med = float(np.median(lam))
        ok = med < hi if lo is None else (lo <= med <= hi)
        rng_str = f"< {hi}" if lo is None else f"in [{lo}, {hi}]"
        _check("T5", ok, f"kap={kap}: median lambda_max = {med:.4f} ({rng_str})")
    _info("kap=0 is the integrable negative control; kap=0.3 is the working point")


def test_T6_boundedness(D):
    """Orbits stay bounded to tau=4000 on N_0.

    Divergence would mean either the sign of the quartic term is wrong or the
    charges are nonzero.
    """
    print("T6 -- boundedness")
    params, cfg = Params(kap=0.3), Config(D=_D, tau_burn=30.0, T_record=4000.0)
    rng = np.random.default_rng(1)
    m0, chi0, phi0, uhat, _ = dyn.sample_initial_conditions(8, cfg, rng)
    rho = dyn.generate_reduced(m0, chi0, phi0, params, cfg, uhat=uhat)["y"][..., 0]
    _check("T6", np.max(np.abs(rho)) < 3.0,
           f"max|rho| over tau in [0,4000], 8 trajectories = {np.max(np.abs(rho)):.4f} (< 3.0)")


def test_T7_convergence(D):
    """RK4 is fourth order: halving dtau cuts the endpoint error ~16x."""
    print("T7 -- step convergence")
    params = Params()
    S0 = dyn.init_ray(0.8, 0.3, 0.6, uhat=_uhat(_D), phi0=0.2, D=_D)

    def endpoint(dtau):
        """Final state after integrating to tau=30 with the given step."""
        return dyn.rollout_physical(S0, dtau, int(round(30.0 / dtau)), params)[-1]

    ref = endpoint(params.dtau / 16)
    e1 = np.linalg.norm(endpoint(params.dtau) - ref)
    e2 = np.linalg.norm(endpoint(params.dtau / 2) - ref)
    ratio = e1 / e2 if e2 > 0 else float("inf")
    _check("T7", 10.0 < ratio < 24.0,
           f"error(dtau)/error(dtau/2) = {ratio:.2f} (expect ~16)")


def test_T8_sampler_sanity(D):
    """Prior shape, the chi0 cap, distinct draws, and the negative-FTLE fraction.

    The last one is a ground-truth-free read on whether T_record is long enough
    for the class labels to mean anything.
    """
    print("T8 -- sampler sanity")
    params = Params()
    cfg = Config(D=_D, chi0_cap=3.0, T_record=150.0)
    res = dyn.generate_trajectories(np.random.default_rng(2), params, cfg, 300)
    u, m0, chi0, phi0, ftle = (res["u"], res["m0"], res["chi0"],
                               res["phi0"], res["ftle"])

    P_block = u[..., _D + 1:2 * _D + 2]
    _check("T8", np.all(dyn.minkowski_sq(P_block) < 0),
           "P timelike for every emitted sample")
    _check("T8", len(np.unique(m0)) == len(m0),
           "no two trajectories share m0 to bit-precision (not augmentation)")
    _check("T8", np.abs(chi0).max() <= cfg.chi0_cap,
           f"|chi0| <= cap: max = {np.abs(chi0).max():.3f} <= {cfg.chi0_cap}")
    _check("T8", np.allclose(np.linalg.norm(res["uhat"], axis=-1), 1.0),
           "every ray direction is a unit vector")

    rate = res["n_rejected"] / (res["n_rejected"] + len(m0))
    _info(f"|chi0| > {cfg.chi0_cap} rejection rate = {rate:.5f} "
          f"({res['n_rejected']} rejected)")
    _info(f"|chi0|: mean={np.abs(chi0).mean():.3f}, std={chi0.std():.3f} (~{cfg.xi})")
    _info(f"m0:   mean={m0.mean():.3f} "
          f"(Rayleigh({cfg.s}) mean {cfg.s*np.sqrt(np.pi/2):.3f})")
    _info(f"phi0: mean={phi0.mean():.3f} (~pi = {np.pi:.3f})")

    neg = float(np.mean(ftle < 0.0))
    _check("T8", neg < 0.02,
           f"negative-FTLE fraction = {neg:.4f} (< 0.02; a larger value means "
           f"T_record is too short)")
    _info(f"regular fraction (Lambda_T < {cfg.ftle_threshold}) = "
          f"{np.mean(ftle < cfg.ftle_threshold):.3f} (expect ~0.05 at T_record=150)")


def test_T13_ftle_paths_agree(D):
    """lyapunov_exponent with y0 = (0, m0) reproduces the generator's inline FTLE."""
    print("T13 -- FTLE estimator agreement")
    params, cfg = Params(), Config(D=_D, T_record=40.0)
    res = dyn.generate_trajectories(np.random.default_rng(3), params, cfg, 24)

    y0 = np.stack([np.zeros(24), res["m0"]], -1)
    exact = dyn.lyapunov_exponent(y0, res["phi0"], params, cfg)
    d = float(np.max(np.abs(exact - res["ftle"])))
    # Not bit-exact: the two paths accumulate tau in different chunk sizes and
    # the last-ulp difference is amplified by the chaos, so the tolerance
    # scales like T4's.
    tol = 1e-12 * np.exp(0.15 * cfg.T_record)
    _check("T13", d < tol,
           f"max |stored - lyapunov_exponent| = {d:.2e} (< {tol:.2e} "
           f"= 1e-12*exp(0.15*T))")


def test_T14_config_consistency(D):
    """Config invariants the rest of the pipeline relies on.

    stride must divide renorm_every or the FTLE accumulates over ragged
    intervals, and the generator must emit n_samples() samples of the width
    the dimension implies.
    """
    print("T14 -- config consistency")
    params, cfg = Params(), Config(D=_D)
    st = stride(params, cfg)
    _check("T14", cfg.renorm_every % st == 0,
           f"stride={st} divides renorm_every={cfg.renorm_every}")
    _check("T14", abs(sum(cfg.split_fractions) - 1.0) < 1e-12,
           f"split_fractions sum to 1: {cfg.split_fractions}")

    small = Config(D=_D, T_record=2.0)
    res = dyn.generate_trajectories(np.random.default_rng(4), params, small, 3)
    want = (3, n_samples(params, small), encoded_width(_D))
    _check("T14", res["u"].shape == want,
           f"emitted shape {res['u'].shape} == {want}")

    try:
        stride(Params(dtau=0.003), cfg)
        ok = False
    except ValueError:
        ok = True
    _check("T14", ok, "stride() rejects a dtau_sample that is not a multiple of dtau")


def test_T15_group_axioms(D):
    """O(D,1) representatives, closure, and the even-D parity trap.

    Full spatial parity diag(1,-1,...,-1) has det (-1)^D, so at even D it lies
    in the IDENTITY component -- at D=2 it is exactly the rotation by pi. Using
    it as the reflection representative would collapse the four components to
    two and make T1 vacuous, so it is asserted against explicitly.
    """
    print(f"T15 -- O({_D},1) group axioms")
    eta = np.diag([-1.0] + [1.0] * _D)
    reps = grp.components(_D)

    sigs, worst_eta, worst_inv = set(), 0.0, 0.0
    for name, C in reps.items():
        sigs.add((round(float(np.linalg.det(C))), int(np.sign(C[0, 0]))))
        worst_eta = max(worst_eta, np.abs(C @ eta @ C.T - eta).max())
        worst_inv = max(worst_inv, np.abs(C @ C - np.eye(_D + 1)).max())
    _check("T15", len(sigs) == 4,
           f"the four representatives have distinct (det, orthochronous) signatures: "
           f"{sorted(sigs)}")
    _check("T15", worst_eta < 1e-15, f"all preserve eta (worst {worst_eta:.1e})")
    _check("T15", worst_inv < 1e-15,
           f"all are involutions, so the closed-form inverse holds "
           f"(worst {worst_inv:.1e})")

    if _D % 2 == 0:
        full_parity = np.diag([1.0] + [-1.0] * _D)
        is_rot = np.abs(full_parity - grp.rotation_angle(np.pi, _D)).max() < 1e-15
        _check("T15", round(float(np.linalg.det(full_parity))) == 1 and is_rot,
               f"trap confirmed: full parity has det=+1 and IS the rotation by pi, "
               f"so it is not a valid reflection representative at even D")

    rng = np.random.default_rng(15)
    worst_eta, worst_inv = 0.0, 0.0
    for _ in range(200):
        v = rng.normal(size=_D)
        ge = grp.GroupElement(D=_D, comp=str(rng.choice(list(reps))),
                              xi=float(rng.normal() * 0.8),
                              uhat=v / np.linalg.norm(v),
                              R=grp.random_rotation(rng, _D))
        Lambda = ge.matrix()
        worst_eta = max(worst_eta, np.abs(Lambda @ eta @ Lambda.T - eta).max())
        worst_inv = max(worst_inv, np.abs(ge.inverse() @ Lambda - np.eye(_D + 1)).max())
    _check("T15", worst_eta < 1e-12,
           f"200 sampled elements preserve eta (worst {worst_eta:.1e})")
    _check("T15", worst_inv < 1e-12,
           f"closed-form inverse() is exact (worst {worst_inv:.1e})")


def test_T16_dimension_invariance(D):
    """The reduced dynamics is literally identical at every D.

    This is the load-bearing claim of the D-generic formulation: the spatial
    dimension enters only through the ray, so with the direction drawn from a
    spawned stream the primary draws, the reduced trajectory and the FTLE are
    all bit-identical across D. Forcing the direction to e_1 additionally makes
    the shared physical columns bit-identical.
    """
    print("T16 -- dimension invariance of the reduced dynamics")
    params = Params()
    ref, cur = Config(D=1, T_record=3.0), Config(D=_D, T_record=3.0)
    a = dyn.generate_trajectories(np.random.default_rng(4), params, ref, 6)
    b = dyn.generate_trajectories(np.random.default_rng(4), params, cur, 6)

    _check("T16", np.array_equal(a["m0"], b["m0"]) and np.array_equal(a["phi0"], b["phi0"]),
           "m0 and phi0 are bit-identical across D (the direction is drawn "
           "from a spawned stream)")
    _check("T16", np.array_equal(np.abs(a["chi0"]), np.abs(b["chi0"])),
           "|chi0| is bit-identical across D")
    _check("T16", np.array_equal(a["ftle"], b["ftle"]),
           "the FTLE is bit-identical across D")

    axis = np.eye(_D)[0]
    c = dyn.generate_reduced(a["m0"], np.abs(a["chi0"]), a["phi0"], params, cur,
                             tau_max=3.0, uhat=axis)
    d = dyn.generate_reduced(a["m0"], np.abs(a["chi0"]), a["phi0"], params, ref,
                             tau_max=3.0)
    _check("T16", np.array_equal(c["y"], d["y"]),
           "the reduced trajectory y is bit-identical across D")
    _check("T16", np.array_equal(c["u"][..., :2], d["u"][..., :2]),
           "with uhat = e_1 the shared physical columns are bit-identical across D")


def test_T19_error_metric(D):
    """The error metric must be continuous, invariant, and exact on N_0.

    The trajectories being scored leave N_0 -- that is what a failing rollout
    does -- so the metric has to stay well defined there. A pointwise
    sign(t)*sqrt(t^2 - |xvec|^2) does not: once X goes spacelike it clips to
    zero and pins rho there while the physical state moves smoothly, and it
    flips sign whenever t crosses zero with xvec nonzero. Both are artefacts of
    the coordinate. Projecting onto the ray fitted to the TRUE trajectory is
    linear in the physical state, so it can only be as smooth as the state is.
    """
    print("T19 -- error metric on trajectories that leave N_0")
    params = Params()
    cfg = Config(D=_D, T_record=6.0)
    m0, chi0, phi0, uhat, _ = dyn.sample_initial_conditions(6, cfg, np.random.default_rng(19))
    res = dyn.generate_reduced(m0, chi0, phi0, params, cfg, uhat=uhat)
    u_true, y_true = res["u"], res["y"]

    # A perturbation that pushes X out of the light cone, as a bad rollout does.
    u_bad = u_true.copy()
    u_bad[..., 1:_D + 1] += 0.9 * np.abs(u_true[..., 0:1])

    sq = dyn.minkowski_sq(u_bad[..., 0:_D + 1])
    _check("T19", np.any(sq > 0),
           f"the perturbed trajectory really does go spacelike "
           f"({int((sq > 0).sum())}/{sq.size} samples)")

    rest = dyn.rest_frame_coords(u_bad, u_true, _D)
    _check("T19", not np.any(rest[..., 0][sq > 0] == 0.0),
           f"the projection stays nonzero on every one of them and keeps varying "
           f"(range {rest[..., 0][sq > 0].min():+.3f} to {rest[..., 0][sq > 0].max():+.3f})")

    # On N_0 the projection reproduces the integrator's reduced coordinates.
    ref = dyn.rest_frame_coords(u_true, u_true, _D)
    r_true, m_true = y_true[..., 0], y_true[..., 1]
    _check("T19", np.abs(ref[..., 0] - r_true).max() < 1e-12
           and np.abs(ref[..., _D + 1] - m_true).max() < 1e-12,
           f"on N_0 it equals (rho, w) to "
           f"{max(np.abs(ref[..., 0] - r_true).max(), np.abs(ref[..., _D + 1] - m_true).max()):.1e}")
    perp = np.abs(np.concatenate([ref[..., 1:_D + 1], ref[..., _D + 2:2 * _D + 2]], -1)).max()
    _check("T19", perp < 1e-12,
           f"on N_0 the transverse part vanishes: max = {perp:.1e}")

    d_self = errors.trajectory_distance(u_true, u_true, ell0=params.b)["d"]
    _check("T19", np.all(d_self == 0.0), "distance from a trajectory to itself is exactly 0")

    # The whole point of an invariant metric: transforming BOTH must change
    # nothing that is reported. rho is measured against a future-directed ray,
    # so the two non-orthochronous components flip its sign -- correctly, since
    # they swap the branches of the light cone. Both trajectories flip together,
    # so every reported quantity (all of which are magnitudes) is untouched.
    rng = np.random.default_rng(190)
    base = errors.trajectory_distance(u_bad, u_true, ell0=params.b)
    worst_signed, worst_mag = 0.0, 0.0
    for comp in ("I", "P", "T", "PT"):
        for _ in range(3):
            v = rng.normal(size=_D)
            ge = grp.GroupElement(D=_D, comp=comp, xi=float(rng.normal() * 0.9),
                                  uhat=v / np.linalg.norm(v),
                                  R=grp.random_rotation(rng, _D))
            Lam = ge.matrix()
            moved = errors.trajectory_distance(grp.apply_group(Lam, u_bad),
                                            grp.apply_group(Lam, u_true), ell0=params.b)
            for key in ("d_rho", "d_varpi", "d_perp", "d"):
                scale = max(np.abs(base[key]).max(), 1e-30)
                mag = np.abs(np.abs(moved[key]) - np.abs(base[key])).max() / scale
                worst_mag = max(worst_mag, mag)
                if comp in ("I", "P"):
                    worst_signed = max(
                        worst_signed,
                        np.abs(moved[key] - base[key]).max() / scale)
    _check("T19", worst_signed < 1e-12,
           f"the orthochronous components leave every term unchanged in sign and "
           f"magnitude (worst {worst_signed:.2e})")
    _check("T19", worst_mag < 1e-12,
           f"all four components leave every reported magnitude unchanged "
           f"(worst {worst_mag:.2e})")


def test_T22_frame_average_equivariance(D):
    """The rest-frame average is exactly O(D,1)-equivariant on N_0, per component.

    predict_R canonicalizes the boost (rest frame of the window's fitted ray)
    and averages over the diagonal sign group. On N_0 that is exactly
    equivariant for ANY network, so the test uses a random, deliberately
    non-equivariant float64 toy net: an exact result cannot then be an
    accident of a well-trained model. Also asserts the two ways it can fail:
    canonicalization alone (no stabilizer average) is not equivariant under
    the reflections, and at D >= 2 the four component representatives are not
    enough -- the Wigner rotation leaks through the model's spatial output
    unless the full sign group cancels it.
    """
    print("T22 -- the rest-frame average is exactly equivariant on N_0")
    import torch
    from relativistic_averaging import config
    from relativistic_averaging.config import vector_width

    class Toy(torch.nn.Module):
        """Random non-equivariant MLP evaluated in float64."""
        def __init__(self, k, D):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.W1 = torch.nn.Parameter(torch.randn(k * encoded_width(D), 48,
                                                     generator=g, dtype=torch.float64) * 0.3)
            self.W2 = torch.nn.Parameter(torch.randn(48, vector_width(D),
                                                     generator=g, dtype=torch.float64) * 0.3)

        def forward(self, x):
            return (torch.tanh(x.double() @ self.W1) @ self.W2).float()

    saved, config.use_gpu = config.use_gpu, False
    try:
        V = vector_width(_D)
        res = dyn.generate_trajectories(np.random.default_rng(22), Params(),
                                        Config(D=_D, T_record=3.0), 6)
        win = res["u"][:, 10:18]
        meta = dict(spatial_dim=_D, scale_X=1.0, scale_P=1.0, scale_dX=0.1,
                    scale_dP=0.1, Omega=1.0, dtau_sample=0.1)
        model = Toy(8, _D)
        rng = np.random.default_rng(220)

        def defects(elements):
            """Relative ||Lam F(u) - F(Lam u)|| per component of O(D,1)."""
            out = {}
            for comp in ("I", "P", "T", "PT"):
                v = rng.normal(size=_D)
                Lam = grp.GroupElement(D=_D, comp=comp, xi=0.9, uhat=v / np.linalg.norm(v),
                                       R=grp.random_rotation(rng, _D)).matrix()
                a = grp.apply_group(Lam, prd.predict_R(model, meta, win, elements))
                b = prd.predict_R(model, meta, grp.apply_group(Lam, win), elements)
                out[comp] = float(np.abs(a - b)[..., :V].max() / np.abs(a[..., :V]).max())
            return out

        for label, el in (("sign group", prd.frame_elements(_D)),
                          ("sign group x GH smoothing",
                           prd.frame_elements(_D, smooth=0.3, n_smooth=4))):
            d = defects(el)
            _check("T22", max(d.values()) < 1e-12,
                   f"{label}: " + " ".join(f"{c}={e:.1e}" for c, e in d.items())
                   + " (< 1e-12)")
        d = defects(prd.frame_elements(_D, comps=("I",)))
        _check("T22", min(d["P"], d["T"]) > 1e-4,
               f"canonicalization alone is NOT reflection-equivariant: "
               f"P={d['P']:.1e} T={d['T']:.1e}")
        if _D >= 2:
            d = defects(prd.frame_elements(_D, comps=("I", "P", "T", "PT")))
            _check("T22", max(d.values()) > 1e-4,
                   f"the 4 component representatives alone are NOT enough at D={_D}: "
                   f"worst {max(d.values()):.1e}")
    finally:
        config.use_gpu = saved


def test_T23_training_roundtrip(D):
    """Train briefly, save, reload: the reloaded model predicts identically.

    Also checks that predict_step advances the phase analytically and that the
    rest-frame average and the boost average run on a trained network.
    """
    print("T23 -- training, checkpoint and prediction round trip")
    import tempfile
    from pathlib import Path
    from relativistic_averaging import config
    from relativistic_averaging import training
    saved, config.use_gpu = config.use_gpu, False
    try:
        cfg = Config(D=_D, T_record=4.0)
        res = dyn.generate_trajectories(np.random.default_rng(23), Params(), cfg, 6)
        u = res["u"]
        meta_extra = dict(dtau_sample=cfg.dtau_sample, Omega=1.0, M=1.0, b=1.0, lam=1.0, kap=0.3)
        model = training.train_model(u[:4], u[4:], k=4, hidden_sizes=(16,), epochs=2,
                                     batch_size=64, warmup_steps=5, meta_extra=meta_extra,
                                     verbose=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = training.save_checkpoint(model, Path(tmp) / "m.pt")
            loaded, meta = training.load_model(path, expect_D=_D)
        win = u[:, 10:14]
        a = training.predict_step(model, win, model.meta)
        b = training.predict_step(loaded, win, meta)
        _check("T23", np.array_equal(a, b), "reloaded checkpoint predicts bit-identically")
        V = 2 * _D + 2
        phase_err = np.abs(a[:, V:] - u[:, 14, V:]).max()
        _check("T23", phase_err < 1e-12,
               f"phase advanced analytically: max error {phase_err:.1e} (< 1e-12)")
        fns = prd.make_predictors(loaded, meta, n_boost=3, n_rest=2)
        out = {n: prd.rollout(f, win, 3) for n, f in fns.items()}
        _check("T23", all(np.isfinite(o).all() and o.shape == (6, 7, encoded_width(_D))
                          for o in out.values()),
               f"M, V, S, R roll out with the right shape ({', '.join(out)})")
    finally:
        config.use_gpu = saved


def test_T24_significance_tests(D):
    """Sign-flip permutation test and Holm correction.

    Independent of D; it runs once. The permutation test must give p = 1 for a perfectly
    symmetric sample, hit its floor 1/(B+1) for a one-signed one, and agree with exact
    enumeration of all 2^N sign patterns for small N.
    """
    if D > 1:
        pytest.skip("does not depend on D")
    print("T24 -- significance tests")
    import itertools
    rng = np.random.default_rng(24)

    x = np.abs(rng.normal(size=150)) + 0.1
    p_sym = statistics.sign_flip_test(np.concatenate([x, -x]), n_perm=2000)
    _check("T24", p_sym == 1.0, f"symmetric sample: p = {p_sym} (= 1)")
    p_one = statistics.sign_flip_test(-x, n_perm=2000)
    _check("T24", p_one == 1 / 2001, f"one-signed sample: p = {p_one:.3e} (= 1/(B+1))")

    small = rng.normal(size=10) - 0.4
    t_obs = abs(small.mean())
    pats = np.array(list(itertools.product((-1, 1), repeat=small.size)))
    exact = float(np.mean(np.abs(pats @ small) / small.size >= t_obs * (1 - 1e-12)))
    sampled = statistics.sign_flip_test(small, n_perm=100000)
    _check("T24", abs(sampled - exact) < 0.01,
           f"N=10: sampled p = {sampled:.4f}, exact enumeration over 2^10 = {exact:.4f}")

    adj = statistics.holm([0.01, 0.04, 0.03, 0.005])
    _check("T24", np.allclose(adj, [0.03, 0.06, 0.06, 0.02]),
           f"Holm adjustment {adj} (hand-computed [0.03 0.06 0.06 0.02])")
