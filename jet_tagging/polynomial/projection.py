"""Cubic polynomials in N, A and the upper triangle of B, including a bias."""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import factorial, prod

import numpy as np

PAIRS = tuple(combinations_with_replacement(range(4), 2))
TERMS = tuple(t for d in range(4) for t in combinations_with_replacement(range(15), d))
DEGREES = np.array([len(t) for t in TERMS])
INV_DEGREES = np.repeat(np.arange(4), [1, 2, 5, 10])
# Pad each monomial to three factors with a leading constant coordinate.
PADDED = np.array([(0,) * (3 - len(t)) + tuple(i + 1 for i in t) for t in TERMS])


def unpack(x):
    b = np.empty((len(x), 4, 4), dtype=x.dtype)
    for k, (i, j) in enumerate(PAIRS, 5):
        b[:, i, j] = b[:, j, i] = x[:, k]
    return x[:, 0], x[:, 1:5], b


def transform(features, matrix):
    """Apply A -> L A and B -> L B L^T to a batch of aggregates."""
    n, a, b = unpack(features)
    b = matrix @ b @ matrix.T
    i, j = np.triu_indices(4)
    return np.column_stack((n, a @ matrix.T, b[:, i, j]))


def invariants(x, euclidean=False):
    n, a, b = unpack(np.asarray(x, dtype=np.float64))
    eta = np.array([1 if euclidean else -1, 1, 1, 1])
    c = eta[:, None] * b
    a_eta = a * eta
    c2 = c @ c
    t1, t2, t3 = (m.trace(axis1=1, axis2=2) for m in (c, c2, c2 @ c))
    u0 = (a_eta * a).sum(axis=1)
    u1 = np.einsum("bi,bij,bj->b", a_eta, b, a_eta)
    return np.column_stack((
        np.ones_like(n), n, t1, n*n, n*t1, t1*t1, t2, u0,
        n**3, n*n*t1, n*t1*t1, n*t2, n*u0, t1**3, t1*t2, t3, t1*u0, u1,
    ))


@lru_cache
def projector(euclidean=False):
    """Analytic Haar projection from 816 monomials onto 18 invariant coefficients.

    In Wick coordinates the action is orthogonal on N, A and symmetric B
    with its Frobenius norm. Thus its Haar projector is orthogonal for the
    Fischer product on polynomials. A monomial has squared norm alpha! times
    1/2 for each off-diagonal B factor. Wick rotation preserves this Hermitian
    norm. The Euclidean control skips Wick rotation in the invariant basis.
    """
    basis = np.zeros((len(TERMS), len(INV_DEGREES)))
    norm = np.empty(len(TERMS))
    off_diagonal = {k for k, (i, j) in enumerate(PAIRS, 5) if i != j}
    for k, term in enumerate(TERMS):
        counts = np.bincount(term, minlength=15)
        multiplicity = prod(factorial(v) for v in counts)
        norm[k] = multiplicity * 0.5 ** sum(i in off_diagonal for i in term)
        # Extract each homogeneous coefficient by polarizing a degree-d form.
        d = len(term)
        points = [np.bincount(subset, minlength=15)
                  for r in range(d + 1) for subset in combinations(term, r)]
        signs = [(-1) ** (d - point.sum()) for point in points]
        cols = INV_DEGREES == d
        basis[k, cols] = signs @ invariants(points, euclidean)[:, cols] / multiplicity
    dual = basis.T * norm
    return np.linalg.solve(dual @ basis, dual)


def design(x):
    """All monomials in standardized aggregates, constant first."""
    z = np.column_stack((np.ones(len(x)), x))
    i, j, k = PADDED.T
    return z[:, i] * z[:, j] * z[:, k]


# Sum the coefficients of ordered tensor entries representing the same monomial.
_INDEX = {tuple(t): k for k, t in enumerate(PADDED)}
_FOLD = np.array([_INDEX[tuple(sorted(t))] for t in np.ndindex(16, 16, 16)])


def pullback(coef, linear, offset):
    """Coefficients of f(linear @ x + offset) for any cubic f."""
    transform16 = np.eye(16)
    transform16[1:, 0], transform16[1:, 1:] = offset, linear
    tensor = np.zeros((16, 16, 16))
    tensor[tuple(PADDED.T)] = coef
    result = np.einsum("ijk,ia,jb,kc->abc", tensor, transform16, transform16,
                       transform16, optimize=True)
    return np.bincount(_FOLD, weights=result.ravel())


def project(coef, mean, std, euclidean=False):
    raw = pullback(coef, np.diag(1 / std), -mean / std)
    return projector(euclidean) @ raw


def average(coef, mean, std, matrices):
    """Average logits by pulling back the cubic once per view, before scoring."""
    views = []
    for matrix in matrices:
        action = transform(np.eye(15), matrix).T
        linear = action * std[None, :] / std[:, None]
        views.append(pullback(coef, linear, (action @ mean - mean) / std))
    return np.mean(views, axis=0)


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.where(np.diag(r) < 0, -1., 1.)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def truncated_normal(rng, size, sigma, bound):
    draws = []
    while sum(map(len, draws)) < size:
        x = rng.normal(0, sigma, size=max(2 * size, 64))
        draws.append(x[np.abs(x) <= bound])
    return np.concatenate(draws)[:size]


def boost(rapidity, direction):
    direction = np.asarray(direction) / np.linalg.norm(direction)
    c, s = np.cosh(rapidity), np.sinh(rapidity)
    m = np.eye(4)
    m[0, 0] = c
    m[0, 1:] = m[1:, 0] = s * direction
    m[1:, 1:] += (c - 1) * np.outer(direction, direction)
    return m


def banks(windows, strict=False):
    rng = np.random.default_rng(42)
    so2, so3 = [], []
    for angle in np.arange(32) * (2 * np.pi / 32):
        c, s = np.cos(angle), np.sin(angle)
        m = np.eye(4)
        m[1:3, 1:3] = [[c, -s], [s, c]]
        so2.append(m)
        m = np.eye(4)
        m[1:, 1:] = rotation(rng)
        so3.append(m)
    if strict:
        # The strict-budget study used every fourth view. Eight angles still
        # integrate all harmonics through order six exactly.
        yield "so2", so2[::4]
        return
    yield "so2", so2
    yield "so3", so3
    for sigma, bound in windows:
        suffix = "" if (sigma, bound) == (0.3, 0.3) else f"_{sigma}_{bound}"
        rng = np.random.default_rng(42)
        trans = truncated_normal(rng, 32, sigma, bound)
        angles = rng.uniform(0, 2 * np.pi, size=32)
        long = truncated_normal(np.random.default_rng(314), 32, sigma, bound)
        yield "boost_longitudinal" + suffix, [boost(r, [0, 0, 1]) for r in long]
        yield "boost_transverse" + suffix, [
            boost(r, [np.cos(a), np.sin(a), 0]) for r, a in zip(trans, angles)]
