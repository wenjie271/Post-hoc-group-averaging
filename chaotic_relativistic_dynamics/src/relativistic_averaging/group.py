"""
The group O(D,1) and its action on physical states.

O(D,1) has dimension D(D+1)/2 and four disconnected components at every D. Its
identity component SO+(D,1) factors (Cartan) into a compact rotation part SO(D)
and a boost part. The two behave completely differently under averaging:

  SO(D) is COMPACT, so it has a normalized Haar measure, and averaging over it
  is an orthogonal projection onto the SO(D)-equivariant functions. At D=2
  equally spaced angles give the cyclic subgroup C_n, whose average is an exact
  projection onto C_n-equivariant functions with no Monte-Carlo variance; at
  D >= 3 Haar-random rotations are used. SO(1) is trivial, so this arm exists
  only at D >= 2.

  The boosts are NOT compact and, for D >= 2, not even a subgroup: composing two
  boosts in different directions gives a boost times a Wigner rotation. There is
  no normalized Haar measure to average against, so a boost average is a
  smoothing operator, not a projection, and its rapidity scale is a free
  parameter rather than a canonical choice.

The four components are Z2 x Z2 at every D, and testing only the identity
component misses a real failure mode: contractions with the Levi-Civita tensor
are SO+-invariant but pick up det(Lambda) = -1 under a reflection, so a model
that builds one is SO+-equivariant and not O-equivariant.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------

def boost(xi, uhat=None, D: int | None = None) -> np.ndarray:
    """Boost of rapidity magnitude xi along the unit direction uhat.

    xi: scalar; uhat: (D,) unit vector, or None for +e_1. Returns (D+1, D+1),
    the block form [[cosh, sinh*u^T], [sinh*u, I + (cosh-1)*u u^T]].

    The D=1 path is a separate branch, not an optimisation: the general spatial
    block evaluates its single entry as 1 + (cosh(xi) - 1), which differs from
    cosh(xi) by an ulp, so the historical 2x2 would not be reproduced bit for
    bit. At D=1 the direction is +1 and xi carries its own sign, which is the
    whole boost subgroup.
    """
    if uhat is None and (D is None or D == 1):
        c, s = np.cosh(xi), np.sinh(xi)
        return np.array([[c, s], [s, c]])
    if uhat is None:
        uhat = np.eye(D)[0]
    uhat = np.asarray(uhat, dtype=float)
    uhat = uhat / np.linalg.norm(uhat)
    D = uhat.shape[-1]
    c, s = np.cosh(xi), np.sinh(xi)
    B = np.empty((D + 1, D + 1))
    B[0, 0] = c
    B[0, 1:] = s * uhat
    B[1:, 0] = s * uhat
    B[1:, 1:] = np.eye(D) + (c - 1.0) * np.outer(uhat, uhat)
    return B


def rotation(R_spatial: np.ndarray) -> np.ndarray:
    """Embed a spatial rotation into O(D,1). R_spatial: (D, D) -> (D+1, D+1).

    Rotations fix the time axis, so the embedding is blockdiag(1, R_spatial).
    Taking the matrix as the primitive keeps this correct at every D; SO(D) for
    D >= 3 is not parametrised by a single angle.
    """
    R_spatial = np.asarray(R_spatial, dtype=float)
    D = R_spatial.shape[-1]
    out = np.eye(D + 1)
    out[1:, 1:] = R_spatial
    return out


def rotation_angle(theta: float, D: int) -> np.ndarray:
    """Rotation by theta in the (x_1, x_2) plane. Returns (D+1, D+1).

    D=1: the identity, since SO(1) is trivial and theta is ignored. D>=2: the
    Givens rotation of the first two spatial axes.
    """
    if D == 1:
        return np.eye(2)
    R = np.eye(D)
    c, s = np.cos(theta), np.sin(theta)
    R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
    return rotation(R)


def random_rotation(rng: np.random.Generator, D: int) -> np.ndarray:
    """Haar-uniform element of SO(D), embedded. Returns (D+1, D+1).

    D=1 gives the identity; D=2 a uniform angle; D>=3 the QR decomposition of a
    Gaussian matrix with the sign fix that makes the result Haar.
    """
    if D == 1:
        return np.eye(2)
    if D == 2:
        return rotation_angle(rng.uniform(0.0, 2.0 * np.pi), 2)
    Q, R = np.linalg.qr(rng.normal(size=(D, D)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return rotation(Q)


@functools.lru_cache(maxsize=None)
def components(D: int) -> dict[str, np.ndarray]:
    """The four connected components of O(D,1), as involutive representatives.

    Returns {"I", "P", "T", "PT"}, each (D+1, D+1), classified by
    (det, orthochronous): I is (+1, yes), P is (-1, yes), T is (-1, no) and
    PT = T @ P is (+1, no).

    P is a reflection of ONE spatial axis, not full spatial parity. Full parity
    diag(1, -1, ..., -1) has det = (-1)^D, so at even D it lies in the IDENTITY
    component -- at D=2 it is exactly the rotation by pi -- which would collapse
    the four components to two and make the equivariance test vacuous.

    Every representative is its own inverse, so the closed-form inverse
    (C R B)^-1 = B^-1 R^-1 C holds at every D.

    Cached, since these are constants and rebuilding them per group element
    dominated the cost of constructing one. The returned arrays are shared and
    marked read-only; copy before modifying.
    """
    out = {"I": np.eye(D + 1),
           "P": np.diag([1.0, -1.0] + [1.0] * (D - 1)),
           "T": np.diag([-1.0] + [1.0] * D),
           "PT": np.diag([-1.0, -1.0] + [1.0] * (D - 1))}
    for M in out.values():
        M.flags.writeable = False
    return out


@functools.lru_cache(maxsize=None)
def sign_group(D: int) -> np.ndarray:
    """The diagonal sign group {diag(s_0, s_1, ..., s_D) : s_i = +-1}.

    Returns (2^(D+1), D+1, D+1), identity first. An abelian subgroup of O(D,1)
    meeting all four components; at D=1 it is exactly {I, P, T, PT}. Every
    element is its own inverse.

    It is the natural FINITE averaging group at any D. Its spatial part, the
    axis reflections, averages every spatial vector to zero, which the four
    component representatives alone do not do at D >= 2, and the dataset is
    invariant under it (chi0 is symmetric, the ray direction is uniform on
    S^(D-1), and the reduced dynamics is odd in (rho, w)), so the average is an
    exact Reynolds projection onto functions equivariant under it.
    """
    import itertools
    out = np.stack([np.diag(s) for s in
                    itertools.product((1.0, -1.0), repeat=D + 1)])
    out.flags.writeable = False
    return out


# ----------------------------------------------------------------------
# Group elements
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class GroupElement:
    """One element of O(D,1) in the factored form Lambda = C @ R @ B.

    C is a component representative (an involution), R a rotation, B a boost.
    Both the element and its inverse are produced in closed form; no generic
    matrix inversion runs anywhere.

    The factors do not commute, so the order flips on inversion:
        (C R B)^-1 = B^-1 R^-1 C^-1 = boost(-xi, uhat) @ R^T @ C.
    At D=1, R is the identity and this reduces to the historical
    boost(-xi) @ COMPONENTS[g] exactly.
    """

    D: int
    comp: str = "I"
    xi: float = 0.0
    uhat: np.ndarray | None = None
    R: np.ndarray | None = None

    def _left(self) -> np.ndarray | None:
        """The C @ R prefactor, or None when both are the identity.

        Returning None lets matrix() and inverse() skip two multiplications by
        the identity, which is the common case: most arms vary only the boost.
        """
        C = None if self.comp == "I" else components(self.D)[self.comp]
        if C is None and self.R is None:
            return None
        if C is None:
            return self.R
        return C if self.R is None else C @ self.R

    def matrix(self) -> np.ndarray:
        """Lambda = C @ R @ B. Returns (D+1, D+1)."""
        L = self._left()
        B = boost(self.xi, self.uhat, self.D)
        return B if L is None else L @ B

    def inverse(self) -> np.ndarray:
        """Lambda^-1 = B^-1 R^-1 C in closed form. Returns (D+1, D+1).

        B is never built here: the inverse of a boost is the boost by the
        negated rapidity, which is why no generic matrix inversion runs.
        """
        Binv = boost(-self.xi, self.uhat, self.D)
        L = self._left()
        return Binv if L is None else Binv @ L.T


def apply_group(Lambda: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Act with Lambda on the (t, xvec) and (e, pvec) blocks.

    Lambda: (D+1, D+1), S: (..., n) with n >= 2D+2. Returns (..., n). D is read
    off Lambda, so no dimension argument is needed. Columns past 2D+2 are
    Lorentz singlets and pass through untouched, so this works on both the
    (2D+3)-wide S and the (2D+4)-wide u encoding.
    """
    V = Lambda.shape[-1]
    X = np.einsum("ij,...j->...i", Lambda, S[..., 0:V])
    P = np.einsum("ij,...j->...i", Lambda, S[..., V:2 * V])
    return np.concatenate([X, P, S[..., 2 * V:]], axis=-1)


def apply_group_stack(Lambdas: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Act with each of J group elements on the same states.

    Lambdas: (J, D+1, D+1), S: (..., n) with n >= 2D+2. Returns (J, ..., n),
    entry j equal to apply_group(Lambdas[j], S). Lets the averaging arms go
    through the network as one batch instead of J separate calls.
    """
    V = Lambdas.shape[-1]
    X = np.einsum("jab,...b->j...a", Lambdas, S[..., 0:V])
    P = np.einsum("jab,...b->j...a", Lambdas, S[..., V:2 * V])
    rest = np.broadcast_to(S[..., 2 * V:], X.shape[:-1] + (S.shape[-1] - 2 * V,))
    return np.concatenate([X, P, rest], axis=-1)


def apply_group_paired(Lambdas: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Act with element j on slice j. Lambdas: (J, D+1, D+1), S: (J, ..., n) -> (J, ..., n)."""
    V = Lambdas.shape[-1]
    X = np.einsum("jab,j...b->j...a", Lambdas, S[..., 0:V])
    P = np.einsum("jab,j...b->j...a", Lambdas, S[..., V:2 * V])
    return np.concatenate([X, P, S[..., 2 * V:]], axis=-1)
