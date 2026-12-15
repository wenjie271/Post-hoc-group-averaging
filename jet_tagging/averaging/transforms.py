"""Transform (E, px, py, pz) arrays without reselecting constituents."""

import math
import numpy as np


def groups(count, wide=True):
    """Fixed lists shared by all events and checkpoints."""
    if count < 1:
        raise ValueError("Need at least one view")
    rotations = []
    for i in range(count):
        theta = 2 * math.pi * i / count
        c, s = math.cos(theta), math.sin(theta)
        rotations.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    yield "so2", rotations

    rng = np.random.default_rng(42)
    rotations = []
    for _ in range(count):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.where(np.diag(r) < 0, -1., 1.)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        rotations.append(q)
    yield "so3_fixed_lab", rotations

    windows = [(0.05, 0.2), (0.3, 0.3)] if wide else [(0.05, 0.2)]
    for sigma, bound in windows:
        for axis, seed in [("longitudinal", 314), ("transverse", 42)]:
            rng = np.random.default_rng(seed)
            boosts = []
            for _ in range(count):
                direction = np.array([0., 0., 1.])
                if axis == "transverse":
                    theta = rng.uniform(0, 2 * math.pi)
                    direction = np.array([math.cos(theta), math.sin(theta), 0.])
                rho = rng.normal(0, sigma)
                while abs(rho) > bound:
                    rho = rng.normal(0, sigma)
                boosts.append((direction / np.linalg.norm(direction), rho))
            yield f"boost_{axis}_{sigma}_{bound}".replace(".", "p"), boosts


def transform(p4, view):
    """Apply one SO(3) matrix or (direction, rapidity) pair."""
    out = p4.astype(np.float64, copy=True)
    spatial = out[..., 1:]
    if isinstance(view, tuple):
        direction, rho = view
        c, s = math.cosh(rho), math.sinh(rho)
        parallel = spatial @ direction if p4.ndim == 2 else (spatial * direction).sum(-1)
        energy = out[..., 0]
        spatial += (s * energy + c * parallel - parallel)[..., None] * direction
        energy[:] = c * energy + s * parallel
    else:
        spatial[:] = spatial @ view.T
    return out.astype(p4.dtype, copy=False)


def eta(x, y, z):
    p = np.sqrt(x * x + y * y + z * z)
    return .5 * np.log(np.maximum(p + z, 1e-20) / np.maximum(p - z, 1e-20))


def reflections(p4):
    """Identity, y, z, yz reflections, in that order."""
    views = np.repeat(p4[None], 4, axis=0)
    views[[1, 3], ..., 2] *= -1
    views[[2, 3], ..., 3] *= -1
    return views


def collider_views(p4, mask):
    """Rotate the jet onto +x and remove its longitudinal rapidity."""
    p = np.where(mask[..., None], p4.astype(np.float64), 0.)
    e, x, y, z = p.sum(axis=1).T
    mt2 = e * e - z * z
    if not np.all((e > 0) & (mt2 > 0) & (np.hypot(x, y) > 64*np.finfo(float).eps*np.maximum(e, 1))):
        raise ValueError("Undefined collider frame")
    phi = np.arctan2(y, x)[:, None]
    c, s = np.cos(phi), np.sin(phi)
    ch, sh = (e / np.sqrt(mt2))[:, None], (-z / np.sqrt(mt2))[:, None]
    E, X, Y, Z = np.moveaxis(p, -1, 0)
    base = np.stack([ch*E + sh*Z, c*X + s*Y, -s*X + c*Y, sh*E + ch*Z], axis=-1)
    return reflections(base.astype(np.float32))


def rest_views(p4, mask, collider=None):
    """Rest-frame principal axes, all proper signs, then a boost to 525 GeV."""
    p = np.where(mask[..., None], p4.astype(np.float64), 0.)
    total = p.sum(axis=1)
    energy, momentum = total[:, 0], total[:, 1:]
    mass2 = energy**2 - (momentum**2).sum(axis=1)
    valid = (energy > 0) & (mass2 > 1e-12 * energy**2)
    mass = np.sqrt(np.where(valid, mass2, 1.))
    beta = momentum / np.where(valid, energy, 1.)[:, None]
    beta[~valid] = 0
    gamma = np.where(valid, energy / mass, 1.)
    dot = np.einsum("bi,bni->bn", beta, p[..., 1:])
    e = gamma[:, None] * (p[..., 0] - dot)
    k = p[..., 1:] + ((gamma**2 / (gamma + 1))[:, None] * dot
                      - gamma[:, None] * p[..., 0])[..., None] * beta[:, None]
    inv = np.divide(1., e, where=mask & (e > 0), out=np.zeros_like(e))
    tensor = np.einsum("bni,bnj,bn->bij", k, k, inv, optimize=True) / mass[:, None, None]
    vals, axes = np.linalg.eigh(.5 * (tensor + tensor.swapaxes(1, 2)))
    valid &= np.all(~mask | (e > 0), axis=1)
    valid &= np.diff(vals, axis=1).min(axis=1) > 1e-6 * np.abs(vals).max(axis=1)
    axes = axes[:, :, ::-1]
    axes[np.linalg.det(axes) < 0, :, 2] *= -1
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    v = np.empty((4, *p.shape))
    v[..., 1:] = np.einsum("bni,bij->bnj", k, axes, optimize=True) * signs[:, None, None, :]
    sh = (525. / mass)[:, None]
    ch = np.sqrt(1. + sh * sh)
    v[..., 0] = ch * e + sh * v[..., 1]
    v[..., 1] = sh * e + ch * v[..., 1]
    if not valid.all():
        if collider is None:
            collider = collider_views(p, mask)
        v[:, ~valid] = collider[:, ~valid]
    return v.astype(np.float32)
