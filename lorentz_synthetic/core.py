"""Data, polynomial features, and exact projections for the synthetic Lorentz task."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures


PARTICLES = 6
DIM = 4
COORDS = PARTICLES * DIM
NOISE_SD = 0.1
ALPHA = 1e-6
TEST_SIZE = 5000
BOOST_TEST_SIZE = 1000
BOOST_COUNT = 16
METRIC = np.array([-1.0, 1.0, 1.0, 1.0])

_particle_i, _particle_j = np.triu_indices(PARTICLES)
_quad_i, _quad_j = np.triu_indices(COORDS)
_linear_end = 1 + COORDS
_off_diagonal = np.where(_quad_i == _quad_j, 1.0, 2.0)
RAW_FEATURE_COUNT = _linear_end + len(_quad_i)
GRAM_FEATURE_COUNT = 1 + len(_particle_i)

# PolynomialFeatures lists degree-two monomials in upper-triangular order.
_monomial_indices = np.empty((COORDS, COORDS), dtype=int)
_monomial_indices[_quad_i, _quad_j] = np.arange(_linear_end, RAW_FEATURE_COUNT)
_monomial_indices[_quad_j, _quad_i] = np.arange(_linear_end, RAW_FEATURE_COUNT)
_axes = np.arange(DIM)
_gram_monomials = _monomial_indices[
    DIM * _particle_i[:, None] + _axes, DIM * _particle_j[:, None] + _axes
]
_diagonal_monomials = _monomial_indices[np.arange(COORDS), np.arange(COORDS)]


def coordinate_scales(s):
    """Return the four coordinate standard deviations at anisotropy s."""
    return np.array([1 + 0.5 * s, *([1 - 0.3 * s] * 3)])


def sample_coefficients(seed):
    """Draw A once from the coefficient stream, with Var(B_ij) = 1/6."""
    rng = np.random.default_rng(1000 + seed)
    matrix = rng.normal(0.0, 1 / np.sqrt(PARTICLES), size=(PARTICLES, PARTICLES))
    return 0.5 * (matrix + matrix.T)


def sample_inputs(n, s, seed_or_rng):
    rng = np.random.default_rng(seed_or_rng)
    return rng.normal(0.0, coordinate_scales(s), size=(n, PARTICLES, DIM))


def minkowski_gram(inputs):
    """Compute the Gram matrix with signature (-,+,+,+)."""
    time = inputs[..., 0]
    space = inputs[..., 1:4]
    time_products = np.einsum("ni,nj->nij", time, time)
    space_products = np.einsum("nia,nja->nij", space, space)
    return space_products - time_products


def gram_features(inputs):
    """Intercept and 21 distinct Minkowski Gram entries."""
    gram = minkowski_gram(inputs)
    bias = np.ones((len(inputs), 1), dtype=gram.dtype)
    return np.concatenate((bias, gram[:, _particle_i, _particle_j]), axis=1)


def raw_features(inputs):
    """All 325 coordinate monomials of total degree at most two."""
    flattened = inputs.reshape(len(inputs), COORDS)
    poly = PolynomialFeatures(degree=2, include_bias=True)
    return poly.fit_transform(flattened)


def gram_to_raw(coef, *, metric=METRIC):
    """Express an intercept-plus-Gram coefficient vector in raw feature order."""
    raw = np.zeros(coef.shape[:-1] + (RAW_FEATURE_COUNT,), dtype=float)
    raw[..., 0] = coef[..., 0]
    raw[..., _gram_monomials] = coef[..., 1:, None] * metric
    return raw


def target_gram_coefficients(matrix):
    """Convert symmetric A into coefficients of the distinct Gram entries."""
    multiplicity = np.where(_particle_i == _particle_j, 1, 2)
    return np.r_[0.0, multiplicity * matrix[_particle_i, _particle_j]]


def _distribution_key(s):
    return int(round(100 * s))


def _distribution_seed(base_seed, s):
    if s == 0:
        return base_seed
    return np.random.SeedSequence(base_seed, spawn_key=(_distribution_key(s),))


@dataclass
class Case:
    seed: int
    s: float
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    raw_train: np.ndarray
    raw_test: np.ndarray
    gram_train: np.ndarray
    target: np.ndarray


def _sample_labeled(n, s, seed, gram_target):
    rng = np.random.default_rng(seed)
    inputs = sample_inputs(n, s, rng)
    gram = gram_features(inputs)
    truth = gram @ gram_target
    labels = truth + rng.normal(0, NOISE_SD, size=n)
    return inputs, gram, labels


def sample_case(seed, n_train, s):
    """Draw independent training sets and share a test set across sizes."""
    gram_target = target_gram_coefficients(sample_coefficients(seed))
    train_seed = seed if s == 0 and n_train == 100 else np.random.SeedSequence(
        seed, spawn_key=(_distribution_key(s), n_train)
    )
    test_seed = _distribution_seed(seed + 9999, s)
    x_train, gram_train, y_train = _sample_labeled(n_train, s, train_seed, gram_target)
    x_test, _, y_test = _sample_labeled(TEST_SIZE, s, test_seed, gram_target)
    return Case(
        seed=seed,
        s=s,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        raw_train=raw_features(x_train),
        raw_test=raw_features(x_test),
        gram_train=gram_train,
        target=gram_to_raw(gram_target),
    )


def fit_ridge(features, y):
    # The constant is included in the design and penalized.
    return Ridge(alpha=ALPHA, fit_intercept=False).fit(features, y).coef_


def raw_to_polynomial(coef):
    """Convert raw monomials to c + b^T x + x^T Q x with Q symmetric."""
    quad = np.empty(coef.shape[:-1] + (COORDS, COORDS), dtype=float)
    terms = coef[..., _linear_end:] / _off_diagonal
    quad[..., _quad_i, _quad_j] = terms
    quad[..., _quad_j, _quad_i] = terms
    return coef[..., 0], coef[..., 1:_linear_end], quad


def polynomial_to_raw(constant, linear, quad):
    """Convert c + b^T x + x^T Q x to raw monomial coefficients."""
    terms = quad[..., _quad_i, _quad_j] * _off_diagonal
    constant = np.broadcast_to(constant, linear.shape[:-1])[..., None]
    return np.concatenate((constant, linear, terms), axis=-1)


def _project_to_gram(coef, signs, weights):
    same_axis = coef[..., _gram_monomials]
    projected = (same_axis @ (signs * weights)) / np.sum(weights)
    return np.concatenate((coef[..., :1], projected), axis=-1)


def weyl(coef):
    """Apply the exact Wick-conjugated O(4) average to a raw polynomial."""
    return gram_to_raw(_project_to_gram(coef, METRIC, np.ones(DIM)))


def euclidean_o4(coef):
    """Apply the exact ordinary O(4) average in the original coordinates."""
    signs = np.ones(DIM)
    return gram_to_raw(_project_to_gram(coef, signs, np.ones(DIM)), metric=signs)


def exact_o3(coef):
    """Apply the exact O(3) spatial average, with time coordinates fixed."""
    spatial = _gram_monomials[:, 1:]
    time_quadratic = _gram_monomials[:, 0]
    time_linear = 1 + DIM * np.arange(PARTICLES)
    projected = np.zeros_like(coef)
    projected[..., 0] = coef[..., 0]
    projected[..., time_linear] = coef[..., time_linear]
    projected[..., time_quadratic] = coef[..., time_quadratic]
    projected[..., spatial] = np.mean(coef[..., spatial], axis=-1, keepdims=True)
    return projected


def gaussian_mean(coef, s):
    variances = np.tile(coordinate_scales(s) ** 2, PARTICLES)
    return coef[..., 0] + coef[..., _diagonal_monomials] @ variances


def gaussian_mse(coef_error, s):
    """Exact Gaussian expectation of a squared quadratic error."""
    _, linear, quad = raw_to_polynomial(coef_error)
    scales = np.tile(coordinate_scales(s), PARTICLES)
    scaled_quad = quad * scales[:, None] * scales
    return (
        gaussian_mean(coef_error, s) ** 2
        + np.sum((linear * scales) ** 2, axis=-1)
        + 2 * np.sum(scaled_quad**2, axis=(-2, -1))
    )


def population_l2_gram(coef, s):
    """Population least-squares projection under the anisotropic Gaussian."""
    # After centering, distinct Gram features are orthogonal. Each coefficient
    # is obtained from the covariance of its same-axis monomials with f.
    gram = _project_to_gram(coef, METRIC, coordinate_scales(s) ** 4)
    gram[..., 0] += gaussian_mean(coef - gram_to_raw(gram), s)
    return gram


def sample_spatial_matrix(rng, *shape):
    """Independent Haar O(3) draws by sign-corrected QR."""
    gaussian = rng.normal(size=(*shape, 3, 3))
    q, r = np.linalg.qr(gaussian)
    signs = np.sign(np.diagonal(r, axis1=-2, axis2=-1))
    signs[signs == 0] = 1.0
    return q * signs[..., None, :]


def transform_coefficients(coef, matrices):
    """Return f(Mp) in raw feature order for one or more common 4x4 actions."""
    const, linear, quad = raw_to_polynomial(coef)
    batch = coef.shape[:-1]
    linear = linear.reshape(batch + (PARTICLES, DIM)) @ matrices
    blocks = quad.reshape(batch + (PARTICLES, DIM, PARTICLES, DIM)).swapaxes(-3, -2)
    actions = matrices[..., None, None, :, :]
    blocks = np.swapaxes(actions, -1, -2) @ blocks @ actions
    batch = linear.shape[:-2]
    linear = linear.reshape(batch + (COORDS,))
    quad = blocks.swapaxes(-3, -2).reshape(batch + (COORDS, COORDS))
    return polynomial_to_raw(const, linear, quad)


def spatial_actions(rotations):
    matrices = np.broadcast_to(np.eye(DIM), rotations.shape[:-2] + (DIM, DIM)).copy()
    matrices[..., 1:, 1:] = rotations
    return matrices


def finite_o3(coef, rotations):
    transformed = transform_coefficients(coef, spatial_actions(rotations))
    return np.mean(transformed, axis=0)


def base_models(case):
    """Fit the two ridge models and return the six predictors in Figure 4."""
    baseline = fit_ridge(case.raw_train, case.y_train)
    invariant = fit_ridge(case.gram_train, case.y_train)
    frame_seed = _distribution_seed(case.seed + 100000, case.s)
    rotations = sample_spatial_matrix(np.random.default_rng(frame_seed), 32)
    return {
        "baseline": baseline,
        "o3_16": finite_o3(baseline, rotations[:16]),
        "o3_32": finite_o3(baseline, rotations),
        "weyl": weyl(baseline),
        "invariant": gram_to_raw(invariant),
        "l2_population": gram_to_raw(population_l2_gram(baseline, case.s)),
    }


def boost_inputs(inputs, beta):
    """Apply the published common boost along the first spatial direction."""
    gamma = 1.0 / np.sqrt(1.0 - beta**2)
    boosted = inputs.copy()
    boosted[..., 0] = gamma * (inputs[..., 0] - beta * inputs[..., 1])
    boosted[..., 1] = gamma * (inputs[..., 1] - beta * inputs[..., 0])
    return boosted


def boost_variances(case, models):
    rng = np.random.default_rng(_distribution_seed(case.seed + 4000, case.s))
    velocities = rng.uniform(-0.5, 0.5, size=BOOST_COUNT)
    coefficients = np.column_stack(list(models.values()))
    predictions = []
    for beta in velocities:
        boosted = boost_inputs(case.x_test[:BOOST_TEST_SIZE], beta)
        predictions.append(raw_features(boosted) @ coefficients)
    variances = np.var(predictions, axis=0).mean(axis=0)
    return dict(zip(models, variances))
