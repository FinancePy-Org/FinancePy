"""Correlation of the latent factors in the two credit copulas."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import cholesky
from scipy.special import ndtri
from scipy.stats import t as student

from financepy.models.copula_correlation import correlate_normals
from financepy.models.gauss_copula import gauss_default_times
from financepy.models.student_t_copula import student_t_default_times


@pytest.mark.parametrize("rho", [0.5, np.nextafter(1.0, 0.0)])
def test_positive_definite_preserves_cholesky_paths(rho):
    corr = np.array([[1.0, rho], [rho, 1.0]])
    x = np.random.RandomState(42).standard_normal((2, 32))
    expected = cholesky(corr, lower=True) @ x
    np.testing.assert_allclose(correlate_normals(corr, x), expected, atol=1e-15, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_singular_factor_reconstructs_correlation(dtype):
    # An independent two-factor construction with two exact dependencies.
    loadings = np.array([[1, 0], [-1, 0], [0, 1], [0.6, 0.8]])
    corr = (loadings @ loadings.T).astype(dtype)
    original = corr.copy()
    factor = correlate_normals(corr, np.eye(4))
    np.testing.assert_array_equal(corr, original)
    np.testing.assert_allclose(
        factor @ factor.T, corr, atol=8 * np.finfo(dtype).eps, rtol=0
    )
    assert np.linalg.matrix_rank(factor) == 2


def test_roundoff_negative_eigenvalue():
    rho = np.nextafter(1.0, 2.0)
    corr = np.array([[1.0, -rho], [-rho, 1.0]])  # lambda_min = 1 - rho
    factor = correlate_normals(corr, np.eye(2))
    np.testing.assert_allclose(factor[0], -factor[1], atol=1e-15, rtol=0)
    np.testing.assert_allclose(factor @ factor.T, corr, atol=1e-15, rtol=0)


@pytest.mark.parametrize("corr", [
    np.array([[1, 1.000000001], [1.000000001, 1]]),
    np.array([[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]]),
])
def test_indefinite_correlation_is_rejected(corr):
    with pytest.raises(np.linalg.LinAlgError, match="positive semidefinite"):
        correlate_normals(corr, np.eye(len(corr)))


@pytest.mark.parametrize("corr, message", [
    (np.ones((1, 1)), "matching the credits"),
    ([[1, np.nan], [np.nan, 1]], "finite"),
    ([[1, 0], [0, 2]], "unit diagonal"),
    ([[1, 0.1], [0.2, 1]], "symmetric"),
])
def test_invalid_correlation_is_rejected(corr, message):
    with pytest.raises(ValueError, match=message):
        correlate_normals(corr, np.eye(2))


@pytest.mark.parametrize("model", [gauss_default_times, student_t_default_times])
@pytest.mark.parametrize("rho", [-1.0, 1.0])
def test_perfect_correlation_default_times(model, rho):
    curve = SimpleNamespace(_times=np.array([0.0, 1.0]), _qs=np.array([1.0, 0.8]))
    corr = np.array([[1.0, rho], [rho, 1.0]])
    kwargs = {"degrees_of_freedom": 5} if model is student_t_default_times else {}
    times = model([curve] * 2, corr, num_trials=32, seed=42, **kwargs)
    # With negative correlation the second name follows the antithetic path.
    expected = times[0] if rho == 1 else np.roll(times[0], 32)
    np.testing.assert_allclose(times[1], expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("model", [gauss_default_times, student_t_default_times])
def test_singular_copula_latent_correlation(model):
    loadings = np.array([[1, 0], [-1, 0], [0, 1], [0.6, 0.8]])
    corr = loadings @ loadings.T
    curve = SimpleNamespace(_times=np.array([0.0, 1.0]), _qs=np.exp([0.0, -1.0]))
    kwargs = {"degrees_of_freedom": 8} if model is student_t_default_times else {}
    times = model([curve] * 4, corr, num_trials=8192, seed=42, use_sobol=True, **kwargs)

    # Invert Q(t) = exp(-t) and each marginal CDF to recover the latent factors.
    uniforms = np.exp(-times[:, :8192])
    if model is gauss_default_times:
        factors = -ndtri(uniforms)
    else:
        factors = student.ppf(uniforms, 8)
    np.testing.assert_allclose(np.corrcoef(factors), corr, atol=0.01, rtol=0)
    np.testing.assert_allclose(
        factors[3], 0.6 * factors[0] + 0.8 * factors[2], atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("size, rho", [(2, 1.00001), (3, -0.500005)])
def test_unrelated_credits_do_not_mask_invalid_correlation(size, rho):
    corr = np.eye(100, dtype=np.float32)
    corr[size:, size:] = 1.0
    corr[:size, :size] = rho
    np.fill_diagonal(corr, 1.0)
    with pytest.raises(np.linalg.LinAlgError, match="positive semidefinite"):
        correlate_normals(corr, np.eye(100))


def test_singular_matrix_preserves_small_positive_mode():
    corr = np.eye(4, dtype=np.float32)
    corr[0, 1] = corr[1, 0] = -1.0
    corr[2, 3] = corr[3, 2] = 1.0 - 3 * np.finfo(np.float32).eps
    factor = correlate_normals(corr, np.eye(4))
    # The variance of the difference must remain 2(1 - rho).
    variance = np.sum((factor[2] - factor[3]) ** 2)
    assert variance == pytest.approx(2 * (1 - corr[2, 3]), rel=1e-8, abs=0)


def test_perfect_pair_with_a_third_credit():
    corr = np.array([[1, 0.3, 0.3], [0.3, 1, 1], [0.3, 1, 1]])
    factor = correlate_normals(corr, np.eye(3))
    np.testing.assert_allclose(factor[1], factor[2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(factor @ factor.T, corr, rtol=0, atol=2e-15)
