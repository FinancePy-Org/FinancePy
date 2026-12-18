##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

import numpy as np
import pytest

from financepy.models.gauss_copula_bivariate import gauss_cond_surv_prob
from financepy.models.gauss_copula_bivariate import gauss_first_default_dbn
from financepy.models.gauss_copula_bivariate import gauss_joint_surv_prob
from financepy.utils.error import FinError

# phi2 is accurate to about 5e-7
PHI2_TOL = 1.0e-6


def flat_curves(h1, h2, maturity, num_times=21):
    """Times and survival probabilities of two flat hazard rate curves."""
    times = np.linspace(0.0, maturity, num_times)
    return times, np.exp(-h1 * times), np.exp(-h2 * times)


def first_default_probs(times, q1, q2, rho):
    _, w1, w2, _ = gauss_first_default_dbn(times, q1, q2, rho)
    return np.sum(w1), np.sum(w2)


########################################################################################


def test_joint_survival_limits():
    q1 = np.array([1.0, 0.95, 0.60, 0.30, 0.0])
    q2 = np.array([0.90, 0.80, 0.70, 0.20, 0.50])

    indep = gauss_joint_surv_prob(q1, q2, 0.0)
    np.testing.assert_allclose(indep, q1 * q2, atol=PHI2_TOL)

    np.testing.assert_array_equal(gauss_joint_surv_prob(q1, q2, 1.0), np.minimum(q1, q2))

    expected = np.maximum(q1 + q2 - 1.0, 0.0)
    np.testing.assert_array_equal(gauss_joint_surv_prob(q1, q2, -1.0), expected)

    # A name that cannot default leaves the survival curve of the other one
    ones = np.ones(3)
    q = np.array([0.99, 0.50, 0.01])
    for rho in [-0.9, 0.0, 0.4, 0.999]:
        np.testing.assert_array_equal(gauss_joint_surv_prob(ones, q, rho), q)
        np.testing.assert_array_equal(gauss_joint_surv_prob(q, ones, rho), q)


########################################################################################


def test_joint_survival_increases_with_correlation():
    rhos = np.linspace(-1.0, 1.0, 41)
    surv = np.array([gauss_joint_surv_prob(0.8, 0.7, rho) for rho in rhos])
    assert np.all(np.diff(surv) > 0.0)
    assert surv[0] == pytest.approx(0.5)
    assert surv[-1] == pytest.approx(0.7)


########################################################################################


def test_conditional_survival_limits():
    q_default = np.array([0.9, 0.7, 0.7, 0.4])
    q_other = np.array([0.8, 0.7, 0.9, 0.5])

    np.testing.assert_allclose(gauss_cond_surv_prob(q_default, q_other, 0.0), q_other)

    # rho = 1: the other name is alive only if it has the higher survival curve
    np.testing.assert_array_equal(
        gauss_cond_surv_prob(q_default, q_other, 1.0), [0.0, 0.5, 1.0, 1.0]
    )

    # rho = -1: the other name is alive only while q_default + q_other > 1
    np.testing.assert_array_equal(
        gauss_cond_surv_prob(q_default, q_other, -1.0), [1.0, 1.0, 1.0, 0.0]
    )

    # A name that cannot default is alive whatever the correlation
    for rho in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        assert gauss_cond_surv_prob(0.6, 1.0, rho) == 1.0


########################################################################################


def test_first_default_independent():
    h1, h2, maturity = 0.03, 0.07, 5.0
    times, q1, q2 = flat_curves(h1, h2, maturity)

    p1, p2 = first_default_probs(times, q1, q2, 0.0)

    any_default = 1.0 - np.exp(-(h1 + h2) * maturity)
    assert p1 == pytest.approx(h1 / (h1 + h2) * any_default, abs=1e-12)
    assert p2 == pytest.approx(h2 / (h1 + h2) * any_default, abs=1e-12)


########################################################################################


@pytest.mark.parametrize("rho", [-0.999, -0.7, -0.3, 0.2, 0.5, 0.7, 0.95, 0.9999])
def test_first_default_agrees_with_bivariate_normal(rho):
    """One minus the integrated densities is the bivariate normal."""
    times, q1, q2 = flat_curves(0.04, 0.10, 7.0)

    _, w1, w2, joint_qs = gauss_first_default_dbn(times, q1, q2, rho)

    expected = gauss_joint_surv_prob(q1, q2, rho)
    np.testing.assert_allclose(joint_qs, expected, atol=PHI2_TOL)
    assert joint_qs[-1] == pytest.approx(1.0 - np.sum(w1) - np.sum(w2), abs=1e-14)
    assert np.all(w1 >= 0.0) and np.all(w2 >= 0.0)


########################################################################################


def test_joint_survival_of_dbn_at_perfect_correlation():
    times = np.array([0.0, 2.0, 6.0, 9.0])
    q1 = np.exp(-np.array([0.0, 0.20, 0.24, 0.90]))
    q2 = np.exp(-np.array([0.0, 0.04, 0.36, 0.45]))

    joint_qs = gauss_first_default_dbn(times, q1, q2, 1.0)[3]
    np.testing.assert_allclose(joint_qs, np.minimum(q1, q2), atol=1e-12)

    joint_qs = gauss_first_default_dbn(times, q1, q2, -1.0)[3]
    np.testing.assert_allclose(joint_qs, np.maximum(q1 + q2 - 1.0, 0.0), atol=1e-12)


########################################################################################


def test_first_default_perfect_positive_correlation():
    """With rho = 1 the name with the lower survival curve defaults first."""
    times = np.array([0.0, 2.0, 6.0])
    q1 = np.exp(-np.array([0.0, 0.20, 0.24]))  # hazard 10% then 1%
    q2 = np.exp(-np.array([0.0, 0.04, 0.36]))  # hazard 2% then 8%

    # The curves cross where 0.20 + 0.01 s = 0.04 + 0.08 s
    q_cross = np.exp(-(0.20 + 0.01 * 0.16 / 0.07))

    p1, p2 = first_default_probs(times, q1, q2, 1.0)

    assert p1 == pytest.approx(1.0 - q_cross, abs=1e-12)
    assert p2 == pytest.approx(q_cross - q2[-1], abs=1e-12)

    # Equal curves default at the same instant and share the probability,
    # also when they differ by rounding
    q_rounded = q1 * np.array([1.0, 1.0 - 4.0e-16, 1.0 + 4.0e-16])

    for q_same in [q1, q_rounded]:
        p1, p2 = first_default_probs(times, q1, q_same, 1.0)
        assert p1 == pytest.approx(0.5 * (1.0 - q1[-1]), abs=1e-12)
        assert p2 == pytest.approx(p1, abs=1e-12)


########################################################################################


def test_first_default_perfect_negative_correlation():
    """With rho = -1 a default is certain once q1 + q2 falls to one."""
    h1, h2 = 0.20, 0.30
    times, q1, q2 = flat_curves(h1, h2, 5.0, 11)

    # q1 + q2 > 1 up to 2 years, so each name defaults on its own curve
    p1, p2 = first_default_probs(times[:5], q1[:5], q2[:5], -1.0)
    assert p1 == pytest.approx(1.0 - q1[4], abs=1e-12)
    assert p2 == pytest.approx(1.0 - q2[4], abs=1e-12)

    # By 5 years q1 + q2 < 1 and one of the two has defaulted
    p1, p2 = first_default_probs(times, q1, q2, -1.0)
    assert p1 + p2 == pytest.approx(1.0, abs=1e-12)
    assert gauss_joint_surv_prob(q1[-1], q2[-1], -1.0) == 0.0


########################################################################################


@pytest.mark.parametrize("limit", [1.0, -1.0])
def test_first_default_continuous_at_perfect_correlation(limit):
    times, q1, q2 = flat_curves(0.15, 0.25, 6.0)

    at_limit = first_default_probs(times, q1, q2, limit)
    near_limit = first_default_probs(times, q1, q2, limit * (1.0 - 1e-10))

    np.testing.assert_allclose(near_limit, at_limit, atol=1e-7)


########################################################################################


def test_default_free_name_never_defaults_first():
    times = np.linspace(0.0, 5.0, 6)
    q1 = np.exp(-0.05 * times)
    q2 = np.ones(6)

    for rho in [-1.0, -0.6, 0.0, 0.6, 1.0]:
        p1, p2 = first_default_probs(times, q1, q2, rho)
        assert p1 == pytest.approx(1.0 - q1[-1], abs=1e-12)
        assert p2 == 0.0


########################################################################################


def test_invalid_inputs():
    times, q1, q2 = flat_curves(0.02, 0.03, 5.0)

    with pytest.raises(FinError):
        gauss_joint_surv_prob(q1, q2, 1.01)

    with pytest.raises(FinError):
        gauss_cond_surv_prob(q1, q2, -1.01)

    with pytest.raises(FinError):
        gauss_first_default_dbn(times, q1, q2[:-1], 0.3)

    with pytest.raises(FinError):
        gauss_first_default_dbn(times[::-1], q1, q2, 0.3)

    with pytest.raises(FinError):
        gauss_first_default_dbn(times, q1, q2[::-1], 0.3)
