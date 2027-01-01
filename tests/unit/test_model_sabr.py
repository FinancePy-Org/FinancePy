# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes
from financepy.models.sabr import SABR
from financepy.models.sabr import vol_function_sabr
from financepy.models.sabr import vol_function_sabr_beta_one

########################################################################################


def test_sabr():

    nu = 0.21
    f = 0.043
    k = 0.050
    t = 2.0

    alpha = 0.2
    beta = 0.5
    rho = -0.8
    params = np.array([alpha, beta, rho, nu])
    vol = vol_function_sabr(params, f, k, t)
    assert round(vol, 4) == 0.8969

    alpha = 0.3
    beta = 1.0
    rho = 0.0
    params = np.array([alpha, beta, rho, nu])
    vol = vol_function_sabr(params, f, k, t)
    assert round(vol, 4) == 0.3028

    alpha = 0.1
    beta = 2.0
    rho = 0.8
    params = np.array([alpha, beta, rho, nu])
    vol = vol_function_sabr(params, f, k, t)
    assert round(vol, 4) == 0.0148


########################################################################################


def test_sabr__calibration():

    alpha = 0.28
    beta = 0.5
    rho = -0.09
    nu = 0.1

    strike_vol = 0.1

    f = 0.043
    k = 0.050
    r = 0.03
    t_exp = 2.0

    call_option_type = OptionTypes.EUROPEAN_CALL
    put_option_type = OptionTypes.EUROPEAN_PUT

    df = np.exp(-r * t_exp)

    # Make SABR equivalent to lognormal (Black) model
    # (i.e. alpha = 0, beta = 1, rho = 0, nu = 0, shift = 0)
    model_sabr_01 = SABR(0.0, 1.0, 0.0, 0.0)
    model_sabr_01.set_alpha_from_black_vol(strike_vol, f, k, t_exp)

    implied_lognormal_vol = model_sabr_01.black_vol(f, k, t_exp)
    implied_atm_lognormal_vol = model_sabr_01.black_vol(k, k, t_exp)
    implied_lognormal_smile = implied_lognormal_vol - implied_atm_lognormal_vol

    assert implied_lognormal_smile == 0.0, "In lognormal model, smile should be flat"
    calibration_error = round(strike_vol - implied_lognormal_vol, 6)
    assert calibration_error == 0.0

    # Volatility: pure SABR dynamics
    model_sabr_02 = SABR(alpha, beta, rho, nu)
    model_sabr_02.set_alpha_from_black_vol(strike_vol, f, k, t_exp)

    implied_lognormal_vol = model_sabr_02.black_vol(f, k, t_exp)
    implied_atm_lognormal_vol = model_sabr_02.black_vol(k, k, t_exp)
    implied_lognormal_smile = implied_lognormal_vol - implied_atm_lognormal_vol
    calibration_error = round(strike_vol - implied_lognormal_vol, 6)
    assert calibration_error == 0.0

    # Valuation: pure SABR dynamics
    value_call = model_sabr_02.value(f, k, t_exp, df, call_option_type)
    value_put = model_sabr_02.value(f, k, t_exp, df, put_option_type)
    assert round(value_call - value_put, 12) == round(
        df * (f - k), 12
    ), "The method called 'value()' doesn't comply with Call-Put parity"


########################################################################################


def _hagan_black_vol(alpha, beta, rho, nu, f, k, t):
    """Hagan et al. (2002) equation (2.17a), written out independently."""
    one_minus_beta = 1.0 - beta
    fk = f * k
    log_fk = np.log(f / k)
    denom = fk ** (one_minus_beta / 2.0) * (
        1.0 + one_minus_beta**2 / 24.0 * log_fk**2 + one_minus_beta**4 / 1920.0 * log_fk**4
    )
    z = nu / alpha * fk ** (one_minus_beta / 2.0) * log_fk
    x = np.log((np.sqrt(1.0 - 2.0 * rho * z + z * z) + z - rho) / (1.0 - rho))
    z_over_x = 1.0 if abs(z) < 1e-12 else z / x
    correction = 1.0 + (
        one_minus_beta**2 / 24.0 * alpha**2 / fk**one_minus_beta
        + 0.25 * rho * beta * nu * alpha / fk ** (one_minus_beta / 2.0)
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    ) * t
    return alpha / denom * z_over_x * correction


def test_sabr_matches_hagan_expansion_away_from_the_money():
    f = 0.03
    t = 5.0
    rho = -0.3
    nu = 0.4

    for beta in [0.0, 0.3, 0.5, 0.7, 1.0]:
        alpha = 0.25 * f ** (1.0 - beta)
        for k in [0.01, 0.02, 0.03, 0.05, 0.08]:
            params = np.array([alpha, beta, rho, nu])
            vol = vol_function_sabr(params, f, k, t)
            expected = _hagan_black_vol(alpha, beta, rho, nu, f, k, t)
            assert abs(vol - expected) < 1e-12


def test_sabr_normal_limit_matches_bachelier():
    # With beta = 0 and vanishing vol of vol, SABR is the Bachelier model
    # with normal volatility alpha. The Black vol that reprices the
    # Bachelier call must agree with the expansion to within its error.
    f = 0.03
    t = 1.0
    alpha = 0.0075
    model = SABR(alpha, 0.0, 0.0, 1e-8)

    for k in [0.01, 0.02, 0.045, 0.08]:
        d = (f - k) / (alpha * np.sqrt(t))
        bachelier = (f - k) * norm.cdf(d) + alpha * np.sqrt(t) * norm.pdf(d)
        black_vol = brentq(lambda v: _black_call(f, k, t, v) - bachelier, 1e-4, 5.0)
        assert abs(model.black_vol(f, k, t) - black_vol) < 5e-4


def _black_call(f, k, t, v):
    d1 = (np.log(f / k) + 0.5 * v * v * t) / (v * np.sqrt(t))
    return f * norm.cdf(d1) - k * norm.cdf(d1 - v * np.sqrt(t))


########################################################################################


def test_sabr_alpha_from_black_vol_above_the_forward():
    # Above the forward z is negative, and the fit tries alphas near zero
    # where z is very large. x(z) must stay finite there, or the solver
    # stops at its starting alpha and misses the target vol.
    f = 0.05
    k = 0.065
    t_exp = 1.0

    for beta, rho in [(0.5, 0.1), (0.7, 0.2)]:
        for black_vol in [0.20, 0.30]:
            model = SABR(0.0, beta, rho, 0.6)
            model.set_alpha_from_black_vol(black_vol, f, k, t_exp)
            assert abs(model.black_vol(f, k, t_exp) - black_vol) < 1e-6


########################################################################################


def test_sabr_alpha_from_atm_black_vol_reprices_atm_vol():
    # With rho < 0 the ATM cubic in alpha can have a pair of complex roots
    # whose real part is positive. Only the real root reprices the ATM vol.
    f = 0.03

    for beta, rho, nu in [(0.5, -0.1, 0.3), (0.3, -0.3, 0.4), (0.7, -0.2, 0.2)]:
        for t_exp in [1.0, 5.0]:
            for black_vol in [0.15, 0.20, 0.30]:
                model = SABR(0.0, beta, rho, nu)
                model.set_alpha_from_atm_black_vol(black_vol, f, t_exp)
                assert abs(model.black_vol(f, f, t_exp) - black_vol) < 1e-10


########################################################################################


def test_sabr_alpha_from_black_vol_when_no_atm_alpha_exists():
    # With beta = 1 and rho < 0 no alpha may give the ATM vol. The ATM
    # setter then raises, and the fit at another strike still converges.
    f = 0.03
    k = 0.027
    t_exp = 5.0
    black_vol = 0.20

    model = SABR(0.0, 1.0, -0.9, 1.0)

    with pytest.raises(FinError):
        model.set_alpha_from_atm_black_vol(black_vol, k, t_exp)

    model.set_alpha_from_black_vol(black_vol, f, k, t_exp)
    assert abs(model.black_vol(f, k, t_exp) - black_vol) < 1e-6


########################################################################################


def test_sabr_beta_one_zero_nu_and_large_negative_z():
    """vol_function_sabr_beta_one must handle nu = 0 (flat Black limit),
    boundary correlations rho = +-1, non-positive inputs, and large negative z
    (strikes well above the forward) without division by zero or cancellation."""

    f = 100.0
    t = 1.0

    # Flat Black lognormal limit (nu = 0): implied vol equals alpha at all strikes
    for alpha in (0.0, 0.2):
        params = np.array([alpha, 0.0, 0.0])
        for k in (80.0, 100.0, 120.0):
            vol = vol_function_sabr_beta_one(params, f, k, t)
            assert vol == pytest.approx(alpha, abs=1e-12)

    # Boundary correlation values must not divide by (1 - rho) == 0
    for rho in (-1.0, 1.0):
        params = np.array([0.2, rho, 0.3])
        vol = vol_function_sabr_beta_one(params, f, 120.0, t)
        assert np.isfinite(vol) and vol > 0.0

    # Large negative z (k >> f) must match full vol_function_sabr with beta = 1
    alpha, rho, nu = 0.05, 0.99, 2.0
    for k in (1e4, 1e8, 1e14):
        vol_b1 = vol_function_sabr_beta_one(np.array([alpha, rho, nu]), f, k, t)
        vol_full = vol_function_sabr(np.array([alpha, 1.0, rho, nu]), f, k, t)
        assert np.isfinite(vol_b1) and vol_b1 > 0.0
        assert vol_b1 == pytest.approx(vol_full, rel=1e-10)

    # Non-positive strike or forward raises FinError
    params = np.array([0.2, 0.0, 0.3])
    with pytest.raises(FinError):
        vol_function_sabr_beta_one(params, f, 0.0, t)
    with pytest.raises(FinError):
        vol_function_sabr_beta_one(params, 0.0, 100.0, t)


def test_sabr_black_vol_multiple_arrays():
    """SABR.black_vol must accept two or three broadcastable numpy arrays."""

    model = SABR(0.2, 0.5, -0.3, 0.4)

    # Two arrays (f, k) with scalar t
    f_arr = np.array([0.03, 0.04, 0.05])
    k_arr = np.array([0.025, 0.04, 0.06])
    t = 2.0
    vols_fk = model.black_vol(f_arr, k_arr, t)
    assert isinstance(vols_fk, np.ndarray)
    assert vols_fk.shape == (3,)
    for i in range(3):
        assert vols_fk[i] == pytest.approx(model.black_vol(f_arr[i], k_arr[i], t), rel=1e-14)

    # Three arrays (f, k, t)
    t_arr = np.array([0.5, 1.0, 3.0])
    vols_fkt = model.black_vol(f_arr, k_arr, t_arr)
    assert vols_fkt.shape == (3,)
    for i in range(3):
        assert vols_fkt[i] == pytest.approx(model.black_vol(f_arr[i], k_arr[i], t_arr[i]), rel=1e-14)

    # Broadcast 2D grid (strike x expiry)
    k_grid = np.array([[0.02, 0.03, 0.04]])
    t_grid = np.array([[1.0], [2.0]])
    vols_2d = model.black_vol(0.03, k_grid, t_grid)
    assert vols_2d.shape == (2, 3)
    for i in range(2):
        for j in range(3):
            assert vols_2d[i, j] == pytest.approx(
                model.black_vol(0.03, float(k_grid[0, j]), float(t_grid[i, 0])), rel=1e-14
            )


def test_sabr_set_alpha_from_black_vol_edge_cases():
    """set_alpha_from_black_vol must not skip when initial alpha equals target
    black_vol and must converge accurately for small alpha / OTM strikes."""

    # Initial ATM alpha equals black_vol (k = 1, t = 0) while f != k and beta < 1
    model = SABR(0.20, 0.5, 0.0, 0.0)
    model.set_alpha_from_black_vol(0.20, 100.0, 1.0, 0.0)
    assert abs(model.black_vol(100.0, 1.0, 0.0) - 0.20) < 1e-8

    # Small alpha / deep OTM strike where non-smooth abs() L-BFGS-B stalled early
    model_small = SABR(0.0, 0.0, -0.5, 0.5)
    model_small.set_alpha_from_black_vol(0.05, 0.05, 0.01, 0.25)
    assert abs(model_small.black_vol(0.05, 0.01, 0.25) - 0.05) < 1e-8

