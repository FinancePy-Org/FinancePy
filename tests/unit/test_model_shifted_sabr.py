# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes
from financepy.models.sabr_shifted import SABRShifted

########################################################################################


def test_shifted_sabr():

    alpha = 0.0
    beta = 0.5
    rho = -0.09
    nu = 0.1
    shift = 0.02

    strike_vol = 0.1

    f = 0.043
    k = 0.050
    r = 0.03
    t_exp = 2.0

    call_option_type = OptionTypes.EUROPEAN_CALL
    put_option_type = OptionTypes.EUROPEAN_PUT

    df = np.exp(-r * t_exp)

    # SABR equivalent to lognormal (Black) model (i.e. beta = 1, rho = 0, nu = 0, shift = 0)
    model_sabr_01 = SABRShifted(0.0, 1.0, 0.0, 0.0, 0.0)
    model_sabr_01.set_alpha_from_black_vol(strike_vol, f, k, t_exp)

    implied_lognormal_vol = model_sabr_01.black_vol(f, k, t_exp)
    implied_atm_lognormal_vol = model_sabr_01.black_vol(k, k, t_exp)
    implied_lognormal_smile = implied_lognormal_vol - implied_atm_lognormal_vol

    assert implied_lognormal_smile == 0.0, "In lognormal model, smile should be flat"
    calibration_error = round(strike_vol - implied_lognormal_vol, 6)
    assert calibration_error == 0.0

    # Volatility: pure SABR dynamics
    model_sabr_02 = SABRShifted(alpha, beta, rho, nu, shift)
    model_sabr_02.set_alpha_from_black_vol(strike_vol, f, k, t_exp)

    implied_lognormal_vol = model_sabr_02.black_vol(f, k, t_exp)
    implied_atm_lognormal_vol = model_sabr_02.black_vol(k, k, t_exp)
    implied_lognormal_smile = implied_lognormal_vol - implied_atm_lognormal_vol
    calibration_error = round(strike_vol - implied_lognormal_vol, 6)
    assert calibration_error == 0.0

    # Valuation: pure SABR dynamics
    value_call = model_sabr_02.value(f, k, t_exp, df, call_option_type)
    value_put = model_sabr_02.value(f, k, t_exp, df, put_option_type)
    assert round((value_call - value_put), 12) == round(
        df * (f - k), 12
    ), "The method called 'value()' doesn't comply with Call-Put parity"

    # TODO: adding Call-Put parity test for all sensitivities


########################################################################################


def test_shifted_sabr_equals_sabr_on_shifted_rates():
    from financepy.models.sabr import SABR

    shift = 0.01
    t = 5.0
    for beta in [0.0, 0.5, 1.0]:
        alpha = 0.25 * 0.03 ** (1.0 - beta)
        shifted = SABRShifted(alpha, beta, -0.3, 0.4, shift)
        unshifted = SABR(alpha, beta, -0.3, 0.4)
        for k in [0.0, 0.01, 0.04, 0.07]:
            vol = shifted.black_vol(0.02, k, t)
            expected = unshifted.black_vol(0.02 + shift, k + shift, t)
            assert abs(vol - expected) < 1e-14


########################################################################################


def test_shifted_sabr_value_matches_shifted_black():
    from financepy.models.black_shifted import BlackShifted

    shift = 0.008
    model = SABRShifted(0.013345, 0.5, 0.46698, 0.49861, shift)
    t = 1.0
    df = 0.99

    # Negative forward, negative strike, and both positive
    for f, k in [(-0.002, 0.001), (0.0006384, -0.004), (0.0006384, 0.004)]:
        vol = model.black_vol(f, k, t)
        black = BlackShifted(vol, shift)
        for opt_type in [OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT]:
            value = model.value(f, k, t, df, opt_type)
            expected = black.value(f, k, t, df, opt_type)
            assert abs(value - expected) < 1e-14


########################################################################################


def test_shifted_sabr_alpha_from_black_vol_above_the_forward():
    # Above the forward z is negative, and the fit tries alphas near zero
    # where z is very large. x(z) must stay finite there, or the solver
    # stops at its starting alpha and misses the target vol.
    shift = 0.02
    f = 0.03
    k = 0.045
    t_exp = 1.0

    for beta, rho in [(0.5, 0.1), (0.7, 0.2)]:
        for black_vol in [0.20, 0.30]:
            model = SABRShifted(0.0, beta, rho, 0.6, shift)
            model.set_alpha_from_black_vol(black_vol, f, k, t_exp)
            assert abs(model.black_vol(f, k, t_exp) - black_vol) < 1e-6


########################################################################################


def test_shifted_sabr_alpha_from_atm_black_vol_reprices_atm_vol():
    # With rho < 0 the ATM cubic in alpha can have a pair of complex roots
    # whose real part is positive. Only the real root reprices the ATM vol.
    shift = 0.02

    for f in [-0.005, 0.01]:
        for beta, rho, nu in [(0.5, -0.1, 0.3), (0.3, -0.3, 0.4)]:
            for black_vol in [0.15, 0.20, 0.30]:
                model = SABRShifted(0.0, beta, rho, nu, shift)
                model.set_alpha_from_atm_black_vol(black_vol, f, 2.0)
                assert abs(model.black_vol(f, f, 2.0) - black_vol) < 1e-10


########################################################################################


def test_shifted_sabr_alpha_from_black_vol_when_no_atm_alpha_exists():
    # With beta = 1 and rho < 0 no alpha may give the ATM vol. The ATM
    # setter then raises, and the fit at another strike still converges.
    shift = 0.02
    f = 0.01
    k = 0.007
    t_exp = 5.0
    black_vol = 0.20

    model = SABRShifted(0.0, 1.0, -0.9, 1.0, shift)

    with pytest.raises(FinError):
        model.set_alpha_from_atm_black_vol(black_vol, k, t_exp)

    model.set_alpha_from_black_vol(black_vol, f, k, t_exp)
    assert abs(model.black_vol(f, k, t_exp) - black_vol) < 1e-6


########################################################################################


def test_shifted_sabr_black_vol_multiple_arrays():
    """SABRShifted.black_vol must accept two or three broadcastable numpy arrays."""

    shift = 0.02
    model = SABRShifted(0.2, 0.5, -0.3, 0.4, shift)

    f_arr = np.array([-0.005, 0.01, 0.03])
    k_arr = np.array([0.0, 0.015, 0.05])
    t = 2.0
    vols_fk = model.black_vol(f_arr, k_arr, t)
    assert isinstance(vols_fk, np.ndarray)
    assert vols_fk.shape == (3,)
    for i in range(3):
        assert vols_fk[i] == pytest.approx(
            model.black_vol(float(f_arr[i]), float(k_arr[i]), t), rel=1e-14
        )

    t_arr = np.array([0.5, 1.0, 3.0])
    vols_fkt = model.black_vol(f_arr, k_arr, t_arr)
    assert vols_fkt.shape == (3,)
    for i in range(3):
        assert vols_fkt[i] == pytest.approx(
            model.black_vol(float(f_arr[i]), float(k_arr[i]), float(t_arr[i])), rel=1e-14
        )


def test_shifted_sabr_set_alpha_from_black_vol_edge_cases():
    """SABRShifted.set_alpha_from_black_vol must not skip when initial alpha
    equals target black_vol and must converge accurately for small alpha."""

    shift = 0.02
    # k + shift = 1.0, t = 0 => initial ATM alpha == black_vol while f != k
    model = SABRShifted(0.20, 0.5, 0.0, 0.0, shift)
    model.set_alpha_from_black_vol(0.20, 1.0, 0.98, 0.0)
    assert abs(model.black_vol(1.0, 0.98, 0.0) - 0.20) < 1e-8

    model_small = SABRShifted(0.0, 0.0, -0.5, 0.5, shift)
    model_small.set_alpha_from_black_vol(0.05, 0.03, 0.005, 0.25)
    assert abs(model_small.black_vol(0.03, 0.005, 0.25) - 0.05) < 1e-8

