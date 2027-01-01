"""Swaptions, caps and floors in the G2++ model, and its calibration to them."""

from math import exp, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration
from financepy.models.bachelier import Bachelier
from financepy.models.g2pp import G2PlusPlus, _basket_put
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import CapFloorTypes, SwapTypes

VALUE_DT = Date(3, 2, 2026)
CURVE = FlatDiscountCurve(VALUE_DT, 0.03, FrequencyTypes.CONTINUOUS, DayCountTypes.ACT_365F)
PAY, RECEIVE = SwapTypes.PAY, SwapTypes.RECEIVE
CAP, FLOOR = CapFloorTypes.CAP, CapFloorTypes.FLOOR
MODEL = G2PlusPlus(0.05, 0.01, 0.5, 0.012, -0.7)


def swaption(expiry, tenor, leg=PAY, strike=0.03):
    return IborSwaption(
        VALUE_DT,
        VALUE_DT.add_years(expiry),
        VALUE_DT.add_years(expiry + tenor),
        leg,
        strike,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
    )


def cap_floor(opt_type, strike, years=10):
    return IborCapFloor(
        VALUE_DT,
        VALUE_DT.add_years(years),
        opt_type,
        strike,
        None,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
    )


def swap(expiry, tenor, strike, rate=0.03):
    """Arguments of european_swaption for a semi-annual swap on a flat curve."""
    times = expiry + 0.5 * np.arange(1, 2 * tenor + 1)
    return expiry, times, np.full(len(times), 0.5 * strike), exp(-rate * expiry), np.exp(-rate * times)


def loading(speed, dt):
    return -np.expm1(-speed * dt) / speed if speed else dt


def payoff_integral(model, args, num_points=1500):
    """Payer and receiver by integrating the payoff over both factors, with no
    root search and no closed form."""
    expiry, times, flows, expiry_df, dfs = args
    _, cov = model.transition_moments(expiry)
    corr = min(max(cov[0, 1] / sqrt(cov[0, 0] * cov[1, 1]), -1.0), 1.0)
    chol = np.array([[1.0, 0.0], [corr, sqrt(1.0 - corr**2)]]) * np.sqrt(np.diag(cov))[:, None]

    nodes, weights = np.polynomial.legendre.leggauss(num_points)
    z, weights = 8.0 * nodes, 8.0 * weights * norm.pdf(8.0 * nodes)

    swap_value = np.ones((num_points, num_points))
    for i, (t, flow, df) in enumerate(zip(times, flows, dfs)):
        payment = flow + (i == len(times) - 1)
        g = np.array([loading(model.a, t - expiry), loading(model.b, t - expiry)]) @ chol
        bond = df / expiry_df * np.outer(np.exp(-g[0] * z - g[0] ** 2 / 2), np.exp(-g[1] * z - g[1] ** 2 / 2))
        swap_value -= payment * bond

    payer = weights @ np.maximum(swap_value, 0.0) @ weights
    receiver = weights @ np.maximum(-swap_value, 0.0) @ weights
    return expiry_df * payer, expiry_df * receiver


def jamshidian(a, sigma, args):
    """Payer and receiver in the one-factor Hull-White model."""
    expiry, times, flows, expiry_df, dfs = args
    payments = flows + (times == times[-1])
    vols = sigma * loading(a, times - expiry) * sqrt(loading(2 * a, expiry))
    fwds = dfs / expiry_df

    def bonds(z):
        return fwds * np.exp(-vols * z - vols**2 / 2)

    strikes = bonds(brentq(lambda z: payments @ bonds(z) - 1.0, -50.0, 50.0, xtol=1e-14))
    d1 = np.log(fwds / strikes) / vols + vols / 2
    calls = dfs * norm.cdf(d1) - strikes * expiry_df * norm.cdf(d1 - vols)
    puts = strikes * expiry_df * norm.cdf(vols - d1) - dfs * norm.cdf(-d1)
    return payments @ puts, payments @ calls


########################################################################################
# Prices


# QuantLib 1.44.1: G2SwaptionEngine with range 6 and 400 intervals, on the
# payment dates of the FinancePy swap, for a notional of one million
@pytest.mark.parametrize(
    "params, expiry, tenor, strike, payer, receiver",
    [
        ((0.05, 0.01, 0.5, 0.012, -0.7), 1, 5, 0.045, 160.845281, 66264.132218),
        ((0.05, 0.01, 0.5, 0.012, -0.7), 5, 5, 0.03, 25071.767776, 24172.967799),
        ((0.05, 0.01, 0.5, 0.012, -0.7), 5, 10, 0.03, 43845.206607, 42173.022596),
        ((0.1, 0.015, 0.8, 0.01, 0.3), 5, 10, 0.03, 53288.278373, 51616.094075),
        ((0.03, 0.008, 0.3, 0.01, -0.95), 5, 10, 0.03, 33349.468763, 31677.284996),
    ],
)
def test_swaptions_against_quantlib(params, expiry, tenor, strike, payer, receiver):
    model = G2PlusPlus(*params)
    values = [swaption(expiry, tenor, leg, strike).value(VALUE_DT, CURVE, model) for leg in (PAY, RECEIVE)]
    assert_allclose(values, [payer, receiver], atol=2e-3)


# QuantLib 1.44.1: sum of G2.discountBondOption over the caplets, and the
# intrinsic value of the first one, whose rate fixes on the valuation date
@pytest.mark.parametrize(
    "opt_type, strike, expected",
    [
        (CAP, 0.02, 105956.892279),
        (CAP, 0.03, 48410.314453),
        (CAP, 0.045, 11612.881806),
        (FLOOR, 0.02, 18207.362112),
        (FLOOR, 0.03, 46468.231355),
        (FLOOR, 0.045, 138381.969312),
    ],
)
def test_caps_and_floors_against_quantlib(opt_type, strike, expected):
    assert cap_floor(opt_type, strike).value(VALUE_DT, CURVE, MODEL) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("a, sigma", [(0.08, 0.012), (0.0, 0.01), (0.4, 0.03)])
@pytest.mark.parametrize("strike", [0.0, 0.01, 0.03, 0.06])
def test_one_factor_is_hull_white(a, sigma, strike):
    args = swap(5.0, 10, strike)
    expected = jamshidian(a, sigma, args)
    for model in (
        G2PlusPlus(a, sigma, 0.5, 0.0, 0.0),
        G2PlusPlus(0.5, 0.0, a, sigma, 0.3),
        # Two factors that always move together
        G2PlusPlus(a, 0.6 * sigma, a, 0.4 * sigma, 1.0),
    ):
        assert_allclose(model.european_swaption(*args), expected, atol=1e-10)


def test_one_factor_products_against_hw_tree():
    model = G2PlusPlus(0.08, 0.012, 0.5, 0.0, 0.0)
    instruments = [swaption(5, 10, leg, strike) for leg in (PAY, RECEIVE) for strike in (0.02, 0.04)]
    instruments += [cap_floor(opt_type, strike) for opt_type in (CAP, FLOOR) for strike in (0.02, 0.04)]
    for instrument in instruments:
        expected = instrument.value(VALUE_DT, CURVE, HWTree(0.012, 0.08))
        assert instrument.value(VALUE_DT, CURVE, model) == pytest.approx(expected, rel=3e-4)


@pytest.mark.parametrize(
    "params",
    [
        (0.05, 0.01, 0.5, 0.012, -0.7),
        (0.1, 0.015, 0.8, 0.01, 0.3),
        (0.0, 0.01, 0.3, 0.01, -0.9),
        # Almost perfect correlation
        (0.05, 0.01, 0.5, 0.012, -0.999),
        (0.3, 0.02, 0.05, 0.01, 0.999),
        # The Brownian motions are perfectly correlated
        (0.05, 0.01, 0.5, 0.012, -1.0),
    ],
)
@pytest.mark.parametrize("strike", [-0.01, 0.0, 0.03])
def test_swaptions_against_the_integral_of_the_payoff(params, strike):
    model, args = G2PlusPlus(*params), swap(5.0, 5, strike)
    assert_allclose(model.european_swaption(*args), payoff_integral(model, args), atol=2e-7)


@pytest.mark.parametrize("scale", [1.0, 1.3])
def test_basket_with_two_roots(scale):
    # One term falls and the other rises with z, so the sum is below one only
    # between two values of z, or for no value if it is large
    forwards, vols = scale * np.array([0.5, 0.45]), np.array([0.4, -0.3])

    def payoff(z):
        return max(1.0 - forwards @ np.exp(-vols * z - vols**2 / 2), 0.0) * norm.pdf(z)

    expected = quad(payoff, -8.0, 8.0, limit=500, epsabs=1e-13)[0]
    for angle in (0.0, 1.0):
        loadings = np.outer(vols, [np.cos(angle), np.sin(angle)])
        assert _basket_put(forwards, loadings) == pytest.approx(expected, abs=1e-11)
    assert (expected == 0.0) == (scale > 1.2)


def test_put_call_parity_and_exchange_of_the_factors():
    exchanged = G2PlusPlus(MODEL.b, MODEL.eta, MODEL.a, MODEL.sigma, MODEL.rho)
    for strike in (-0.02, 0.0, 0.03, 0.2):
        args = swap(3.0, 7, strike)
        _, _, flows, expiry_df, dfs = args
        payer, receiver = MODEL.european_swaption(*args)
        assert min(payer, receiver) >= 0.0
        assert payer - receiver == pytest.approx(expiry_df - flows @ dfs - dfs[-1], abs=1e-14)
        assert_allclose(exchanged.european_swaption(*args), (payer, receiver), atol=1e-14)


@pytest.mark.parametrize("model, expiry", [(MODEL, 0.0), (G2PlusPlus(0.1, 0.0, 0.2, 0.0, 0.5), 2.0)])
@pytest.mark.parametrize("strike", [0.01, 0.05])
@pytest.mark.parametrize("tenor", [1, 5])
def test_no_uncertainty_gives_the_intrinsic_value(model, expiry, strike, tenor):
    args = swap(expiry, tenor, strike)
    _, _, flows, expiry_df, dfs = args
    value = expiry_df - flows @ dfs - dfs[-1]
    assert_allclose(model.european_swaption(*args), [max(value, 0.0), max(-value, 0.0)], atol=1e-14)


def test_one_payment_is_an_option_on_a_zero_coupon_bond():
    alpha, strike, expiry, maturity = 0.5, 0.035, 2.0, 2.5
    args = (expiry, maturity, alpha * strike, CURVE.df_t(expiry), CURVE.df_t(maturity))
    growth = 1.0 + alpha * strike
    call, put = MODEL.option_on_zcb(expiry, maturity, 1.0 / growth, 1.0, CURVE)
    assert_allclose(MODEL.european_swaption(*args), (growth * put, growth * call), rtol=1e-12)
    # Splitting off a coupon of zero sends the same swap to the integral
    split = (expiry, [2.25, maturity], [0.0, alpha * strike], args[3], [CURVE.df_t(2.25), args[4]])
    assert_allclose(MODEL.european_swaption(*split), MODEL.european_swaption(*args), atol=1e-14)


def test_negative_strikes():
    for strike in (-0.01, -0.002):
        payer, receiver = [swaption(5, 5, leg, strike).value(VALUE_DT, CURVE, MODEL) for leg in (PAY, RECEIVE)]
        assert payer > receiver > 0.0
    floors = [cap_floor(FLOOR, strike).value(VALUE_DT, CURVE, MODEL) for strike in (-0.01, -0.002, 0.0, 0.002)]
    assert 0.0 < floors[0] < floors[1] < floors[2] < floors[3]


@pytest.mark.parametrize("curve_dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360])
def test_curve_that_starts_before_the_valuation_date(curve_dc_type):
    anchor_dt = VALUE_DT.add_days(-90)
    dts = [anchor_dt.add_years(n) for n in (1, 3, 7, 12, 20)]
    old_curve = DiscountCurve(anchor_dt, dts, np.exp(-0.025 * np.arange(1, 6) * 2.5), curve_dc_type=curve_dc_type)
    instruments = [swaption(5, 5), swaption(5, 5, RECEIVE), cap_floor(CAP, 0.04), cap_floor(FLOOR, 0.04)]

    for instrument in instruments:
        dts = [VALUE_DT.add_days(n) for n in range(1, 365 * 11)]
        new_curve = DiscountCurve(
            VALUE_DT, dts, old_curve.df(dts) / old_curve.df(VALUE_DT), curve_dc_type=curve_dc_type
        )
        expected = instrument.value(VALUE_DT, new_curve, MODEL)
        assert instrument.value(VALUE_DT, old_curve, MODEL) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "changes",
    [
        {0: -1.0},
        {0: 2.5},
        {1: [2.5, 3.0]},
        {1: [3.0, 2.5, 3.5]},
        {2: [0.01, -0.01, 0.01]},
        {2: [-0.01, -0.01, -1.0]},
        {2: [0.01, np.nan, 0.01]},
        {3: 0.0},
        {4: [0.9, -0.9, 0.9]},
    ],
)
def test_invalid_arguments(changes):
    args = [2.0, [2.5, 3.0, 3.5], [0.01, 0.01, 0.01], 0.95, [0.94, 0.93, 0.92]]
    MODEL.european_swaption(*args)
    for position, value in changes.items():
        args[position] = value
    with pytest.raises(FinError):
        MODEL.european_swaption(*args)


########################################################################################
# Calibration


def quotes(instruments, model=MODEL):
    return [instrument.value(VALUE_DT, CURVE, model) for instrument in instruments]


def calibrate(instruments, prices, **kwargs):
    return RatesModelCalibration(VALUE_DT, CURVE, instruments, prices, G2PlusPlus, **kwargs)


SWAPTIONS = [swaption(expiry, tenor) for expiry in (1, 3, 7) for tenor in (1, 4, 10)]


def test_calibration_recovers_the_parameters_from_swaptions():
    fit = calibrate(SWAPTIONS, quotes(SWAPTIONS))
    assert isinstance(fit.model, G2PlusPlus)
    assert_allclose(list(fit.params.values()), [0.05, 0.01, 0.5, 0.012, -0.7], rtol=1e-6)
    assert fit.check_calibration(verbose=False) < 1e-9


def test_calibration_to_caps_floors_and_swaptions():
    instruments = [cap_floor(CAP, 0.035, 2), cap_floor(FLOOR, 0.025, 5), cap_floor(CAP, 0.035, 10)] + SWAPTIONS[::2]
    fit = calibrate(instruments, quotes(instruments))
    assert_allclose(list(fit.params.values()), [0.05, 0.01, 0.5, 0.012, -0.7], rtol=1e-6)


def test_calibration_with_a_fixed_correlation():
    fit = calibrate(SWAPTIONS, quotes(SWAPTIONS), fixed_params={"rho": -0.7})
    assert fit.free_names == ["a", "sigma", "b", "eta"]
    assert fit.model.rho == -0.7
    assert_allclose(list(fit.params.values())[1:], [0.05, 0.01, 0.5, 0.012], rtol=1e-6)


def test_start_decides_which_factor_is_the_fast_one():
    start = {"a": 0.5, "sigma": 0.01, "b": 0.05, "eta": 0.01}
    fit = calibrate(SWAPTIONS, quotes(SWAPTIONS), initial_params=start)
    assert_allclose(list(fit.params.values()), [0.5, 0.012, 0.05, 0.01, -0.7], rtol=1e-6)


def test_two_factors_fit_a_hump_that_one_factor_cannot():
    # Normal volatilities that rise and then fall with the length of the swap
    vols = [0.0072, 0.0080, 0.0074, 0.0084, 0.0081, 0.0074, 0.0082, 0.0076, 0.0069]
    prices = [s.value(VALUE_DT, CURVE, Bachelier(vol)) for s, vol in zip(SWAPTIONS, vols)]
    two_factors = calibrate(SWAPTIONS, prices)
    one_factor = RatesModelCalibration(VALUE_DT, CURVE, SWAPTIONS, prices, HWTree)
    assert two_factors.rms_weighted_error < 0.5 * one_factor.rms_weighted_error
    # The best fit is a minimum, also against moves of all parameters at once
    rng = np.random.default_rng(5)
    best = np.array(list(two_factors.params.values()))
    for _ in range(20):
        trial = best * (1.0 + 0.02 * rng.standard_normal(5))
        trial[4] = np.clip(trial[4], -1.0, 1.0)
        errors = np.array(quotes(SWAPTIONS, G2PlusPlus(*trial))) / prices - 1.0
        assert sqrt(np.mean(errors**2)) >= two_factors.rms_weighted_error
