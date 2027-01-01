"""Libor market model: volatilities, prices and calibration to swaptions."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration
from financepy.models.black import Black
from financepy.models.lmm import LMM
from financepy.models.lmm_mc import lmm_swaption_vol_approx
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.calendar import BusDayAdjustTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import CapFloorTypes, SwapTypes

VALUE_DT = Date(2, 2, 2021)
CURVE = FlatDiscountCurve(VALUE_DT, 0.03)
STEEP_CURVE = DiscountCurve(
    VALUE_DT,
    [VALUE_DT.add_years(n) for n in (1, 2, 5, 10, 20)],
    np.exp(-np.array([0.010, 0.016, 0.026, 0.034, 0.038]) * np.array([1.0, 2.0, 5.0, 10.0, 20.0])),
)
PAY, RECEIVE = SwapTypes.PAY, SwapTypes.RECEIVE
PARAMS = {"vol_short": 0.18, "vol_long": 0.12, "hump": 0.12, "decay": 0.6, "corr_decay": 0.06}
MODEL = LMM(**PARAMS)


def swaption(expiry, length, leg=PAY, strike=0.03, **kwargs):
    return IborSwaption(
        VALUE_DT,
        VALUE_DT.add_years(expiry),
        VALUE_DT.add_years(expiry + length),
        leg,
        strike,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_365F,
        **kwargs,
    )


def cap(tenor, strike=0.03, opt_type=CapFloorTypes.CAP):
    return IborCapFloor(VALUE_DT, tenor, opt_type, strike)


def matrix(**kwargs):
    return [swaption(e, n, **kwargs) for e in (1, 3, 5, 10) for n in (1, 5, 10)]


def prices(instruments, model, curve=CURVE):
    return [x.value(VALUE_DT, curve, model) for x in instruments]


def calibrate(instruments, quotes, curve=CURVE, **kwargs):
    return RatesModelCalibration(VALUE_DT, curve, instruments, quotes, LMM, **kwargs)


########################################################################################
# Volatilities


def test_fwd_vol_is_the_abcd_function():
    # a = 0.18 - 0.12 = 0.06, b = 0.12, c = 0.6, d = 0.12. By hand at u = 2:
    # (0.06 + 0.24) * exp(-1.2) + 0.12 = 0.210358
    assert MODEL.fwd_vol(0.0) == pytest.approx(0.18)
    assert MODEL.fwd_vol(2.0) == pytest.approx(0.210358, abs=1e-6)
    assert MODEL.fwd_vol(100.0) == pytest.approx(0.12)


@pytest.mark.parametrize("vol_short,vol_long,hump", [(0.18, 0.12, 0.12), (0.05, 0.30, 0.0), (0.6, 0.0, 0.5)])
@pytest.mark.parametrize("decay", [0.0, 1e-8, 0.5, 5.0])
@pytest.mark.parametrize("t_exp", [0.01, 2.0, 20.0])
def test_covariance_is_the_integral_of_the_vols(vol_short, vol_long, hump, decay, t_exp):
    model = LMM(vol_short, vol_long, hump, decay, 0.1)
    fix_times = [t_exp, t_exp + 0.25, t_exp + 7.0]
    cov = model.avg_covariance(fix_times, t_exp)

    # Split where the volatility changes fastest, near the end for a high decay
    knots = [t_exp - x for x in (0.05, 0.25, 1.0, 4.0) if x < t_exp]
    for i, ti in enumerate(fix_times):
        for j, tj in enumerate(fix_times):
            integral = quad(
                lambda t: model.fwd_vol(ti - t) * model.fwd_vol(tj - t), 0.0, t_exp, points=knots or None, epsabs=1e-14
            )[0]
            assert cov[i, j] == pytest.approx(np.exp(-0.1 * abs(ti - tj)) * integral / t_exp, rel=1e-9)


def test_covariance_at_expiry_is_the_instantaneous_one():
    assert MODEL.caplet_vol(0.0) == pytest.approx(0.18)
    vols = MODEL.fwd_vol(np.array([0.0, 1.0]))
    np.testing.assert_allclose(MODEL.avg_covariance([0.0, 1.0], 0.0), np.outer(vols, vols) * MODEL.correlation([0, 1]))


@pytest.mark.parametrize("a,b", [(1, 2), (1, 6), (3, 8), (5, 12)])
def test_swaption_vol_agrees_with_the_function_for_flat_vols(a, b):
    # lmm_swaption_vol_approx has one volatility per forward, constant in time.
    # With flat volatilities both are Rebonato's formula on the same inputs.
    fwds = 0.02 + 0.003 * np.arange(12)
    taus = np.ones(12)
    model = LMM(0.2, 0.2, corr_decay=0.08)
    rho = model.correlation(np.arange(12.0))
    expected = lmm_swaption_vol_approx(a, b, fwds, taus, np.full(12, 0.2), rho)

    float_leg_pvs = (fwds * np.cumprod(1.0 / (1.0 + fwds)))[a:b]
    assert model.swaption_vol(a, np.arange(a, b), float_leg_pvs) == pytest.approx(expected, rel=1e-12)


########################################################################################
# Prices


def simulated_swaption(model, fwds, expiry, num_paths, steps_per_year, seed):
    """At the money payer swaption by simulation of all the annual forwards in
    the spot measure, written independently of lmm_mc.py, whose volatilities do
    not depend on time. Returns the price, its standard error and the annuity."""
    n = len(fwds)
    fix = np.arange(n, dtype=float)
    dfs = np.cumprod(1.0 / (1.0 + fwds))
    annuity = dfs[expiry:].sum()
    strike = (dfs[expiry - 1] - dfs[-1]) / annuity
    rng = np.random.default_rng(seed)
    corr = np.exp(-model.corr_decay * np.abs(fix[:, None] - fix[None, :]))
    log_f = np.tile(np.log(fwds), (num_paths, 1))
    account = np.full(num_paths, 1.0 + fwds[0])
    dt = 1.0 / steps_per_year

    def drift(x, cov):
        # Sum over the forwards j <= i that have not fixed
        g = np.exp(x) / (1.0 + np.exp(x))
        return g @ np.triu(cov)

    for year in range(1, expiry + 1):
        chol = np.linalg.cholesky(corr[year:, year:])
        for step in range(steps_per_year):
            t = year - 1 + (step + 0.5) * dt
            vols = model.fwd_vol(fix[year:] - t)
            cov = corr[year:, year:] * np.outer(vols, vols)
            z = rng.standard_normal((num_paths // 2, n - year))
            shock = np.vstack([z, -z]) @ chol.T * vols * np.sqrt(dt) - 0.5 * vols**2 * dt
            x = log_f[:, year:]
            start = drift(x, cov)
            end = drift(x + start * dt + shock, cov)
            log_f[:, year:] = x + 0.5 * (start + end) * dt + shock
        if year < expiry:
            account *= 1.0 + np.exp(log_f[:, year])

    bonds = np.cumprod(1.0 / (1.0 + np.exp(log_f[:, expiry:])), axis=1)
    payoff = np.maximum(1.0 - bonds[:, -1] - strike * bonds.sum(axis=1), 0.0) / account
    pairs = 0.5 * (payoff[: num_paths // 2] + payoff[num_paths // 2 :])
    return pairs.mean(), pairs.std() / np.sqrt(len(pairs)), annuity, strike


@pytest.mark.parametrize("expiry,length", [(1, 1), (1, 9), (5, 5)])
def test_swaption_price_agrees_with_simulation(expiry, length):
    # Flat curve at 5%. The approximation is good to about 0.1% volatility here
    n = expiry + length
    fwds = np.full(n, 0.05)
    price, error, annuity, strike = simulated_swaption(MODEL, fwds, expiry, 40000, 4, seed=7)

    pvs = (fwds * np.cumprod(1.0 / (1.0 + fwds)))[expiry:]
    vol = MODEL.swaption_vol(expiry, np.arange(expiry, n), pvs)
    d = 0.5 * vol * np.sqrt(expiry)
    vega = annuity * strike * norm.pdf(d) * np.sqrt(expiry)
    assert annuity * strike * (2.0 * norm.cdf(d) - 1.0) == pytest.approx(price, abs=3.0 * error + 0.001 * vega)


@pytest.mark.parametrize("curve", [CURVE, STEEP_CURVE])
@pytest.mark.parametrize("leg,opt_type", [(PAY, CapFloorTypes.CAP), (RECEIVE, CapFloorTypes.FLOOR)])
def test_one_period_swaption_is_a_caplet(curve, leg, opt_type):
    # Three months from 21 to 24 months, with the same day count in both
    dc_type = DayCountTypes.ACT_365F
    start, end = VALUE_DT.add_months(21), VALUE_DT.add_months(24)
    option = IborSwaption(
        VALUE_DT, start, end, leg, 0.025, FrequencyTypes.QUARTERLY, dc_type, float_dc_type=dc_type
    ).value(VALUE_DT, curve, MODEL)
    caplet = IborCapFloor(VALUE_DT, end, opt_type, 0.025, accrual_dc_type=dc_type).value_caplet_floor_let(
        VALUE_DT, start, end, curve, MODEL
    )
    assert option > 1.0
    assert option == pytest.approx(caplet, rel=1e-9)


@pytest.mark.parametrize("curve", [CURVE, STEEP_CURVE])
@pytest.mark.parametrize("strike", [0.02, 0.03, 0.05])
def test_payer_less_receiver_is_the_swap(curve, strike):
    payer, receiver = swaption(3, 5, PAY, strike), swaption(3, 5, RECEIVE, strike)
    difference = payer.value(VALUE_DT, curve, MODEL) - receiver.value(VALUE_DT, curve, MODEL)
    assert difference == pytest.approx(1e6 * payer.pv01 * (payer.fwd_swap_rate - strike), abs=0.1)


def test_flat_vol_and_one_factor_is_black():
    # On any curve, the same volatility for all forwards that move together is
    # the volatility of the swap rate
    options = matrix() + matrix(leg=RECEIVE) + [cap("5Y")]
    np.testing.assert_allclose(prices(options, LMM(0.2, 0.2), STEEP_CURVE), prices(options, Black(0.2), STEEP_CURVE))


def test_correlation_lowers_swaptions_and_not_caps():
    lower = LMM(**{**PARAMS, "corr_decay": 0.5})
    assert swaption(5, 10).value(VALUE_DT, CURVE, lower) < 0.8 * swaption(5, 10).value(VALUE_DT, CURVE, MODEL)
    assert cap("10Y").value(VALUE_DT, CURVE, lower) == cap("10Y").value(VALUE_DT, CURVE, MODEL)


def test_valuation_dates_and_expiry():
    # On the expiry date the price is the intrinsic value
    expired = swaption(1, 5, strike=0.02)
    value = expired.value(expired.exercise_dt, FlatDiscountCurve(expired.exercise_dt, 0.03), MODEL)
    assert value == pytest.approx(1e6 * expired.pv01 * (expired.fwd_swap_rate - 0.02))

    # 5 February 2022 is a Saturday
    for adjust in BusDayAdjustTypes:
        option = IborSwaption(
            VALUE_DT, Date(5, 2, 2022), Date(5, 2, 2025), PAY, 0.03, FrequencyTypes.ANNUAL, DayCountTypes.ACT_365F,
            bus_day_adjust_type=adjust,
        )
        assert option.value(VALUE_DT, CURVE, LMM(0.2, 0.2)) == pytest.approx(option.value(VALUE_DT, CURVE, Black(0.2)))


########################################################################################
# Calibration


@pytest.mark.parametrize("curve", [CURVE, STEEP_CURVE])
@pytest.mark.parametrize("params", [
    PARAMS,
    {"vol_short": 0.08, "vol_long": 0.25, "hump": 0.02, "decay": 0.3, "corr_decay": 0.02},
    {"vol_short": 0.40, "vol_long": 0.10, "hump": 0.2, "decay": 1.2, "corr_decay": 0.15},
])
def test_swaptions_give_the_parameters_back(curve, params):
    options = matrix()
    fit = calibrate(options, prices(options, LMM(**params), curve), curve)

    assert isinstance(fit.model, LMM)
    assert fit.params == pytest.approx(params, abs=1e-7)
    assert fit.check_calibration(verbose=False) < 1e-9


def test_other_start_and_weights_give_the_same_fit():
    options = matrix(leg=RECEIVE)
    start = {"vol_short": 0.5, "vol_long": 0.3, "hump": 0.4, "decay": 1.5, "corr_decay": 0.4}
    fit = calibrate(options, prices(options, MODEL), initial_params=start, weights=np.ones(len(options)))
    assert fit.params == pytest.approx(PARAMS, abs=1e-6)


def test_caps_give_the_volatility_and_swaptions_the_correlation():
    caps = [cap(tenor) for tenor in ("1Y", "2Y", "3Y", "5Y", "7Y", "10Y")]
    volatility = calibrate(caps, prices(caps, MODEL), fixed_params={"corr_decay": 0.0}).params
    assert volatility == pytest.approx({**PARAMS, "corr_decay": 0.0}, abs=1e-6)

    del volatility["corr_decay"]
    options = [swaption(1, 10), swaption(5, 5)]
    fit = calibrate(options, prices(options, MODEL), fixed_params=volatility)
    assert fit.params == pytest.approx(PARAMS, abs=1e-6)


def test_errors_of_a_market_the_model_cannot_match():
    options = matrix()
    vols = [0.165, 0.135, 0.120, 0.170, 0.125, 0.115, 0.160, 0.115, 0.105, 0.135, 0.095, 0.085]
    quotes = np.array([o.value(VALUE_DT, CURVE, Black(v)) for o, v in zip(options, vols)])
    fit = calibrate(options, quotes)

    errors = np.array(prices(options, LMM(**fit.params))) / quotes - 1.0
    np.testing.assert_allclose(fit.price_errors / quotes, errors, atol=1e-12)
    assert 0.05 < fit.check_calibration(verbose=False) < 0.10
    for name, value in fit.params.items():
        for factor in (0.98, 1.02):
            moved = prices(options, LMM(**{**fit.params, name: factor * value}))
            assert np.sum((np.array(moved) / quotes - 1.0) ** 2) >= np.sum(errors**2)


########################################################################################


def test_bad_inputs_raise():
    for name in PARAMS:
        for value in (-0.01, np.nan, np.inf):
            with pytest.raises(FinError, match="finite and non-negative"):
                LMM(**{**PARAMS, name: value})
    with pytest.raises(FinError, match="fixes before t_exp"):
        MODEL.avg_covariance([1.0, 2.0], 1.5)
    with pytest.raises(FinError, match="one floating payment value per forward"):
        MODEL.swaption_vol(1.0, [1.0, 2.0], [0.03])
    with pytest.raises(FinError, match="positive forward rates"):
        swaption(1, 3).value(VALUE_DT, FlatDiscountCurve(VALUE_DT, -0.005), MODEL)
    with pytest.raises(FinError, match="as many instruments"):
        calibrate([swaption(1, 3)], [5000.0])


def test_repr():
    assert "CORR DECAY" in repr(MODEL)
