# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""Greeks of EquityAmericanOption against values that do not use its code: the
closed-form European Greeks, and wide bumps of a tree written here. Theta is per
year and negative when the option loses value as time passes."""

from functools import lru_cache
from math import erf, exp, log, pi, sqrt

import numpy as np
import pytest

from financepy.utils.date import Date
from financepy.models.black_scholes import BlackScholes
from financepy.models.bs_american_analytic import BlackScholesAlgorithmTypes
from financepy.models.equity_crr_tree import crr_tree_val_avg
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.global_types import OptionTypes
from financepy.products.equity.equity_american_option import EquityAmericanOption
from financepy.products.equity.equity_option import EquityOption
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption

CRR_TREE = BlackScholesAlgorithmTypes.CRR_TREE
CRR_RICHARDSON = BlackScholesAlgorithmTypes.CRR_RICHARDSON
LEISEN_REIMER = BlackScholesAlgorithmTypes.LEISEN_REIMER

AMERICAN_CALL = OptionTypes.AMERICAN_CALL
AMERICAN_PUT = OptionTypes.AMERICAN_PUT

VALUE_DT = Date(1, 1, 2025)
STRIKE = 100.0
VOL = 0.20
MODEL = BlackScholes(VOL)
GREEKS = ("delta", "gamma", "theta")

# The default tree has 200 steps a year, so about 50 for the three month options,
# and its Greeks have an error of order 1/steps. The largest errors in the tests
# below are 0.0013, 0.00043 and 0.082, and these allow about 1.5 times that. The
# 0.1% bump that they have to catch misses gamma by 0.0017 or more in every case.
TOLERANCE = {"delta": 0.002, "gamma": 0.0006, "theta": 0.12}

########################################################################################


def make_option(num_days, opt_type, num_options=1.0):
    return EquityAmericanOption(
        VALUE_DT.add_days(num_days), STRIKE, opt_type, num_options
    )


def market(rate, dividend_yield):
    return (
        FlatDiscountCurve(VALUE_DT, rate),
        FlatDiscountCurve(VALUE_DT, dividend_yield),
        MODEL,
    )


def cc_rate(rate, num_days):
    """The continuous rate the product reads from the curve."""
    return FlatDiscountCurve(VALUE_DT, rate).zero_rate_cc(VALUE_DT.add_days(num_days))


def tree_price(spot, r, q, t, opt_type, num_steps=1000):
    """American price, as the mean of two binomial trees."""

    phi = 1.0 if opt_type is AMERICAN_CALL else -1.0
    prices = []

    for n in (num_steps, num_steps + 1):
        dt = t / n
        up = exp(VOL * sqrt(dt))
        p = (exp((r - q) * dt) - 1.0 / up) / (up - 1.0 / up)
        spots = spot * up ** np.arange(-n, n + 1, 2.0)
        values = np.maximum(phi * (spots - STRIKE), 0.0)

        for _ in range(n):
            spots = spots[1:] / up
            hold = exp(-r * dt) * (p * values[1:] + (1.0 - p) * values[:-1])
            values = np.maximum(phi * (spots - STRIKE), hold)

        prices.append(values[0])

    return np.mean(prices)


@lru_cache(maxsize=None)
def reference_greeks(spot, r, q, t, opt_type):
    """Central differences of tree_price. The spot moves by 4% and 2%, several
    times the node spacing, and the two are combined to cancel the error of order
    bump squared. The number of steps stays the same when time moves."""

    mid = tree_price(spot, r, q, t, opt_type)
    deltas, gammas = [], []

    for ds in (0.04 * spot, 0.02 * spot):
        up = tree_price(spot + ds, r, q, t, opt_type)
        dn = tree_price(spot - ds, r, q, t, opt_type)
        deltas.append((up - dn) / (2.0 * ds))
        gammas.append((up - 2.0 * mid + dn) / ds**2)

    dt = 0.02 * t
    sooner = tree_price(spot, r, q, t - dt, opt_type)
    later = tree_price(spot, r, q, t + dt, opt_type)

    return {
        "delta": (4.0 * deltas[1] - deltas[0]) / 3.0,
        "gamma": (4.0 * gammas[1] - gammas[0]) / 3.0,
        "theta": (sooner - later) / (2.0 * dt),
    }


def check_greeks(actual, expected, scale=1.0):
    for name in GREEKS:
        assert actual[name] == pytest.approx(
            expected[name], abs=TOLERANCE[name] * scale
        ), name


def product_greeks(option, spot, curves_and_model, **kwargs):
    return {
        name: getattr(option, name)(VALUE_DT, spot, *curves_and_model, **kwargs)
        for name in GREEKS
    }


########################################################################################


@pytest.mark.parametrize("algo_type", [CRR_TREE, CRR_RICHARDSON])
@pytest.mark.parametrize("num_days", [90, 365])
@pytest.mark.parametrize("spot", [80.0, 95.0, 100.0, 110.0, 125.0])
def test_call_without_dividends_has_european_greeks(spot, num_days, algo_type):
    """It is never optimal to exercise this call early, so its Greeks are the
    Black-Scholes ones. EquityVanillaOption must use the same sign and units."""

    t = num_days / 365.0
    r = cc_rate(0.05, num_days)
    d1 = (log(spot / STRIKE) + (r + VOL**2 / 2.0) * t) / (VOL * sqrt(t))
    d2 = d1 - VOL * sqrt(t)
    density = exp(-d1 * d1 / 2.0) / sqrt(2.0 * pi)
    expected = {
        "delta": (1.0 + erf(d1 / sqrt(2.0))) / 2.0,
        "gamma": density / (spot * VOL * sqrt(t)),
        "theta": -spot * density * VOL / (2.0 * sqrt(t))
        - r * STRIKE * exp(-r * t) * (1.0 + erf(d2 / sqrt(2.0))) / 2.0,
    }

    curves = market(0.05, 0.0)
    american = make_option(num_days, AMERICAN_CALL)
    european = EquityVanillaOption(
        VALUE_DT.add_days(num_days), STRIKE, OptionTypes.EUROPEAN_CALL
    )

    check_greeks(product_greeks(american, spot, curves, algo_type=algo_type), expected)
    check_greeks(product_greeks(european, spot, curves), expected, scale=1e-3)


########################################################################################

HOLD_CASES = [
    (AMERICAN_PUT, 0.05, 0.0, 365, 95.0),
    (AMERICAN_PUT, 0.05, 0.0, 365, 100.0),
    (AMERICAN_PUT, 0.05, 0.0, 180, 110.0),
    (AMERICAN_PUT, 0.05, 0.0, 90, 110.0),
    (AMERICAN_PUT, 0.06, 0.04, 365, 100.0),
    (AMERICAN_CALL, 0.03, 0.06, 365, 100.0),
    (AMERICAN_CALL, 0.03, 0.06, 90, 95.0),
]


@pytest.mark.parametrize("algo_type", [CRR_TREE, CRR_RICHARDSON])
@pytest.mark.parametrize("opt_type, rate, div, num_days, spot", HOLD_CASES)
def test_early_exercise_greeks(opt_type, rate, div, num_days, spot, algo_type):
    """Against wide bumps of the tree above, and against the Black-Scholes
    equation, which holds where the option is not exercised."""

    option = make_option(num_days, opt_type)
    curves = market(rate, div)
    r, q = cc_rate(rate, num_days), cc_rate(div, num_days)
    actual = product_greeks(option, spot, curves, algo_type=algo_type)

    check_greeks(actual, reference_greeks(spot, r, q, num_days / 365.0, opt_type))

    value = option.value(VALUE_DT, spot, *curves, algo_type=algo_type)
    drift = (r - q) * spot * actual["delta"]
    convexity = 0.5 * VOL**2 * spot**2 * actual["gamma"]
    assert actual["theta"] + drift + convexity == pytest.approx(
        r * value, abs=TOLERANCE["theta"]
    )


########################################################################################


@pytest.mark.parametrize("algo_type", [CRR_TREE, CRR_RICHARDSON])
def test_greeks_where_the_put_is_exercised(algo_type):
    """Deep in the money the put is worth strike less spot."""

    actual = product_greeks(
        make_option(365, AMERICAN_PUT), 60.0, market(0.05, 0.0), algo_type=algo_type
    )

    assert actual["delta"] == pytest.approx(-1.0, abs=1e-10)
    assert actual["gamma"] == pytest.approx(0.0, abs=1e-10)
    assert actual["theta"] == pytest.approx(0.0, abs=1e-8)


########################################################################################


@pytest.mark.parametrize(
    "error", ["small_bump", "flipped_sign", "missing_num_options", "theta_per_day"]
)
def test_checks_reject_wrong_greeks(error):
    """check_greeks must fail on the mistakes it is there to catch."""

    num_options = 10.0
    option = make_option(90, AMERICAN_PUT, num_options)
    args = (VALUE_DT, 110.0, *market(0.05, 0.0))
    reference = reference_greeks(
        110.0, cc_rate(0.05, 90), 0.0, 90 / 365.0, AMERICAN_PUT
    )
    expected = {name: num_options * reference[name] for name in GREEKS}
    actual = product_greeks(option, 110.0, args[2:])
    check_greeks(actual, expected, scale=num_options)

    if error == "small_bump":
        wrong = {**actual, "gamma": EquityOption.gamma(option, *args)}
    elif error == "flipped_sign":
        wrong = {**actual, "theta": -actual["theta"]}
    elif error == "missing_num_options":
        wrong = {name: actual[name] / num_options for name in GREEKS}
    else:
        wrong = {**actual, "theta": actual["theta"] / 365.0}

    with pytest.raises(AssertionError):
        check_greeks(wrong, expected, scale=num_options)


########################################################################################


def test_value_is_still_the_tree_value():
    """The value and the Greeks come from one tree, with the same parameters."""

    option = make_option(365, AMERICAN_PUT)
    curves = market(0.05, 0.0)
    r = cc_rate(0.05, 365)

    for steps in (50, 200):
        tree = crr_tree_val_avg(
            100.0, r, 0.0, VOL, steps, 1.0, AMERICAN_PUT.value, STRIKE, True
        )
        kwargs = {"num_steps_per_year": steps}
        value = option.value(VALUE_DT, 100.0, *curves, **kwargs)
        assert value == pytest.approx(tree["value"], rel=1e-10)

        actual = product_greeks(option, 100.0, curves, **kwargs)
        assert actual == pytest.approx({name: tree[name] for name in GREEKS}, rel=1e-8)


########################################################################################


def test_array_of_spots():

    option = make_option(365, AMERICAN_PUT, 3.0)
    curves = market(0.05, 0.0)
    spots = np.array([60.0, 95.0, 110.0])

    for name, values in product_greeks(option, spots, curves).items():
        assert values.shape == (3,)
        for spot, value in zip(spots, values):
            assert value == product_greeks(option, spot, curves)[name]


########################################################################################


@pytest.mark.parametrize(
    "opt_type, kwargs",
    [
        (AMERICAN_PUT, {"algo_type": LEISEN_REIMER}),
        (OptionTypes.EUROPEAN_PUT, {}),
    ],
)
def test_smooth_prices_are_still_bumped(opt_type, kwargs):
    """These prices are smooth in the spot, so the Greeks do not change."""

    option = make_option(365, opt_type)
    curves = market(0.05, 0.0)

    for name, value in product_greeks(option, 100.0, curves, **kwargs).items():
        bumped = getattr(EquityOption, name)(option, VALUE_DT, 100.0, *curves, **kwargs)
        assert value == bumped


########################################################################################


@pytest.mark.parametrize("algo_type", [CRR_TREE, CRR_RICHARDSON, LEISEN_REIMER])
@pytest.mark.parametrize(
    "opt_type, spot, payoff, delta",
    [
        (AMERICAN_CALL, 110.0, 10.0, 1.0),
        (AMERICAN_CALL, 90.0, 0.0, 0.0),
        (AMERICAN_PUT, 90.0, 10.0, -1.0),
        (AMERICAN_PUT, 110.0, 0.0, 0.0),
    ],
)
def test_option_on_its_expiry_date(opt_type, spot, payoff, delta, algo_type):
    """There is no time left, so the option is worth its payoff. Away from the
    strike this is linear in the spot and does not depend on the volatility."""

    option = make_option(0, opt_type)
    args = VALUE_DT, spot, *market(0.05, 0.02)

    assert option.value(*args, algo_type=algo_type) == payoff
    assert option.delta(*args, algo_type=algo_type) == pytest.approx(delta, abs=1e-8)
    assert option.gamma(*args, algo_type=algo_type) == pytest.approx(0.0, abs=1e-8)
    assert option.vega(*args, algo_type=algo_type) == 0.0


@pytest.mark.parametrize("algo_type", [CRR_TREE, CRR_RICHARDSON])
@pytest.mark.parametrize("opt_type, delta", [(AMERICAN_CALL, 0.5), (AMERICAN_PUT, -0.5)])
def test_option_at_the_money_on_its_expiry_date(opt_type, delta, algo_type):
    """The payoff has a corner here. EquityVanillaOption takes the middle delta."""

    option = make_option(0, opt_type)
    args = VALUE_DT, STRIKE, *market(0.05, 0.02)

    assert option.value(*args, algo_type=algo_type) == 0.0
    assert option.delta(*args, algo_type=algo_type) == delta


@pytest.mark.parametrize("opt_type, spot", [(AMERICAN_CALL, 110.0), (AMERICAN_PUT, 90.0)])
def test_leisen_reimer_theta_one_day_before_expiry(opt_type, spot):
    """This theta needs the value on the expiry date. An option which is deep in
    the money and exercised at once has the same value on both days."""

    dividend_yield = 0.08 if opt_type is AMERICAN_CALL else 0.0
    option = make_option(1, opt_type)
    args = VALUE_DT, spot, *market(0.02, dividend_yield)

    assert option.value(*args, algo_type=LEISEN_REIMER) == pytest.approx(10.0)
    assert option.theta(*args, algo_type=LEISEN_REIMER) == pytest.approx(0.0, abs=1e-6)
