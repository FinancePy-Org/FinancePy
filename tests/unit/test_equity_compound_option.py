# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
import numpy as np
import pytest

from financepy.products.equity.equity_compound_option import (
    EquityCompoundOption,
)
from financepy.utils.global_types import OptionTypes
from financepy.models.black_scholes import BlackScholes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.date import Date

value_dt = Date(1, 1, 2015)
expiry_dt1 = Date(1, 1, 2017)
expiry_dt2 = Date(1, 1, 2018)
k1 = 5.0
k2 = 95.0
stock_price = 85.0
volatility = 0.15
interest_rate = 0.035
dividend_yield = 0.01

model = BlackScholes(volatility)
discount_curve = FlatDiscountCurve(value_dt, interest_rate)
dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

num_steps = 200


def assert_close(value, expected, tol=2.0e-3):
    assert np.isclose(value, expected, atol=tol), (
        f"value={value:.10f}, expected={expected:.10f}, " f"diff={value - expected:.10f}"
    )


########################################################################################


def test_european():

    stock_price = 85.0

    opt_type1 = OptionTypes.EUROPEAN_CALL
    opt_type2 = OptionTypes.EUROPEAN_CALL

    cmpd_option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)
    value = cmpd_option.value(value_dt, stock_price, discount_curve, dividend_curve, model)
    values = cmpd_option.value_tree(value_dt, stock_price, discount_curve, dividend_curve, model, num_steps)

    assert round(value, 3) == 4.606
    assert round(values[0], 3) == 4.602

    opt_type1 = OptionTypes.EUROPEAN_CALL
    opt_type2 = OptionTypes.EUROPEAN_PUT

    cmpd_option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)
    value = cmpd_option.value(value_dt, stock_price, discount_curve, dividend_curve, model)
    values = cmpd_option.value_tree(value_dt, stock_price, discount_curve, dividend_curve, model, num_steps)

    assert round(value, 3) == 6.714
    assert round(values[0], 3) == 6.712

    opt_type1 = OptionTypes.EUROPEAN_PUT
    opt_type2 = OptionTypes.EUROPEAN_CALL

    cmpd_option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)
    value = cmpd_option.value(value_dt, stock_price, discount_curve, dividend_curve, model)
    values = cmpd_option.value_tree(value_dt, stock_price, discount_curve, dividend_curve, model, num_steps)

    assert_close(value, 2.016)
    assert_close(values[0], 2.014)

    opt_type1 = OptionTypes.EUROPEAN_PUT
    opt_type2 = OptionTypes.EUROPEAN_PUT

    cmpd_option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)
    value = cmpd_option.value(value_dt, stock_price, discount_curve, dividend_curve, model)
    values = cmpd_option.value_tree(value_dt, stock_price, discount_curve, dividend_curve, model, num_steps)

    assert_close(value, 1.087)
    assert_close(values[0], 1.087)


########################################################################################

CALLS = (OptionTypes.EUROPEAN_CALL, OptionTypes.AMERICAN_CALL)
AMERICAN = (OptionTypes.AMERICAN_CALL, OptionTypes.AMERICAN_PUT)
EUROPEAN_STYLE = {
    OptionTypes.AMERICAN_CALL: OptionTypes.EUROPEAN_CALL,
    OptionTypes.AMERICAN_PUT: OptionTypes.EUROPEAN_PUT,
}


def reference_tree(s0, opt_type1, opt_type2, steps):
    """CRR tree that rolls back the underlying option and the compound option
    side by side. Exercising the compound option early delivers the underlying
    option, so its exercise value at a node is the payoff on that option."""

    t1 = (expiry_dt1 - value_dt) / 365.0
    t2 = (expiry_dt2 - value_dt) / 365.0
    r = discount_curve.zero_rate_cc(expiry_dt2)
    q = dividend_curve.zero_rate_cc(expiry_dt2)

    dt = t2 / steps
    steps1 = int(round(t1 / dt))
    up = np.exp(volatility * np.sqrt(dt))
    prob = (np.exp((r - q) * dt) - 1.0 / up) / (up - 1.0 / up)
    df = np.exp(-r * dt)

    def payoff(x, k, opt_type):
        return np.maximum(x - k if opt_type in CALLS else k - x, 0.0)

    def stock(i):
        return s0 * up ** (2.0 * np.arange(i + 1) - i)

    def hold(x):
        return df * (prob * x[1:] + (1.0 - prob) * x[:-1])

    underlying = payoff(stock(steps), k2, opt_type2)

    for i in range(steps - 1, -1, -1):
        underlying = hold(underlying)
        if opt_type2 in AMERICAN:
            underlying = np.maximum(underlying, payoff(stock(i), k2, opt_type2))
        if i == steps1:
            compound = payoff(underlying, k1, opt_type1)
        elif i < steps1:
            compound = hold(compound)
            if opt_type1 in AMERICAN:
                compound = np.maximum(compound, payoff(underlying, k1, opt_type1))

    return compound[0], underlying[0]


@pytest.mark.parametrize("s0", [70.0, 85.0, 110.0])
@pytest.mark.parametrize("opt_type2", list(CALLS) + [OptionTypes.EUROPEAN_PUT, OptionTypes.AMERICAN_PUT])
@pytest.mark.parametrize("opt_type1", list(AMERICAN))
def test_american_compound(opt_type1, opt_type2, s0):

    args = (value_dt, s0, discount_curve, dividend_curve, model, num_steps)

    option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)
    value = option.value(*args)

    v1, u1 = reference_tree(s0, opt_type1, opt_type2, num_steps)
    v2, u2 = reference_tree(s0, opt_type1, opt_type2, num_steps + 1)
    assert np.isclose(value, 0.5 * (v1 + v2), atol=1e-8)
    assert option.value_tree(*args)[0] == value

    # Worth at least immediate exercise into the underlying option ...
    underlying = 0.5 * (u1 + u2)
    sign = 1.0 if opt_type1 in CALLS else -1.0
    assert value >= sign * (underlying - k1) - 1e-8

    # ... and at least the compound option without early exercise
    european = EquityCompoundOption(
        expiry_dt1, EUROPEAN_STYLE[opt_type1], k1, expiry_dt2, opt_type2, k2
    )
    assert value >= european.value_tree(*args)[0] - 1e-8

    # A put on an option can never pay more than its strike
    if opt_type1 == OptionTypes.AMERICAN_PUT:
        assert value <= k1


@pytest.mark.parametrize(
    "opt_type1, opt_type2, expected",
    [
        (OptionTypes.AMERICAN_CALL, OptionTypes.AMERICAN_CALL, 4.602),
        (OptionTypes.AMERICAN_CALL, OptionTypes.AMERICAN_PUT, 8.333),
        (OptionTypes.AMERICAN_PUT, OptionTypes.AMERICAN_CALL, 2.044),
        (OptionTypes.AMERICAN_PUT, OptionTypes.AMERICAN_PUT, 1.070),
    ],
)
def test_american(opt_type1, opt_type2, expected):

    option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)
    value = option.value(value_dt, 85.0, discount_curve, dividend_curve, model, num_steps)
    assert_close(value, expected)


@pytest.mark.parametrize("opt_type2", list(AMERICAN))
@pytest.mark.parametrize("opt_type1", list(AMERICAN))
def test_american_greeks(opt_type1, opt_type2):

    option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)

    def value(s):
        return option.value(value_dt, s, discount_curve, dividend_curve, model, 1000)

    args = (value_dt, 80.0, discount_curve, dividend_curve, model)

    # The bump spans several tree nodes, so that the kinks of the tree value in
    # the stock price average out
    h = 4.0
    delta = (value(80.0 + h) - value(80.0 - h)) / (2.0 * h)
    gamma = (value(80.0 + h) - 2.0 * value(80.0) + value(80.0 - h)) / h**2

    assert np.isclose(option.delta(*args), delta, atol=0.01)
    assert np.isclose(option.gamma(*args), gamma, atol=0.003)

    # The Black-Scholes equation holds here, as exercising now is not optimal
    r = discount_curve.zero_rate_cc(expiry_dt2)
    q = dividend_curve.zero_rate_cc(expiry_dt2)
    carry = r * value(80.0) - (r - q) * 80.0 * option.delta(*args)
    carry -= 0.5 * (volatility * 80.0) ** 2 * option.gamma(*args)
    assert np.isclose(option.theta(*args), carry, atol=0.05)


########################################################################################


def test_greeks():

    stock_price = 70
    opt_type1 = OptionTypes.EUROPEAN_CALL
    opt_type2 = OptionTypes.EUROPEAN_PUT
    cmpd_option = EquityCompoundOption(expiry_dt1, opt_type1, k1, expiry_dt2, opt_type2, k2)

    delta = cmpd_option.delta(value_dt, stock_price, discount_curve, dividend_curve, model)
    vega = cmpd_option.vega(value_dt, stock_price, discount_curve, dividend_curve, model)
    theta = cmpd_option.theta(value_dt, stock_price, discount_curve, dividend_curve, model)

    assert_close(delta, -0.719)
    assert_close(vega, 0.376)
    assert_close(theta, 0.747)
