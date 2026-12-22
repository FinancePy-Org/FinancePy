# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import math

import numba
import numpy as np
import pytest

from financepy.utils.global_types import OptionTypes
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.utils.date import Date

expiry_date = Date(1, 7, 2015)
call_option = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL)
call_optionormcdf_vector = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL)
put_option = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_PUT)

value_date = Date(1, 1, 2015)
stock_price = 100
volatility = 0.30
interest_rate = 0.05
dividend_yield = 0.01
model = BlackScholes(volatility)
discount_curve = FlatDiscountCurve(value_date, interest_rate)
dividend_curve = FlatDiscountCurve(value_date, dividend_yield)

########################################################################################


def test_call_option():

    v = call_option.value(value_date, stock_price, discount_curve, dividend_curve, model)
    vector_values = call_optionormcdf_vector.value(value_date, stock_price, discount_curve, dividend_curve, model)
    assert np.allclose(vector_values, [v] * 3)
    assert v.round(4) == 9.3021


########################################################################################


# def test_call_option_vector_of_distinct_expiries_matches_scalar_valuations():
#     expiry_dates = [Date(1, 7, 2015), Date(1, 1, 2016), Date(1, 1, 2017)]
#     vector_option = EquityVanillaOption(expiry_dates, 100.0, OptionTypes.EUROPEAN_CALL)

#     vector_values = vector_option.value(value_date, stock_price, discount_curve, dividend_curve, model)
#     scalar_values = np.array(
#         [
#             EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL).value(
#                 value_date, stock_price, discount_curve, dividend_curve, model
#             )
#             for expiry_date in expiry_dates
#         ]
#     )

#     assert np.allclose(vector_values, scalar_values)


########################################################################################


def test_greeks():

    delta = call_option.delta(value_date, stock_price, discount_curve, dividend_curve, model)

    vega = call_option.vega(value_date, stock_price, discount_curve, dividend_curve, model)

    theta = call_option.theta(value_date, stock_price, discount_curve, dividend_curve, model)

    rho = call_option.rho(value_date, stock_price, discount_curve, dividend_curve, model)

    assert [round(x, 4) for x in (delta, vega, theta, rho)] == [
        0.5762,
        27.4034,
        -10.1289,
        23.9608,
    ]


########################################################################################


def test_put_option():

    v = put_option.value(value_date, stock_price, discount_curve, dividend_curve, model)
    assert v.round(4) == 7.3478


########################################################################################


def closed_form_vanna(s, k, t, r, q, v):
    # Black-Scholes vanna = d(vega)/d(spot) = -exp(-q t) n(d1) d2 / v
    d1 = (math.log(s / k) + (r - q + 0.5 * v * v) * t) / (v * math.sqrt(t))
    d2 = d1 - v * math.sqrt(t)
    n_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return -math.exp(-q * t) * n_d1 * d2 / v


def fd_vanna(option, s):
    # d(delta)/d(vol) by central difference of the library's own delta
    h = 1e-4
    up = option.delta(value_date, s, discount_curve, dividend_curve, BlackScholes(volatility + h))
    dn = option.delta(value_date, s, discount_curve, dividend_curve, BlackScholes(volatility - h))
    return (up - dn) / (2 * h)


def test_vanna():

    t = (expiry_date - value_date) / 365.0

    # OTM / ATM / ITM: vanna is positive below the strike and negative above it
    for s, expected in ((80, 0.9791), (100, 0.0152), (110, -0.4705)):

        call = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL)
        put = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_PUT)

        v_call = float(call.vanna(value_date, s, discount_curve, dividend_curve, model))
        v_put = float(put.vanna(value_date, s, discount_curve, dividend_curve, model))

        ref = closed_form_vanna(s, 100.0, t, interest_rate, dividend_yield, volatility)

        assert round(v_call, 4) == expected
        assert abs(v_call - ref) < 1e-6
        assert abs(v_call - fd_vanna(call, s)) < 1e-3
        assert abs(v_call - v_put) < 1e-9  # vanna does not depend on option type


test_call_option()


########################################################################################


def test_monte_carlo_variants_agree_with_analytic():
    """Every Monte Carlo implementation prices the same call within sampling error
    of the closed form. The numpy, numba and parallel wrappers used to pass the
    option type in the position of the interest rate and returned NaN."""
    analytic = call_option.value(
        value_date, stock_price, discount_curve, dividend_curve, model
    )
    variants = {
        "value_mc": 200_000,
        "value_mc_numpy_only": 200_000,
        "value_mc_numba_only": 200_000,
        "value_mc_numpy_numba": 200_000,
        "value_mc_numba_parallel": 200_000,
        "value_mc_nonumba_nonumpy": 20_000,
    }
    for name, num_paths in variants.items():
        mc_result = getattr(call_option, name)(
            value_date, stock_price, discount_curve, dividend_curve,
            model, num_paths=num_paths, seed=4242, use_sobol=False)
        assert math.isfinite(mc_result.value), name
        assert abs(mc_result.value - analytic) < 0.20, (name, mc_result.value, analytic)


########################################################################################


def test_monte_carlo_parallel_is_reproducible():
    """The parallel Monte Carlo must depend on the seed only. The worker threads
    used to draw from their own unseeded streams, so every call gave a new price."""

    def price(seed):
        mc_result = call_option.value_mc_numba_parallel(
            value_date, stock_price, discount_curve, dividend_curve,
            model, num_paths=50_000, seed=seed)
        return mc_result.value

    expected = price(4242)
    assert [price(4242) for _ in range(5)] == pytest.approx([expected] * 5, rel=1e-12)
    assert price(4243) != pytest.approx(expected, rel=1e-6)

    num_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        assert price(4242) == pytest.approx(expected, rel=1e-12)
    finally:
        numba.set_num_threads(num_threads)


########################################################################################


def test_greeks_and_monte_carlo_scale_with_num_options():
    """value() scales with num_options, so the position greeks and the Monte
    Carlo value must scale with it too (delta times a bump must give the change
    in value)."""
    num_options = 100.0
    unit = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL)
    position = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL, num_options)
    args = (value_date, stock_price, discount_curve, dividend_curve, model)

    for greek in ("delta", "gamma", "vega", "theta", "rho", "vanna"):
        expected = num_options * getattr(unit, greek)(*args)
        assert getattr(position, greek)(*args) == pytest.approx(expected), greek

    bump = 0.01
    bumped = (value_date, stock_price + bump, discount_curve, dividend_curve, model)
    down = (value_date, stock_price - bump, discount_curve, dividend_curve, model)
    fd_delta = (position.value(*bumped) - position.value(*down)) / (2.0 * bump)
    assert position.delta(*args) == pytest.approx(fd_delta, rel=1e-4)

    mc_unit = unit.value_mc(*args, num_paths=10_000, seed=4242)
    mc_position = position.value_mc(*args, num_paths=10_000, seed=4242)
    assert mc_position.value == pytest.approx(num_options * mc_unit.value)
    assert mc_position.std_err == pytest.approx(num_options * mc_unit.std_err)


########################################################################################


def test_implied_volatility_round_trip_with_num_options():
    """value() scales with num_options, so implied_volatility() must take the
    position price and return the model volatility."""
    position = EquityVanillaOption(expiry_date, 100.0, OptionTypes.EUROPEAN_CALL, 10.0)
    price = position.value(value_date, stock_price, discount_curve, dividend_curve, model)
    sigma = position.implied_volatility(value_date, stock_price, discount_curve, dividend_curve, price)
    assert sigma == pytest.approx(volatility)
