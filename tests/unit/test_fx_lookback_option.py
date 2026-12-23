# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest

from financepy.utils.date import Date
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.fx.fx_fixed_lookback_option import (
    FXFixedLookbackOption,
)
from financepy.products.fx.fx_float_lookback_option import (
    FXFloatLookbackOption,
)
from financepy.utils.global_types import OptionTypes


value_dt = Date(1, 1, 2015)
expiry_dt = Date(1, 1, 2016)
stock_price = 100.0
volatility = 0.3
num_paths = 10000
stock_price_range = range(90, 110, 5)
num_steps_per_year = 252

domestic_rate = 0.05
domestic_curve = FlatDiscountCurve(value_dt, domestic_rate)

foreign_rate = 0.02
foreign_curve = FlatDiscountCurve(value_dt, foreign_rate)

########################################################################################


def test_european_call():

    opt_type = OptionTypes.EUROPEAN_CALL
    option = FXFloatLookbackOption(expiry_dt, opt_type)
    stock_min = stock_price - 10
    value = option.value(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_min,
    )

    value_mc = option.value_mc(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_min,
        num_paths,
        num_steps_per_year,
    )

    assert round(value, 4) == 23.7455
    assert round(value_mc, 4) == 23.2553

    k = 100.0
    option = FXFixedLookbackOption(expiry_dt, opt_type, k)
    stock_min = stock_price
    value = option.value(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_min,
    )

    value_mc = option.value_mc(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_min,
        num_paths,
        num_steps_per_year,
    )

    assert round(value, 4) == 26.8608
    assert round(value_mc, 4) == 25.7191

########################################################################################


def test_european_put():

    opt_type = OptionTypes.EUROPEAN_PUT
    option = FXFloatLookbackOption(expiry_dt, opt_type)
    stock_max = stock_price + 10
    value = option.value(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_max,
    )

    value_mc = option.value_mc(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_max,
        num_paths,
        num_steps_per_year,
    )

    assert round(value, 4) == 25.2429
    assert round(value_mc, 4) == 24.3641

    k = 105.0
    option = FXFixedLookbackOption(expiry_dt, opt_type, k)
    stock_min = stock_price - 10.0
    value = option.value(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_min,
    )

    value_mc = option.value_mc(
        value_dt,
        stock_price,
        domestic_curve,
        foreign_curve,
        volatility,
        stock_min,
        num_paths,
        num_steps_per_year,
    )

    assert round(value, 4) == 25.6047
    assert round(value_mc, 4) == 25.0960


########################################################################################


@pytest.mark.parametrize("opt_type, stock_min_max", [
    (OptionTypes.EUROPEAN_CALL, 90.0),
    (OptionTypes.EUROPEAN_PUT, 110.0),
])
def test_float_lookback_greeks_match_central_differences(opt_type, stock_min_max):
    """The greeks inherited from FXOption could not pass stock_min_max on to
    value(), so every one of them raised a TypeError."""

    option = FXFloatLookbackOption(expiry_dt, opt_type)

    def value(s=stock_price, vol=volatility, rate=domestic_rate, dt=value_dt):
        return option.value(dt, s, FlatDiscountCurve(dt, rate),
                            FlatDiscountCurve(dt, foreign_rate), vol, stock_min_max)

    def greek(name):
        return getattr(option, name)(value_dt, stock_price, domestic_curve, foreign_curve,
                                     volatility, stock_min_max=stock_min_max)

    h = 0.05
    delta = (value(s=stock_price + h) - value(s=stock_price - h)) / (2.0 * h)
    gamma = (value(s=stock_price + h) - 2.0 * value() + value(s=stock_price - h)) / h**2
    rho = (value(rate=domestic_rate + 1e-4) - value(rate=domestic_rate - 1e-4)) / 2e-4

    # Vega is the change in value for a one point rise in volatility and theta is
    # the change over one day, annualised
    vega = value(vol=volatility + 0.01) - value()
    theta = (value(dt=value_dt.add_days(1)) - value()) * 365.0

    assert greek("delta") == pytest.approx(delta, abs=1e-5)
    assert greek("gamma") == pytest.approx(gamma, abs=1e-5)
    assert greek("rho") == pytest.approx(rho, rel=1e-3)
    assert greek("vega") == pytest.approx(vega, rel=1e-10)
    assert greek("theta") == pytest.approx(theta, rel=1e-3)
