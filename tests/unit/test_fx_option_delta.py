# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""Delta and gamma that FX options inherit from FXOption, checked against a
closed form and against the same contract on a rescaled FX rate."""

from math import exp, log, pi, sqrt

import pytest
from scipy.stats import norm

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.fx.fx_barrier_option import FXBarrierOption
from financepy.products.fx.fx_double_one_touch_option import FXDoubleOneTouchOption
from financepy.products.fx.fx_one_touch_option import FXOneTouchOption
from financepy.utils.date import Date
from financepy.utils.fx_conventions import fx_spot_date
from financepy.utils.global_types import (
    BarrierTypes,
    DoubleBarrierTypes,
    TouchOptionTypes,
)
from financepy.utils.helpers import option_years

VALUE_DT = Date(1, 1, 2025)
DOMESTIC_CURVE = FlatDiscountCurve(VALUE_DT, 0.04)
FOREIGN_CURVE = FlatDiscountCurve(VALUE_DT, 0.01)
VOLATILITY = 0.10
MODEL = BlackScholes(VOLATILITY)

########################################################################################


@pytest.mark.parametrize("currency_pair, spot", [("EURUSD", 1.10), ("USDJPY", 150.0)])
@pytest.mark.parametrize("months", [1, 3, 12])
def test_knock_in_plus_knock_out_has_the_vanilla_delta_and_gamma(
    currency_pair, spot, months
):
    """A knock-in and a knock-out call with the same barrier add up to a vanilla
    call, whose delta and gamma have a closed form."""

    expiry_dt = VALUE_DT.add_months(months)
    strike = spot
    barrier = 0.95 * spot

    delta = 0.0
    gamma = 0.0

    for barrier_type in (
        BarrierTypes.DOWN_AND_IN_CALL,
        BarrierTypes.DOWN_AND_OUT_CALL,
    ):

        ccy = currency_pair[:3]

        option = FXBarrierOption(
            expiry_dt, strike, currency_pair, barrier_type, barrier, 252, ccy)
        
        delta += option.delta(VALUE_DT, spot, DOMESTIC_CURVE, FOREIGN_CURVE, MODEL)
        gamma += option.gamma(VALUE_DT, spot, DOMESTIC_CURVE, FOREIGN_CURVE, MODEL)

    # The option is delivered on the FX spot date of the expiry date, and the spot
    # rate is for delivery on the FX spot date of the value date
    spot_dt = fx_spot_date(currency_pair, VALUE_DT)
    delivery_dt = fx_spot_date(currency_pair, expiry_dt)

    domestic_growth = DOMESTIC_CURVE.df(spot_dt) / DOMESTIC_CURVE.df(delivery_dt)
    foreign_growth = FOREIGN_CURVE.df(spot_dt) / FOREIGN_CURVE.df(delivery_dt)
    forward = spot * domestic_growth / foreign_growth
    discounted_forward_over_spot = DOMESTIC_CURVE.df(delivery_dt) * forward / spot

    t_exp = option_years(VALUE_DT, expiry_dt)
    std_dev = VOLATILITY * sqrt(t_exp)
    d1 = log(forward / strike) / std_dev + 0.5 * std_dev

    exact_delta = discounted_forward_over_spot * norm.cdf(d1)
    density = exp(-0.5 * d1**2) / sqrt(2.0 * pi)
    exact_gamma = discounted_forward_over_spot * density / (spot * std_dev)

    assert delta == pytest.approx(exact_delta, abs=1e-6)
    assert gamma == pytest.approx(exact_gamma, rel=1e-5)


########################################################################################


def touch_option(name, spot):
    """A touch option whose barriers are fixed fractions of the spot FX rate."""

    expiry_dt = VALUE_DT.add_months(3)

    if name == "one_touch":
        option = FXOneTouchOption(
            expiry_dt, TouchOptionTypes.UP_AND_IN_CASH_AT_HIT, 1.03 * spot
        )
    else:
        option = FXDoubleOneTouchOption(
            expiry_dt, DoubleBarrierTypes.KNOCK_IN, 0.96 * spot, 1.04 * spot
        )

    return option


########################################################################################


@pytest.mark.parametrize("name", ["one_touch", "double_one_touch"])
@pytest.mark.parametrize("spot", [150.0, 1.10, 1.0 / 150.0, 1.0 / 1400.0])
def test_delta_and_gamma_do_not_depend_on_the_quotation(name, spot):
    """The payment is fixed and the barriers are proportional to the spot, so the
    value depends on the spot only through its ratio to the barriers. Spot times
    delta and spot squared times gamma are then the same for every quotation."""

    args = (DOMESTIC_CURVE, FOREIGN_CURVE, MODEL)

    unit_option = touch_option(name, 1.0)
    unit_delta = unit_option.delta(VALUE_DT, 1.0, *args)
    unit_gamma = unit_option.gamma(VALUE_DT, 1.0, *args)

    option = touch_option(name, spot)
    delta = option.delta(VALUE_DT, spot, *args)
    gamma = option.gamma(VALUE_DT, spot, *args)

    assert spot * delta == pytest.approx(unit_delta, rel=1e-6)
    assert spot**2 * gamma == pytest.approx(unit_gamma, rel=1e-5)
