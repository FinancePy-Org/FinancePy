# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.models.black import Black
from financepy.models.black_scholes import BlackScholes
from financepy.products.fx.fx_barrier_option import FXBarrierOption
from financepy.products.fx.fx_digital_option import FXDigitalOption
from financepy.products.fx.fx_double_one_touch_option import FXDoubleOneTouchOption
from financepy.products.fx.fx_fixed_lookback_option import FXFixedLookbackOption
from financepy.products.fx.fx_float_lookback_option import FXFloatLookbackOption
from financepy.products.fx.fx_forward import FXForward
from financepy.products.fx.fx_one_touch_option import FXOneTouchOption
from financepy.products.fx.fx_power_option import FXPowerOption
from financepy.products.fx.fx_rainbow_option import FXRainbowOption
from financepy.products.fx.fx_rainbow_option import FXRainbowOptionTypes
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.utils.date import Date
from financepy.utils.global_types import BarrierTypes, DoubleBarrierTypes
from financepy.utils.global_types import OptionTypes, TouchOptionTypes

ANCHOR_DT = Date(1, 1, 2025)
VALUE_DT = Date(1, 7, 2025)
SPOT_DT = Date(3, 7, 2025)
END_DT = Date(1, 7, 2027)

DATES = [VALUE_DT, SPOT_DT, END_DT]
DOM_DFS = [0.98, 0.9798, 0.90]
FOR_DFS = [0.99, 0.9899, 0.95]


def build_curves(anchor_dt):
    """Curves with the same forward discount factors from VALUE_DT onwards."""
    if anchor_dt == VALUE_DT:
        return [
            DiscountCurve(VALUE_DT, DATES[1:], [df / dfs[0] for df in dfs[1:]])
            for dfs in (DOM_DFS, FOR_DFS)
        ]
    return [DiscountCurve(anchor_dt, DATES, dfs) for dfs in (DOM_DFS, FOR_DFS)]


def test_fx_forward_curve_starts_before_value_dt():
    forward = FXForward(END_DT, 1.05, "EURUSD", 1.0e6, "EUR", "EUR")
    value = forward.value(VALUE_DT, 1.10, *build_curves(ANCHOR_DT))

    assert forward.spot_dt == SPOT_DT

    dom_df = 0.90 / 0.98
    fair = 1.10 * (0.95 / 0.9899) / (0.90 / 0.9798)
    npv_usd = 1.0e6 * dom_df * (fair - 1.05)
    cash_fx_rate = 1.10 * (0.9798 / 0.98) / (0.9899 / 0.99)

    assert value["USD"] == pytest.approx(npv_usd)
    assert value["EUR"] == pytest.approx(npv_usd / cash_fx_rate)


@pytest.mark.parametrize(
    "opt_type, model",
    [
        (OptionTypes.EUROPEAN_CALL, BlackScholes(0.10)),
        (OptionTypes.EUROPEAN_PUT, BlackScholes(0.10)),
        (OptionTypes.EUROPEAN_CALL, Black(0.10)),
        (OptionTypes.AMERICAN_CALL, BlackScholes(0.10)),
    ],
)
def test_fx_option_does_not_depend_on_curve_start(opt_type, model):
    option = FXVanillaOption(END_DT, 1.10, "EURUSD", opt_type, 1.0e6, "EUR")

    early = option.value(VALUE_DT, 1.10, *build_curves(ANCHOR_DT), model)
    same_day = option.value(VALUE_DT, 1.10, *build_curves(VALUE_DT), model)

    assert early["v"] == pytest.approx(same_day["v"], rel=1e-9)


def test_fx_option_mc_and_parity_after_curve_start():
    curves = build_curves(ANCHOR_DT)
    model = BlackScholes(0.10)
    call = FXVanillaOption(
        END_DT, 1.10, "EURUSD", OptionTypes.EUROPEAN_CALL, 1.0e6, "EUR"
    )
    put = FXVanillaOption(
        END_DT, 1.10, "EURUSD", OptionTypes.EUROPEAN_PUT, 1.0e6, "EUR"
    )
    forward = FXForward(call.delivery_dt, 1.10, "EURUSD", 1.0e6, "EUR", "EUR")

    args = (VALUE_DT, 1.10, *curves)
    call_value = call.value(*args, model)
    put_value = put.value(*args, model)

    assert call_value["cash_dom"] - put_value["cash_dom"] == pytest.approx(
        forward.value(*args)["USD"]
    )
    mc = call.value_mc(*args, model, num_paths=200000)
    assert mc == pytest.approx(call_value["v"], rel=0.01)


CALL = OptionTypes.EUROPEAN_CALL
MODEL = BlackScholes(0.10)
EXOTICS = {
    "barrier": (
        FXBarrierOption(
            END_DT, 1.10, "EURUSD", BarrierTypes.UP_AND_OUT_CALL, 1.40, 252, "EUR"
        ),
        (MODEL,),
    ),
    "digital": (
        FXDigitalOption(END_DT, 1.10, "EURUSD", OptionTypes.DIGITAL_CALL, 1.0, "USD", 2),
        (MODEL,),
    ),
    "one touch": (
        FXOneTouchOption(END_DT, TouchOptionTypes.UP_AND_IN_CASH_AT_EXPIRY, 1.20),
        (MODEL,),
    ),
    "double one touch": (
        FXDoubleOneTouchOption(END_DT, DoubleBarrierTypes.KNOCK_IN, 0.90, 1.30),
        (MODEL,),
    ),
    "fixed lookback": (FXFixedLookbackOption(END_DT, CALL, 1.10), (0.10, 1.10)),
    "float lookback": (FXFloatLookbackOption(END_DT, CALL), (0.10, 1.10)),
    "power": (FXPowerOption(END_DT, 1.10, CALL, 1.0), (MODEL,)),
}


@pytest.mark.parametrize("name", EXOTICS)
def test_fx_exotic_does_not_depend_on_curve_start(name):
    option, args = EXOTICS[name]

    early = build_curves(ANCHOR_DT)
    same_day = build_curves(VALUE_DT)

    value = option.value(VALUE_DT, 1.10, *same_day, *args)
    assert option.value(VALUE_DT, 1.10, *early, *args) == pytest.approx(value, rel=1e-9)

    value_mc = option.value_mc(VALUE_DT, 1.10, *same_day, *args, num_paths=1000)
    value_mc = getattr(value_mc, "value", value_mc)
    early_mc = option.value_mc(VALUE_DT, 1.10, *early, *args, num_paths=1000)
    early_mc = getattr(early_mc, "value", early_mc)
    assert early_mc == pytest.approx(value_mc, rel=1e-9)


def test_fx_rainbow_does_not_depend_on_curve_start():
    option = FXRainbowOption(
        END_DT, FXRainbowOptionTypes.CALL_ON_MAXIMUM, np.array([1.10]), 2
    )
    args = (np.array([0.02, 0.03]), np.array([0.10, 0.12]), np.array([0.5, 0.5]))
    spots = np.array([1.10, 1.10])

    early = option.value(VALUE_DT, spots, build_curves(ANCHOR_DT)[0], *args)
    same_day = option.value(VALUE_DT, spots, build_curves(VALUE_DT)[0], *args)

    assert early == pytest.approx(same_day, rel=1e-9)


def test_fx_theta_leaves_the_curves_as_they_were():
    option, args = EXOTICS["one touch"]
    curves = build_curves(ANCHOR_DT)
    value = option.value(VALUE_DT, 1.10, *curves, *args)

    option.theta(VALUE_DT, 1.10, *curves, *args)

    assert [curve.anchor_dt for curve in curves] == [ANCHOR_DT, ANCHOR_DT]
    assert option.value(VALUE_DT, 1.10, *curves, *args) == value
