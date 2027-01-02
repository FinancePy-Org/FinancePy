# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.equity_vol_curve import EquityVolCurve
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
from financepy.products.fx.fx_variance_swap import FinFXVarianceSwap
from financepy.utils.date import Date
from financepy.utils.error import FinError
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


@pytest.mark.parametrize("opt_type", list(TouchOptionTypes))
def test_fx_one_touch_does_not_depend_on_curve_start(opt_type):
    barrier = 1.0 if "DOWN" in opt_type.name else 1.2
    option = FXOneTouchOption(END_DT, opt_type, barrier)
    early = (VALUE_DT, 1.10, *build_curves(ANCHOR_DT), BlackScholes(0.10))
    same_day = (VALUE_DT, 1.10, *build_curves(VALUE_DT), BlackScholes(0.10))

    assert option.value(*early) == pytest.approx(option.value(*same_day), rel=1e-9)
    assert option.value_mc(*early, num_paths=100) == pytest.approx(
        option.value_mc(*same_day, num_paths=100), rel=1e-9
    )


@pytest.mark.parametrize("opt_type", list(DoubleBarrierTypes))
def test_fx_double_one_touch_does_not_depend_on_curve_start(opt_type):
    option = FXDoubleOneTouchOption(END_DT, opt_type, 0.95, 1.25)
    early = (VALUE_DT, 1.10, *build_curves(ANCHOR_DT), BlackScholes(0.10))
    same_day = (VALUE_DT, 1.10, *build_curves(VALUE_DT), BlackScholes(0.10))

    assert option.value(*early) == pytest.approx(option.value(*same_day), rel=1e-9)
    for method in (option.value_mc, option.value_mc_slow, option.value_mc_bb_slow):
        assert method(*early, num_paths=100) == pytest.approx(
            method(*same_day, num_paths=100), rel=1e-9
        )


@pytest.mark.parametrize(
    "option, spot_min_max",
    [
        (FXFixedLookbackOption(END_DT, OptionTypes.EUROPEAN_CALL, 1.10), 1.15),
        (FXFixedLookbackOption(END_DT, OptionTypes.EUROPEAN_PUT, 1.10), 1.05),
        (FXFloatLookbackOption(END_DT, OptionTypes.EUROPEAN_CALL), 1.05),
        (FXFloatLookbackOption(END_DT, OptionTypes.EUROPEAN_PUT), 1.15),
    ],
)
def test_fx_lookback_does_not_depend_on_curve_start(option, spot_min_max):
    early = (VALUE_DT, 1.10, *build_curves(ANCHOR_DT), 0.10, spot_min_max)
    same_day = (VALUE_DT, 1.10, *build_curves(VALUE_DT), 0.10, spot_min_max)

    assert option.value(*early) == pytest.approx(option.value(*same_day), rel=1e-9)
    assert option.value_mc(*early, num_paths=100) == pytest.approx(
        option.value_mc(*same_day, num_paths=100), rel=1e-9
    )


MODEL = BlackScholes(0.10)
BARRIER = FXBarrierOption(
    END_DT, 1.10, "EURUSD", BarrierTypes.UP_AND_OUT_CALL, 1.40, 252, "EUR"
)
DIGITAL = FXDigitalOption(END_DT, 1.10, "EURUSD", OptionTypes.DIGITAL_CALL, 1.0, "USD", 2)
POWER = FXPowerOption(END_DT, 1.15, OptionTypes.EUROPEAN_CALL, 2.0)


@pytest.mark.parametrize("option", [BARRIER, DIGITAL, POWER])
def test_fx_exotic_does_not_depend_on_curve_start(option):
    early = (VALUE_DT, 1.10, *build_curves(ANCHOR_DT), MODEL)
    same_day = (VALUE_DT, 1.10, *build_curves(VALUE_DT), MODEL)

    assert option.value(*early) == pytest.approx(option.value(*same_day), rel=1e-9)

    early_mc = option.value_mc(*early, num_paths=1000)
    same_day_mc = option.value_mc(*same_day, num_paths=1000)
    early_mc = getattr(early_mc, "value", early_mc)
    same_day_mc = getattr(same_day_mc, "value", same_day_mc)
    assert early_mc == pytest.approx(same_day_mc, rel=1e-9)


def test_fx_power_delta_and_intrinsic_after_curve_start():
    early = (VALUE_DT, 1.10, *build_curves(ANCHOR_DT))
    same_day = (VALUE_DT, 1.10, *build_curves(VALUE_DT))

    dom_df = 0.90 / 0.98
    for_df = 0.95 / 0.99
    intrinsic = dom_df * ((1.10 * for_df / dom_df) ** 2 - 1.15)
    assert POWER.intrinsic(*early) == pytest.approx(intrinsic, rel=1e-9)
    assert POWER.intrinsic(*same_day) == pytest.approx(intrinsic, rel=1e-9)

    delta = POWER.delta(*same_day, MODEL)
    assert POWER.delta(*early, MODEL) == pytest.approx(delta, rel=1e-9)


def test_fx_rainbow_does_not_depend_on_curve_start():
    option = FXRainbowOption(
        END_DT, FXRainbowOptionTypes.CALL_ON_MAXIMUM, np.array([1.10]), 2
    )
    spots = np.array([1.10, 1.10])
    args = (np.array([0.02, 0.03]), np.array([0.10, 0.12]), np.array([0.5, 0.5]))
    early = build_curves(ANCHOR_DT)[0]
    same_day = build_curves(VALUE_DT)[0]

    value = option.value(VALUE_DT, spots, same_day, *args)
    assert option.value(VALUE_DT, spots, early, *args) == pytest.approx(value, rel=1e-9)

    value_mc = option.value_mc(VALUE_DT, END_DT, spots, same_day, *args, num_paths=1000)
    early_mc = option.value_mc(VALUE_DT, END_DT, spots, early, *args, num_paths=1000)
    assert early_mc == pytest.approx(value_mc, rel=1e-9)


def test_fx_variance_swap_does_not_depend_on_curve_start():
    swap = FinFXVarianceSwap(VALUE_DT, END_DT, 0.01)
    strikes = np.linspace(0.3, 2.5, 221)
    vols = np.full(len(strikes), 0.10)
    vol_curve = EquityVolCurve(strikes, vols, 1.10, 2.0, 0.04, 0.02)

    fair_strikes = []
    values = []
    for anchor_dt in (ANCHOR_DT, VALUE_DT):
        dom_curve, for_curve = build_curves(anchor_dt)
        fair_strikes.append(
            swap.fair_strike(
                VALUE_DT, 1.10, for_curve, vol_curve, 100, 100, 0.01, dom_curve
            )
        )
        values.append(swap.value(VALUE_DT, 0.0, 0.02, dom_curve))

    assert fair_strikes[0] == pytest.approx(fair_strikes[1], rel=1e-9)
    assert fair_strikes[0] == pytest.approx(0.01, rel=0.01)
    assert values[0] == pytest.approx(values[1], rel=1e-9)
    assert values[0] == pytest.approx(0.01 * swap.notional * 0.90 / 0.98, rel=1e-9)


def test_fx_theta_with_different_curve_starts():
    option = FXOneTouchOption(END_DT, TouchOptionTypes.UP_AND_IN_CASH_AT_EXPIRY, 1.20)
    dom_curve = FlatDiscountCurve(ANCHOR_DT, 0.04)
    for_curve = FlatDiscountCurve(Date(1, 4, 2025), 0.02)
    same_day = (FlatDiscountCurve(VALUE_DT, 0.04), FlatDiscountCurve(VALUE_DT, 0.02))

    theta = option.theta(VALUE_DT, 1.10, dom_curve, for_curve, MODEL)

    assert theta == pytest.approx(option.theta(VALUE_DT, 1.10, *same_day, MODEL), rel=1e-6)
    assert dom_curve.anchor_dt == ANCHOR_DT
    assert for_curve.anchor_dt == Date(1, 4, 2025)


def test_fx_theta_restores_the_curves_after_an_exception():
    # The option expires on the valuation date, so the value one day later raises
    option = FXOneTouchOption(VALUE_DT, TouchOptionTypes.UP_AND_IN_CASH_AT_EXPIRY, 1.20)
    dom_curve = FlatDiscountCurve(ANCHOR_DT, 0.04)
    for_curve = FlatDiscountCurve(Date(1, 4, 2025), 0.02)

    option.value(VALUE_DT, 1.10, dom_curve, for_curve, MODEL)
    with pytest.raises(FinError):
        option.theta(VALUE_DT, 1.10, dom_curve, for_curve, MODEL)

    assert dom_curve.anchor_dt == ANCHOR_DT
    assert for_curve.anchor_dt == Date(1, 4, 2025)
