# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.equity_vol_surface import EquityVolSurface
from financepy.market.volatility.fx_vol_surface_plus import FXVolSurfacePlus
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.global_types import (
    FXATMMethodTypes,
    FXDeltaMethodTypes,
    OptionTypes,
    VolFuncTypes,
)

VALUE_DT = Date(10, 4, 2020)
EARLY_DT = Date(10, 4, 2019)
LATE_DT = Date(14, 4, 2020)


def build_curve(anchor_dt, rate):
    """A curve with the given rate from anchor_dt, or from VALUE_DT on if it
    starts earlier, in which case the time before VALUE_DT has another rate"""
    start_dt = max(anchor_dt, VALUE_DT)
    dts = [start_dt.add_tenor(tenor) for tenor in ("1Y", "3Y", "5Y")]
    dfs = np.exp(-rate * np.array([(dt - start_dt) / 365.0 for dt in dts]))

    if anchor_dt < VALUE_DT:
        past_df = np.exp(-0.10 * (VALUE_DT - anchor_dt) / 365.0)
        dts = [VALUE_DT] + dts
        dfs = past_df * np.concatenate([[1.0], dfs])

    return DiscountCurve(anchor_dt, dts, dfs)


def dbn_mean(dbn):
    return np.sum(dbn._x * dbn._densitydx) / dbn.sum()


@pytest.mark.parametrize("anchor_dt", [VALUE_DT, EARLY_DT])
def test_fx_surface_plus_distribution_mean_is_the_forward(anchor_dt):
    surface = FXVolSurfacePlus(
        VALUE_DT,
        1.3465,
        "EURUSD",
        "EUR",
        build_curve(anchor_dt, 0.03),
        build_curve(anchor_dt, 0.01),
        ["1Y", "2Y"],
        [18.25, 17.68],
        [0.95, 0.85],
        [-0.60, -0.56],
        [3.81, 3.21],
        [-1.36, -1.21],
        0.5,
        FXATMMethodTypes.FWD_DELTA_NEUTRAL,
        FXDeltaMethodTypes.SPOT_DELTA,
        VolFuncTypes.CLARK5,
    )

    for dbn, forward in zip(surface.implied_dbns(0.01, 12.0, 4000), surface.fwd):
        assert dbn_mean(dbn) == pytest.approx(forward, rel=1e-6)


@pytest.mark.parametrize("anchor_dt", [VALUE_DT, EARLY_DT, LATE_DT])
def test_equity_surface_forward_does_not_depend_on_curve_start(anchor_dt):
    expiry_dts = [Date(12, 4, 2021), Date(11, 4, 2022)]
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    vols = np.array([[0.24, 0.22, 0.20, 0.19, 0.185]] * len(expiry_dts))

    surface = EquityVolSurface(
        VALUE_DT,
        100.0,
        build_curve(anchor_dt, 0.05),
        build_curve(anchor_dt, 0.01),
        expiry_dts,
        strikes,
        vols,
    )
    dbns = surface.implied_dbns(0.5, 900.0, 3600)

    for i, expiry_dt in enumerate(expiry_dts):
        forward = 100.0 * np.exp(0.04 * (expiry_dt - VALUE_DT) / 365.0)
        assert surface._fwd_0_t[i] == pytest.approx(forward, rel=1e-9)
        assert dbn_mean(dbns[i]) == pytest.approx(forward, rel=1e-5)


@pytest.mark.parametrize("anchor_dt", [VALUE_DT, EARLY_DT])
@pytest.mark.parametrize("dc_type", [DayCountTypes.ACT_360, DayCountTypes.ACT_ACT_ISDA])
def test_equity_surface_forward_is_the_one_of_the_equity_options(anchor_dt, dc_type):
    expiry_dt = Date(11, 4, 2022)
    curves = [FlatDiscountCurve(anchor_dt, rate, curve_dc_type=dc_type) for rate in (0.20, 0.01)]
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    vols = np.array([[0.24, 0.22, 0.20, 0.19, 0.185]])

    surface = EquityVolSurface(VALUE_DT, 100.0, *curves, [expiry_dt], strikes, vols)

    def value(opt_type, strike):
        option = EquityVanillaOption(expiry_dt, strike, opt_type)
        return option.value(VALUE_DT, 100.0, *curves, BlackScholes(0.20))

    # put-call parity: call - put = df * (forward - strike)
    parity = [
        value(OptionTypes.EUROPEAN_CALL, k) - value(OptionTypes.EUROPEAN_PUT, k)
        for k in (100.0, 120.0)
    ]
    df = (parity[0] - parity[1]) / 20.0
    forward = 100.0 + parity[0] / df

    assert surface._fwd_0_t[0] == pytest.approx(forward, rel=1e-6)
