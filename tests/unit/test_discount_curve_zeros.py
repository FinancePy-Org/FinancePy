# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.zero_rates_discount_curve import ZeroRatesDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes

########################################################################################


def test_fin_discount_curve_zeros():

    start_dt = Date(1, 1, 2018)
    times = np.linspace(1.0, 10.0, 10)
    dates = start_dt.add_years(times)
    zero_rates = np.linspace(5.0, 6.0, 10) / 100
    freq_type = FrequencyTypes.ANNUAL

    time_dc_type = DayCountTypes.ACT_ACT_ISDA

    interp_type = InterpTypes.FLAT_FWD_RATES

    curve = ZeroRatesDiscountCurve(
        start_dt,
        dates,
        zero_rates,
        freq_type,
        time_dc_type,
        interp_type,
    )

    date = start_dt.add_years(0)
    df = curve.df(date)
    assert round(df, 4) == 1.000

    date = start_dt.add_years(2.5)
    df = curve.df(date)
    assert round(df, 4) == 0.8816

    date = start_dt.add_years(5)
    df = curve.df(date)
    assert round(df, 4) == 0.7672

    date = start_dt.add_years(7.5)
    df = curve.df(date)
    assert round(df, 4) == 0.6588

    date = start_dt.add_years(10)
    df = curve.df(date)
    assert round(df, 4) == 0.5584


########################################################################################


def test_zero_curve_starting_at_anchor_preserves_first_knot_on_bump_and_repr():
    """When zero_dts[0] == anchor_dt, bump_parallel must bump all supplied knots
    instead of slicing [1:] and dropping the first zero rate, and __repr__ must
    display every supplied knot without nan."""

    anchor_dt = Date(1, 1, 2025)
    zero_dts = [anchor_dt, anchor_dt.add_years(1.0), anchor_dt.add_years(2.0), anchor_dt.add_years(5.0)]
    zero_rates = [0.02, 0.04, 0.05, 0.06]
    bump = 0.0001

    curve = ZeroRatesDiscountCurve(
        anchor_dt,
        zero_dts,
        zero_rates,
        freq_type=FrequencyTypes.ANNUAL,
        curve_dc_type=DayCountTypes.ACT_365F,
        interp_type=InterpTypes.LINEAR_DISCOUNT,
    )

    assert curve.df_t(0.0) == 1.0

    bumped = curve.bump_parallel(bump)

    # Every supplied knot (including the anchor_dt knot) must be preserved and bumped
    assert len(bumped._zero_dts) == len(zero_dts)
    assert bumped._zero_dts == zero_dts
    assert np.allclose(bumped._zero_rates, np.asarray(zero_rates) + bump, atol=1e-15)

    # Bumped curve repr must include the last knot (0.0601) and never print nan
    rep = repr(bumped)
    assert "nan" not in rep.lower()
    assert "0.06010000" in rep

    # Single-knot curve at anchor_dt must also support bump_parallel without raising
    single = ZeroRatesDiscountCurve(anchor_dt, [anchor_dt], [0.03], FrequencyTypes.CONTINUOUS)
    single_bumped = single.bump_parallel(bump)
    assert single_bumped._zero_dts == [anchor_dt]
    assert single_bumped._zero_rates[0] == pytest.approx(0.03 + bump, abs=1e-15)

