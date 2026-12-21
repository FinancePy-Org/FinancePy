# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from math import exp

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.rates.swap_float_leg import SwapFloatLeg
from financepy.products.rates.swap_fixed_leg import SwapFixedLeg
from financepy.utils.date import Date
from financepy.utils.calendar import CalendarTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes
from financepy.utils.calendar import DateGenRuleTypes
from financepy.utils.calendar import BusDayAdjustTypes
from financepy.utils.global_types import SwapTypes
from financepy.utils.global_vars import ONE_MILLION

########################################################################################


def test_fin_fixed_ibor_swap_leg():

    effective_dt = Date(28, 10, 2020)
    maturity_dt = Date(28, 10, 2025)

    coupon = -0.44970 / 100.0
    freq_type = FrequencyTypes.ANNUAL
    dc_type = DayCountTypes.THIRTY_360_BOND
    notional = 10.0 * ONE_MILLION
    leg_pay_rec_type = SwapTypes.PAY
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 0
    principal = 0.0

    swap_fixed_leg = SwapFixedLeg(
        effective_dt,
        maturity_dt,
        leg_pay_rec_type,
        coupon,
        freq_type,
        dc_type,
        notional,
        principal,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    libor_curve = FlatDiscountCurve(effective_dt, 0.05)

    v = swap_fixed_leg.value(effective_dt, libor_curve)
    assert round(v, 0) == 194004.0


########################################################################################


def test_fin_fixed_ois_swap_leg():

    effective_dt = Date(28, 10, 2020)
    maturity_dt = Date(28, 10, 2025)

    coupon = -0.515039 / 100.0
    freq_type = FrequencyTypes.ANNUAL
    dc_type = DayCountTypes.ACT_360
    notional = 10.0 * ONE_MILLION
    leg_pay_rec_type = SwapTypes.PAY
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 1
    principal = 0.0

    swap_fixed_leg = SwapFixedLeg(
        effective_dt,
        maturity_dt,
        leg_pay_rec_type,
        coupon,
        freq_type,
        dc_type,
        notional,
        principal,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    libor_curve = FlatDiscountCurve(effective_dt, 0.05)

    v = swap_fixed_leg.value(effective_dt, libor_curve)
    assert round(v, 0) == 225351.0


########################################################################################


def test_fin_float_ibor_leg():

    effective_dt = Date(28, 10, 2020)
    maturity_dt = Date(28, 10, 2025)

    spread = 0.0
    freq_type = FrequencyTypes.ANNUAL
    dc_type = DayCountTypes.THIRTY_360_BOND
    notional = 10.0 * ONE_MILLION
    leg_pay_rec_type = SwapTypes.PAY
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 0
    principal = 0.0

    swap_float_leg = SwapFloatLeg(
        effective_dt,
        maturity_dt,
        leg_pay_rec_type,
        spread,
        freq_type,
        dc_type,
        notional,
        principal,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    libor_curve = FlatDiscountCurve(effective_dt, 0.05)

    first_fixing = 0.03

    v = swap_float_leg.value(effective_dt, libor_curve, libor_curve, first_fixing)
    assert round(v, 0) == -2010722.0


########################################################################################


def test_fin_float_ois_leg():

    effective_dt = Date(28, 10, 2020)
    maturity_dt = Date(28, 10, 2025)

    spread = 0.0
    freq_type = FrequencyTypes.ANNUAL
    dc_type = DayCountTypes.ACT_360
    notional = 10.0 * ONE_MILLION
    leg_pay_rec_type = SwapTypes.PAY
    calendar_type = CalendarTypes.TARGET
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    payment_lag = 1
    principal = 0.0

    swap_float_leg = SwapFloatLeg(
        effective_dt,
        maturity_dt,
        leg_pay_rec_type,
        spread,
        freq_type,
        dc_type,
        notional,
        principal,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    libor_curve = FlatDiscountCurve(effective_dt, 0.05)

    first_fixing = 0.03

    v = swap_float_leg.value(effective_dt, libor_curve, libor_curve, first_fixing)
    assert round(v, 0) == -2014282.0


########################################################################################


def test_fin_seasoned_legs_with_principal():

    effective_dt = Date(28, 10, 2020)
    maturity_dt = Date(28, 10, 2025)
    value_dt = Date(15, 3, 2024)

    coupon = 0.04
    spread = 0.0
    dc_type = DayCountTypes.THIRTY_E_360
    notional = 10.0 * ONE_MILLION
    calendar_type = CalendarTypes.WEEKEND
    bus_day_adjust_type = BusDayAdjustTypes.NONE
    payment_lag = 0
    principal = 1.0

    swap_fixed_leg = SwapFixedLeg(
        effective_dt,
        maturity_dt,
        SwapTypes.PAY,
        coupon,
        FrequencyTypes.ANNUAL,
        dc_type,
        notional,
        principal,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
    )

    swap_float_leg = SwapFloatLeg(
        effective_dt,
        maturity_dt,
        SwapTypes.RECEIVE,
        spread,
        FrequencyTypes.QUARTERLY,
        dc_type,
        notional,
        principal,
        payment_lag,
        calendar_type,
        bus_day_adjust_type,
    )

    libor_curve = FlatDiscountCurve(effective_dt, 0.05)
    df_value = libor_curve.df(value_dt)

    # Two annual coupons and the principal are left on the fixed leg
    df_1 = libor_curve.df(Date(28, 10, 2024)) / df_value
    df_2 = libor_curve.df(Date(28, 10, 2025)) / df_value

    v = swap_fixed_leg.value(value_dt, libor_curve)
    assert v == pytest.approx(-notional * (coupon * df_1 + (1.0 + coupon) * df_2), rel=1e-12)

    # The same curve gives the index and the discounting, so the later coupons
    # and the principal are worth the notional on the next payment date. That
    # date also pays the coupon which fixed for the quarter to 28 Apr 2024.
    first_fixing = 0.03
    df_next = libor_curve.df(Date(28, 4, 2024)) / df_value

    v = swap_float_leg.value(value_dt, libor_curve, libor_curve, first_fixing)
    assert v == pytest.approx(notional * (1.0 + first_fixing * 0.25) * df_next, rel=1e-12)

    # On a payment date that payment has settled and no fixing is needed, so
    # the floating leg is worth its notional
    value_dt = Date(28, 10, 2024)
    libor_curve = FlatDiscountCurve(value_dt, 0.05)

    v = swap_float_leg.value(value_dt, libor_curve, libor_curve)
    assert v == pytest.approx(notional, rel=1e-12)


########################################################################################


@pytest.mark.parametrize("leg_class", [SwapFixedLeg, SwapFloatLeg])
@pytest.mark.parametrize("leg_type", [SwapTypes.PAY, SwapTypes.RECEIVE])
@pytest.mark.parametrize("principal", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("include_principal", [None, True, False])
def test_cashflow_report_includes_outstanding_principal(
    leg_class, leg_type, principal, include_principal
):
    """The flag gates final principal in both PV and cash, preserving legacy calls."""
    effective_dt = Date(2, 1, 2025)
    maturity_dt = Date(2, 1, 2026)
    options = (
        {} if include_principal is None else {"include_principal": include_principal}
    )
    leg = leg_class(
        effective_dt, maturity_dt, leg_type, 0.04, FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.THIRTY_E_360, ONE_MILLION, principal, 2,
        **options,
    )
    payment_dates = [Date(4, 7, 2025), Date(6, 1, 2026)]
    discount_curve = FlatDiscountCurve(effective_dt, 0.05)
    index_curve = FlatDiscountCurve(effective_dt, 0.0)
    is_float = leg_class is SwapFloatLeg
    if is_float:
        leg.notional_array = [ONE_MILLION, 600_000.0]

    sign = -1 if leg_type == SwapTypes.PAY else 1
    final_notional = 600_000.0 if is_float else ONE_MILLION

    # Revalue before maturity, while the lagged redemption is outstanding,
    # on the final payment date, and back at inception on the same leg.
    for value_dt in (effective_dt, maturity_dt, payment_dates[-1], effective_dt):
        if is_float:
            args = (value_dt, discount_curve, index_curve, 0.03)
            if value_dt == effective_dt:
                coupons = [35_000.0, 12_000.0]
            elif value_dt == maturity_dt:
                coupons = [0.0, 21_000.0]
            else:
                coupons = [0.0, 0.0]
        else:
            args = (value_dt, discount_curve)
            coupons = [20_000.0, 20_000.0]

        cash = [sign * coupon for coupon in coupons]
        if include_principal is not False and value_dt < payment_dates[-1]:
            cash[-1] += sign * principal * final_notional
        dfs = [
            exp(-0.05 * (date - value_dt) / 365.0) if date > value_dt else 0.0
            for date in payment_dates
        ]
        expected_pvs = [payment * df for payment, df in zip(cash, dfs)]

        scalar_pv = leg.value(*args)
        pv, report = leg.value(*args, pv_only=False)
        assert report["payment_date"].tolist() == payment_dates
        assert report["payment"].tolist() == pytest.approx(cash, abs=1e-8)
        assert report["payment_df"].tolist() == pytest.approx(dfs, rel=1e-12)
        # The curve floors its anchor time, so allow relative rounding in PV.
        assert report["payment_pv"].tolist() == pytest.approx(expected_pvs, rel=1e-12, abs=1e-8)
        assert pv == pytest.approx(sum(expected_pvs), rel=1e-12, abs=1e-8)
        assert pv == scalar_pv
        assert leg.payments == pytest.approx(coupons, abs=1e-8)
        assert leg.principal == principal


@pytest.mark.parametrize("leg_class", [SwapFixedLeg, SwapFloatLeg])
def test_legacy_leg_without_principal_flag(leg_class):
    """Previously saved legs continue to include the configured principal fraction."""
    start = Date(2, 1, 2025)
    leg = leg_class(
        start, "1Y", SwapTypes.RECEIVE, 0.0, FrequencyTypes.ANNUAL,
        DayCountTypes.THIRTY_E_360, ONE_MILLION, 0.5,
    )
    del leg.include_principal
    curve = FlatDiscountCurve(start, 0.0)
    args = (start, curve, curve) if leg_class is SwapFloatLeg else (start, curve)
    pv, report = leg.value(*args, pv_only=False)
    assert pv == pytest.approx(500_000.0)
    assert report["payment"].iloc[-1] == pytest.approx(500_000.0)
    assert report["payment_pv"].iloc[-1] == pytest.approx(500_000.0)


@pytest.mark.parametrize("leg_type", [SwapTypes.PAY, SwapTypes.RECEIVE])
@pytest.mark.parametrize("include_principal", [False, True])
@pytest.mark.parametrize("principal", [0.125, np.float64(0.0), np.float64(0.123456789)])
def test_float_cashflow_preserves_principal_precision(
    leg_type, include_principal, principal
):
    """A float32 coupon array must accommodate a wider configured redemption."""
    start = Date(2, 1, 2025)
    leg = SwapFloatLeg(
        start, "1Y", leg_type, 0.0, FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_360, ONE_MILLION, principal,
        include_principal=include_principal,
    )
    leg.notional_array = [np.float32(12_345_678.0)]
    curve = FlatDiscountCurve(start, 0.0)
    sign = -1 if leg_type == SwapTypes.PAY else 1
    expected = sign * float(principal) * 12_345_678.0 if include_principal else 0.0

    pv, report = leg.value(start, curve, curve, 0.0, pv_only=False)
    assert pv == pytest.approx(expected, rel=1e-14, abs=1e-12)
    assert report["payment_pv"].iloc[-1] == pytest.approx(expected, rel=1e-14, abs=1e-12)
    assert float(report["payment"].iloc[-1]) == pytest.approx(expected, rel=1e-14, abs=1e-12)
    assert isinstance(leg.payments[-1], np.float32)
    if not include_principal or principal == 0.0 or type(principal) is float:
        assert report["payment"].dtype == np.float32
