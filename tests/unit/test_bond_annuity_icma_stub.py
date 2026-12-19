# Copyright (C) 2018-2026 Dominic O'Kane

import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond_annuity import BondAnnuity
from financepy.utils.calendar import (
    BusDayAdjustTypes,
    CalendarTypes,
    DateGenRuleTypes,
)
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes


def _annuity(dc_type):
    return BondAnnuity(
        Date(15, 1, 2029),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        dc_type,
        CalendarTypes.WEEKEND,
        BusDayAdjustTypes.FOLLOWING,
        DateGenRuleTypes.BACKWARD,
    )


def test_icma_short_first_period_pays_a_prorated_coupon():
    # Settling two days before a coupon date leaves a two day first period.
    # ICMA Rule 251 measures it against the regular half year that ends on
    # 15 Jan 2025, which is 184 days, so the coupon is 2 / (2 * 184) of the
    # annual rate, not a full half year.
    settle_dt = Date(13, 1, 2025)
    annuity = _annuity(DayCountTypes.ACT_ACT_ICMA)
    annuity.calculate_payments(settle_dt, 1.0)

    assert annuity.cpn_dts[0] == settle_dt
    assert annuity.cpn_dts[1] == Date(15, 1, 2025)

    stub_days = annuity.cpn_dts[1] - annuity.cpn_dts[0]
    regular_days = annuity.cpn_dts[1] - Date(15, 7, 2024)
    expected = 0.06 * stub_days / (2 * regular_days)

    assert stub_days == 2
    assert regular_days == 184
    assert annuity.flow_amounts[1] == pytest.approx(expected)
    assert annuity.flow_amounts[1] == pytest.approx(0.0003260869565217391)


def test_icma_short_first_period_price_matches_the_prorated_coupon():
    # The present value has to follow the coupon. On master the first flow is
    # a full half year, 0.03 instead of 0.000326 per 100 face, which lifts the
    # price by about 3 points.
    settle_dt = Date(13, 1, 2025)
    curve = FlatDiscountCurve(settle_dt, 0.06, FrequencyTypes.ANNUAL)

    annuity = _annuity(DayCountTypes.ACT_ACT_ICMA)
    pv = annuity.dirty_price_from_discount_curve(settle_dt, curve)

    expected = 0.0
    for dt, flow in zip(annuity.cpn_dts[1:], annuity.flow_amounts[1:]):
        expected += flow * curve.df(dt)
    expected *= 100.0

    assert pv == pytest.approx(expected, rel=1e-12)

    full_coupon_pv = pv + (0.03 - annuity.flow_amounts[1]) * curve.df(
        annuity.cpn_dts[1]
    ) * 100.0
    assert full_coupon_pv - pv == pytest.approx(2.9661, abs=1e-3)


def test_icma_regular_first_period_is_unchanged():
    # Settling on a coupon date leaves a regular first period, which still
    # pays cpn / freq.
    settle_dt = Date(15, 1, 2025)
    annuity = _annuity(DayCountTypes.ACT_ACT_ICMA)
    annuity.calculate_payments(settle_dt, 1.0)

    assert annuity.cpn_dts[1] == Date(15, 7, 2025)
    assert annuity.flow_amounts[1] == pytest.approx(0.03)


def test_act_360_short_first_period_is_not_prorated_by_a_regular_period():
    # ACT/360 measures the actual days, so the stub fix must not apply.
    settle_dt = Date(13, 1, 2025)
    annuity = _annuity(DayCountTypes.ACT_360)
    annuity.calculate_payments(settle_dt, 1.0)

    assert annuity.flow_amounts[1] == pytest.approx(0.06 * 2 / 360)
