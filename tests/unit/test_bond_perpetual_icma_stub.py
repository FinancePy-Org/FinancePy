# Copyright (C) 2018-2026 Dominic O'Kane

import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond import Bond, CouponType, YTMCalcType
from financepy.products.bonds.bond_perpetual import BondPerpetual
from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes


def test_icma_short_first_period_uses_the_regular_coupon_period():
    # Issue date inside the regular period that ends on the first coupon date.
    issue_dt = Date(1, 3, 2024)
    first_cpn_dt = Date(15, 7, 2024)
    settle_dt = Date(1, 5, 2024)

    bond = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        first_coupon_dt=first_cpn_dt,
    )

    # ICMA Rule 251: the reference period is the regular half year that ends
    # on the first coupon date, 15 Jan 2024 to 15 Jul 2024, 182 days. The
    # first period is 136 days, so the elapsed 61 days are measured against
    # 2 * 182 days, not against 2 * 136.
    regular_days = first_cpn_dt - Date(15, 1, 2024)
    elapsed_days = settle_dt - issue_dt
    expected = 0.06 * 100.0 * elapsed_days / (2 * regular_days)

    assert regular_days == 182
    assert elapsed_days == 61
    assert bond.accrued_interest(settle_dt) == pytest.approx(expected)
    assert bond.accrued_interest(settle_dt) == pytest.approx(1.0054945054945055)


def test_icma_short_first_period_matches_the_same_period_on_an_ordinary_bond():
    # The same cash flow dates on a Bond with accrued coupons already use the
    # regular period, so the two classes must agree.
    issue_dt = Date(1, 3, 2024)
    first_cpn_dt = Date(15, 7, 2024)
    settle_dt = Date(1, 5, 2024)

    perpetual = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        first_coupon_dt=first_cpn_dt,
    )
    bond = Bond(
        issue_dt,
        Date(15, 7, 2029),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    bond.cpn_type = CouponType.ACCRUED
    bond._calculate_flow_amounts()

    assert perpetual.accrued_interest(settle_dt) == pytest.approx(
        bond.accrued_interest(settle_dt)
    )


def test_icma_regular_first_period_is_unchanged():
    issue_dt = Date(15, 1, 2024)
    first_cpn_dt = Date(15, 7, 2024)
    settle_dt = Date(1, 5, 2024)

    bond = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        first_coupon_dt=first_cpn_dt,
    )

    period_days = first_cpn_dt - issue_dt
    elapsed_days = settle_dt - issue_dt
    expected = 0.06 * 100.0 * elapsed_days / (2 * period_days)

    assert period_days == 182
    assert bond.accrued_interest(settle_dt) == pytest.approx(expected)


def test_icma_ex_dividend_stub_subtracts_the_stub_coupon_not_a_full_one():
    # Seven business days before the 15 Jul 2024 coupon the bond goes
    # ex-dividend, so the accrued is negative. It must be reduced by the
    # coupon of the 136 day first period, not by a full half year.
    issue_dt = Date(1, 3, 2024)
    first_cpn_dt = Date(15, 7, 2024)
    settle_dt = Date(10, 7, 2024)

    bond = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        first_coupon_dt=first_cpn_dt,
        ex_div_days=7,
    )

    regular_days = first_cpn_dt - Date(15, 1, 2024)
    period_days = first_cpn_dt - issue_dt
    elapsed_days = settle_dt - issue_dt
    expected = 0.06 * 100.0 * (elapsed_days - period_days) / (2 * regular_days)

    accrued = bond.accrued_interest(settle_dt)

    assert bond.ex_div_dt is not None
    assert settle_dt > bond.ex_div_dt
    assert accrued == pytest.approx(expected)


def test_act_act_isda_first_period_is_not_prorated_by_a_regular_period():
    # ACT/ACT ISDA measures the actual dates, so the stub fix must not apply.
    issue_dt = Date(1, 3, 2024)
    first_cpn_dt = Date(15, 7, 2024)
    settle_dt = Date(1, 5, 2024)

    bond = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ISDA,
        first_coupon_dt=first_cpn_dt,
    )

    days_2024 = Date(1, 1, 2025) - Date(1, 1, 2024)
    elapsed = settle_dt - issue_dt
    expected = 0.06 * 100.0 * elapsed / days_2024

    assert bond.accrued_interest(settle_dt) == pytest.approx(expected)


@pytest.mark.parametrize(
    "settle_dt", [Date(1, 5, 2024), Date(10, 7, 2024), Date(1, 9, 2024)]
)
@pytest.mark.parametrize(
    "convention", [YTMCalcType.UK_DMO, YTMCalcType.US_TREASURY]
)
def test_icma_short_first_period_prices_match_an_ordinary_bond(
    settle_dt, convention
):
    # The short first period pays the prorated coupon and is discounted over
    # the part of the regular period left to run. At a yield of 50% the
    # principal and the coupons after 2194 of a long bond with accrued
    # coupons are worth less than 1e-9, so its price is that of the perpetual.
    issue_dt = Date(1, 3, 2024)
    first_cpn_dt = Date(15, 7, 2024)

    perpetual = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        first_coupon_dt=first_cpn_dt,
        ex_div_days=7,
        calendar_type=CalendarTypes.NONE,
    )
    bond = Bond(
        issue_dt,
        Date(15, 7, 2194),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        ex_div_days=7,
        calendar_type=CalendarTypes.NONE,
        cpn_type=CouponType.ACCRUED,
    )

    assert perpetual.dirty_price_from_ytm(
        settle_dt, 0.5, convention
    ) == pytest.approx(bond.dirty_price_from_ytm(settle_dt, 0.5, convention))


def test_icma_short_first_period_curve_price_matches_an_ordinary_bond():
    issue_dt = Date(1, 3, 2024)
    settle_dt = Date(1, 5, 2024)

    perpetual = BondPerpetual(
        issue_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        first_coupon_dt=Date(15, 7, 2024),
        calendar_type=CalendarTypes.NONE,
    )
    bond = Bond(
        issue_dt,
        Date(15, 7, 2194),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        calendar_type=CalendarTypes.NONE,
        cpn_type=CouponType.ACCRUED,
    )
    curve = FlatDiscountCurve(settle_dt, 0.5)

    assert perpetual.dirty_price_from_discount_curve(
        settle_dt, curve
    ) == pytest.approx(bond.dirty_price_from_discount_curve(settle_dt, curve))
