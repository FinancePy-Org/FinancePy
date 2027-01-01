# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.utils.calendar import DateGenRuleTypes
from financepy.utils.calendar import BusDayAdjustTypes
from financepy.utils.day_count import DayCountTypes
from financepy.utils.calendar import CalendarTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.date import Date
from financepy.products.bonds.bond import Bond
from financepy.products.bonds.bond_annuity import BondAnnuity
from financepy.products.bonds.bond_zero import BondZero
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes

########################################################################################


def test_semi_annual__bond_annuity():

    settle_dt = Date(20, 6, 2018)
    face = 1000000

    # Semi-Annual Frequency
    maturity_dt = Date(20, 6, 2019)
    coupon = 0.05
    freq_type = FrequencyTypes.SEMI_ANNUAL
    accrual_dc_type = DayCountTypes.ACT_360
    calendar_type = CalendarTypes.WEEKEND
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD

    annuity = BondAnnuity(
        maturity_dt,
        coupon,
        freq_type,
        accrual_dc_type,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    annuity.calculate_payments(settle_dt, face)

    assert len(annuity.flow_amounts) == 2 * 1 + 1
    assert len(annuity.cpn_dts) == 2 * 1 + 1

    assert annuity.cpn_dts[0] == settle_dt
    assert annuity.cpn_dts[-1] == maturity_dt

    assert annuity.flow_amounts[0] == 0.0
    assert round(annuity.flow_amounts[-1]) == 25278.0

    assert annuity.accrued_interest(settle_dt, face) == 0.0


########################################################################################


def test_quarterly__bond_annuity():

    settle_dt = Date(20, 6, 2018)
    face = 1000000

    # Quarterly Frequency
    maturity_dt = Date(20, 6, 2028)
    coupon = 0.05
    freq_type = FrequencyTypes.QUARTERLY
    calendar_type = CalendarTypes.WEEKEND
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    accrual_dc_type = DayCountTypes.ACT_360

    annuity = BondAnnuity(
        maturity_dt,
        coupon,
        freq_type,
        accrual_dc_type,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    annuity.calculate_payments(settle_dt, face)

    assert len(annuity.flow_amounts) == 10 * 4 + 1
    assert len(annuity.cpn_dts) == 10 * 4 + 1

    assert annuity.cpn_dts[0] == settle_dt
    assert annuity.cpn_dts[-1] == maturity_dt

    assert annuity.flow_amounts[0] == 0.0
    assert round(annuity.flow_amounts[-1]) == 12778.0

    assert annuity.accrued_interest(settle_dt, face) == 0.0


########################################################################################


def test_monthly__bond_annuity():

    settle_dt = Date(20, 6, 2018)
    face = 1000000

    # Monthly Frequency
    maturity_dt = Date(20, 6, 2028)
    coupon = 0.05
    freq_type = FrequencyTypes.MONTHLY
    calendar_type = CalendarTypes.WEEKEND
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.BACKWARD
    basis_type = DayCountTypes.ACT_360

    annuity = BondAnnuity(
        maturity_dt,
        coupon,
        freq_type,
        basis_type,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    annuity.calculate_payments(settle_dt, face)

    assert len(annuity.flow_amounts) == 10 * 12 + 1
    assert len(annuity.cpn_dts) == 10 * 12 + 1

    assert annuity.cpn_dts[0] == settle_dt
    assert annuity.cpn_dts[-1] == maturity_dt

    assert annuity.flow_amounts[0] == 0.0
    assert round(annuity.flow_amounts[-1]) == 4028.0

    assert annuity.accrued_interest(settle_dt, face) == 0.0


########################################################################################


def test_forward_gen__bond_annuity():

    settle_dt = Date(20, 6, 2018)
    face = 1000000

    maturity_dt = Date(20, 6, 2028)
    coupon = 0.05
    freq_type = FrequencyTypes.ANNUAL
    calendar_type = CalendarTypes.WEEKEND
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.FORWARD
    basis_type = DayCountTypes.ACT_360

    annuity = BondAnnuity(
        maturity_dt,
        coupon,
        freq_type,
        basis_type,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    annuity.calculate_payments(settle_dt, face)

    assert len(annuity.flow_amounts) == 10 * 1 + 1
    assert len(annuity.cpn_dts) == 10 * 1 + 1

    assert annuity.cpn_dts[0] == settle_dt
    assert annuity.cpn_dts[-1] == maturity_dt

    assert round(annuity.flow_amounts[0]) == 0.0
    assert round(annuity.flow_amounts[-1]) == 50694.0

    assert annuity.accrued_interest(settle_dt, face) == 0.0


########################################################################################


def test_forward_gen_with_long_end_stub__bond_annuity():

    settle_dt = Date(20, 6, 2018)
    face = 1000000

    maturity_dt = Date(20, 6, 2028)
    coupon = 0.05
    freq_type = FrequencyTypes.SEMI_ANNUAL
    calendar_type = CalendarTypes.WEEKEND
    bus_day_adjust_type = BusDayAdjustTypes.FOLLOWING
    date_gen_rule_type = DateGenRuleTypes.FORWARD
    basis_type = DayCountTypes.ACT_360

    annuity = BondAnnuity(
        maturity_dt,
        coupon,
        freq_type,
        basis_type,
        calendar_type,
        bus_day_adjust_type,
        date_gen_rule_type,
    )

    annuity.calculate_payments(settle_dt, face)

    assert len(annuity.flow_amounts) == 10 * 2 + 1
    assert len(annuity.cpn_dts) == 10 * 2 + 1

    assert annuity.cpn_dts[0] == settle_dt
    assert annuity.cpn_dts[-1] == maturity_dt

    assert round(annuity.flow_amounts[0]) == 0.0
    assert round(annuity.flow_amounts[-1]) == 25417.0

    assert annuity.accrued_interest(settle_dt, face) == 0.0


def test_bond_annuity_rebuilds_flows_when_face_changes_at_same_settlement():
    settle_dt = Date(20, 6, 2018)
    annuity = BondAnnuity(
        Date(20, 6, 2019),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_360,
    )

    annuity.calculate_payments(settle_dt, 1.0)
    one_unit_coupon = annuity.flow_amounts[1]
    annuity.calculate_payments(settle_dt, 100.0)

    assert annuity.flow_amounts[1] == pytest.approx(100.0 * one_unit_coupon)

    curve = FlatDiscountCurve(settle_dt, 0.0)
    price = annuity.dirty_price_from_discount_curve(settle_dt, curve)
    expected = 100.0 * 0.05 * (183.0 + 182.0) / 360.0
    assert price == pytest.approx(expected)


########################################################################################

test_semi_annual__bond_annuity()


########################################################################################


def test_act_act_icma__bond_annuity():

    # ACT/ACT ICMA needs the period end date and the frequency type. Both the
    # payment schedule and the accrued interest used to raise with it.
    settle_dt = Date(20, 6, 2018)
    face = 1000000
    maturity_dt = Date(20, 6, 2021)
    coupon = 0.05

    annuity = BondAnnuity(
        maturity_dt,
        coupon,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        CalendarTypes.WEEKEND,
        BusDayAdjustTypes.FOLLOWING,
        DateGenRuleTypes.BACKWARD,
    )

    annuity.calculate_payments(settle_dt, face)

    assert len(annuity.flow_amounts) == 2 * 3 + 1
    assert annuity.flow_amounts[0] == 0.0
    for flow in annuity.flow_amounts[1:]:
        assert flow == pytest.approx(face * coupon / 2.0)

    # The annuity starts at settlement, so nothing has accrued there
    assert annuity.accrued_interest(settle_dt, face) == 0.0


########################################################################################


def _stepped_curve(anchor_dt):
    """2% until 20 June 2024 and 6% after, continuously compounded."""
    step_dt = Date(20, 6, 2024)
    end_dt = Date(20, 6, 2040)
    t_step = (step_dt - anchor_dt) / 365.0
    t_end = t_step + (end_dt - step_dt) / 365.0

    df_dts = [step_dt, end_dt] if anchor_dt < step_dt else [end_dt]
    log_dfs = [-0.02 * t_step, -0.02 * t_step - 0.06 * (t_end - t_step)]
    dfs = np.exp(log_dfs[-len(df_dts):])
    return DiscountCurve(anchor_dt, df_dts, dfs, InterpTypes.FLAT_FWD_RATES)


@pytest.mark.parametrize("anchor_dt", [Date(20, 6, 2024), Date(18, 6, 2024), Date(20, 6, 2023)])
def test_price_is_as_of_settlement_when_the_curve_starts_earlier(anchor_dt):
    # Rates after settlement are 6% whatever the start of the curve, so the
    # price at settlement cannot depend on it.
    settle_dt = Date(20, 6, 2024)
    annuity = BondAnnuity(
        Date(20, 6, 2026),
        0.05,
        FrequencyTypes.ANNUAL,
        DayCountTypes.THIRTY_E_360,
        CalendarTypes.NONE,
    )
    curve = _stepped_curve(anchor_dt)

    # Two coupons of 5, paid 365 and 730 days after settlement
    expected = 5.0 * np.exp(-0.06) + 5.0 * np.exp(-0.12)

    dirty_price = annuity.dirty_price_from_discount_curve(settle_dt, curve)
    clean_price = annuity.clean_price_from_discount_curve(settle_dt, curve)

    assert dirty_price == pytest.approx(expected, rel=1e-9)
    assert clean_price == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("anchor_dt", [Date(20, 6, 2024), Date(18, 6, 2024), Date(20, 6, 2023)])
def test_annuity_plus_zero_coupon_bond_equals_coupon_bond(anchor_dt):
    issue_dt = Date(20, 6, 2020)
    settle_dt = Date(20, 6, 2024)
    maturity_dt = Date(20, 6, 2034)
    coupon = 0.05
    freq_type = FrequencyTypes.SEMI_ANNUAL
    dc_type = DayCountTypes.THIRTY_E_360
    curve = _stepped_curve(anchor_dt)

    annuity = BondAnnuity(maturity_dt, coupon, freq_type, dc_type, CalendarTypes.NONE)
    zero = BondZero(issue_dt, maturity_dt, 80.0)
    bond = Bond(
        issue_dt, maturity_dt, coupon, freq_type, dc_type, calendar_type=CalendarTypes.NONE
    )

    coupons = annuity.dirty_price_from_discount_curve(settle_dt, curve)
    principal = zero.dirty_price_from_discount_curve(settle_dt, curve)
    whole = bond.dirty_price_from_discount_curve(settle_dt, curve)

    assert coupons + principal == pytest.approx(whole, rel=1e-9)
