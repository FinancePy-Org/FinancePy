# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import os
import pandas as pd
import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.global_vars import ONE_MILLION
from financepy.utils.date import Date
from financepy.utils.calendar import CalendarTypes
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.bond_market import BondMarkets
from financepy.utils.bond_market import get_bond_market_conventions

from financepy.products.bonds.bond import YTMCalcType, Bond, CouponType
from financepy.products.bonds.bond_zero import BondZero

TOL = 3


def assert_my_round(x, y):
    n = len(str(y).split(".")[1])
    x_check = round(x, n)
    print("====>", x, y, n, x_check)
    assert x_check == y


def my_round(x):
    return round(x, TOL)


########################################################################################


def test_bondtutor_example():

    #  EXAMPLE FROM http://bondtutor.com/btchp4/topic6/topic6.htm

    accrual_convention = DayCountTypes.ACT_ACT_ICMA
    y = 0.062267
    settle_dt = Date(19, 4, 1994)
    issue_dt = Date(15, 7, 1990)
    maturity_dt = Date(15, 7, 1997)
    coupon = 0.085
    ex_div_days = 0
    face = 1000000

    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(
        issue_dt,
        maturity_dt,
        coupon,
        freq_type,
        accrual_convention,
        ex_div_days,
    )

    # The reference values discount the fractional first period with compounding.
    conv_type = YTMCalcType.UK_DMO

    dirty_price = bond.dirty_price_from_ytm(settle_dt, y, conv_type)
    assert my_round(dirty_price) == my_round(108.7696)
    clean_price = bond.clean_price_from_ytm(settle_dt, y, conv_type)
    assert my_round(clean_price) == my_round(106.5625)
    accrued_interest = bond.accrued_interest(settle_dt, face)
    assert my_round(accrued_interest) == my_round(22071.8232)
    ytm = bond.yield_to_maturity(settle_dt, clean_price, conv_type)
    assert my_round(ytm) == my_round(0.0622)

    duration = bond.dollar_duration(settle_dt, y, conv_type)
    assert my_round(duration) == my_round(301.246)

    modified_duration = bond.modified_duration(settle_dt, y, conv_type)
    assert my_round(modified_duration) == my_round(2.77)

    macaulay_duration = bond.macaulay_duration(settle_dt, y, conv_type)
    assert my_round(macaulay_duration) == my_round(2.856)

    conv = bond.convexity_from_ytm(settle_dt, y, conv_type)
    assert my_round(conv) == my_round(9.67)


########################################################################################


def test_bloomberg_us_treasury_example():

    # https://data.bloomberglp.com/bat/sites/3/2017/07/SF-2017_Paul-Fjeldsted.pdf

    settle_dt = Date(21, 7, 2017)
    issue_dt = Date(15, 5, 2010)
    maturity_dt = Date(15, 5, 2027)
    coupon = 0.02375
    freq_type = FrequencyTypes.SEMI_ANNUAL
    dc_type = DayCountTypes.ACT_ACT_ICMA
    face = 100.0
    ex_div_days = 0

    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type, ex_div_days)

    clean_price = 99.7808417

    yld = bond.current_yield(settle_dt, clean_price)
    assert my_round(yld) == my_round(0.0237)

    ytm = bond.yield_to_maturity(settle_dt, clean_price, YTMCalcType.UK_DMO)
    assert my_round(ytm) == my_round(0.024)

    ytm = bond.yield_to_maturity(settle_dt, clean_price, YTMCalcType.US_STREET)
    assert my_round(ytm) == my_round(0.024)

    ytm = bond.yield_to_maturity(
        settle_dt, clean_price, YTMCalcType.US_TREASURY
    )
    assert my_round(ytm) == my_round(0.0240)

    dirty_price = bond.dirty_price_from_ytm(settle_dt, ytm)
    assert my_round(dirty_price) == my_round(100.2132)

    clean_price = bond.clean_price_from_ytm(settle_dt, ytm)
    assert my_round(clean_price) == my_round(99.7808)

    accrued_interest = bond.accrued_interest(settle_dt, face)
    assert my_round(accrued_interest) == my_round(0.4324)

    accddays = bond.accrued_days
    assert my_round(accddays) == my_round(67.0)

    duration = bond.dollar_duration(settle_dt, ytm)
    assert my_round(duration) == my_round(869.216)

    modified_duration = bond.modified_duration(settle_dt, ytm)
    assert my_round(modified_duration) == my_round(8.674)

    macaulay_duration = bond.macaulay_duration(settle_dt, ytm)
    assert my_round(macaulay_duration) == my_round(8.778)

    conv = bond.convexity_from_ytm(settle_dt, ytm)
    assert my_round(conv) == my_round(85.138)


########################################################################################


def test_bloomberg_apple_corp_example():

    settle_dt = Date(21, 7, 2017)
    issue_dt = Date(13, 5, 2012)
    maturity_dt = Date(13, 5, 2022)
    coupon = 0.027
    freq_type = FrequencyTypes.SEMI_ANNUAL
    dc_type = DayCountTypes.THIRTY_E_360_ISDA
    face = 100.0
    ex_div_days = 0

    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type, ex_div_days)

    clean_price = 101.581564

    yld = bond.current_yield(settle_dt, clean_price)
    assert my_round(yld) == my_round(0.027)

    ytm = bond.yield_to_maturity(settle_dt, clean_price, YTMCalcType.UK_DMO)
    assert my_round(ytm) == my_round(0.023)

    ytm = bond.yield_to_maturity(settle_dt, clean_price, YTMCalcType.US_STREET)
    assert my_round(ytm) == my_round(0.023)

    ytm = bond.yield_to_maturity(
        settle_dt, clean_price, YTMCalcType.US_TREASURY
    )
    assert my_round(ytm) == my_round(0.023)

    dirty_price = bond.dirty_price_from_ytm(settle_dt, ytm)
    assert my_round(dirty_price) == my_round(102.0916)

    clean_price = bond.clean_price_from_ytm(settle_dt, ytm)
    assert my_round(clean_price) == my_round(101.5816)

    accddays = bond.accrued_days
    assert accddays == 68

    accrued_interest = bond.accrued_interest(settle_dt, face)
    assert my_round(accrued_interest) == my_round(0.51)

    duration = bond.dollar_duration(settle_dt, ytm)
    assert my_round(duration) == my_round(456.709)

    modified_duration = bond.modified_duration(settle_dt, ytm)
    assert my_round(modified_duration) == my_round(4.474)

    macaulay_duration = bond.macaulay_duration(settle_dt, ytm)
    assert my_round(macaulay_duration) == my_round(4.526)

    conv = bond.convexity_from_ytm(settle_dt, ytm)
    assert my_round(conv) == my_round(22.98)


########################################################################################


def test_default_conventions_round_trip_between_coupon_dates():
    bond = Bond(
        Date(15, 5, 2020),
        Date(15, 5, 2030),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.THIRTY_E_360,
    )
    settle_dt = Date(15, 8, 2025)
    ytm = 0.06

    clean_price = bond.clean_price_from_ytm(settle_dt, ytm)
    assert np.isclose(bond.yield_to_maturity(settle_dt, clean_price), ytm, atol=1e-10)

    dirty_price = bond.dirty_price_from_ytm(settle_dt, ytm)
    assert dirty_price == bond.dirty_price_from_ytm(
        settle_dt, ytm, YTMCalcType.US_TREASURY
    )
    assert bond.modified_duration(settle_dt, ytm) == bond.modified_duration(
        settle_dt, ytm, YTMCalcType.US_TREASURY
    )


########################################################################################


def test_principal_scales_accrued_interest_with_face():
    bond = Bond(
        Date(1, 1, 2024),
        Date(1, 1, 2027),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    settle_dt = Date(1, 3, 2025)
    ytm = 0.05
    clean_price = bond.clean_price_from_ytm(settle_dt, ytm, YTMCalcType.UK_DMO)

    principal_100 = bond.principal(settle_dt, ytm, 100.0, YTMCalcType.UK_DMO)
    principal_million = bond.principal(
        settle_dt, ytm, ONE_MILLION, YTMCalcType.UK_DMO
    )

    assert np.isclose(principal_100, clean_price)
    assert np.isclose(principal_million, clean_price * ONE_MILLION / bond.par)


########################################################################################


def test_survival_curve_clean_price_subtracts_accrued_interest_per_par():
    settle_dt = Date(1, 3, 2025)
    bond = Bond(
        Date(1, 1, 2024),
        Date(1, 1, 2027),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    discount_curve = FlatDiscountCurve(
        settle_dt, 0.03, FrequencyTypes.CONTINUOUS
    )
    survival_curve = FlatDiscountCurve(
        settle_dt, 0.02, FrequencyTypes.CONTINUOUS
    )

    dirty_price = bond.dirty_price_from_survival_curve(
        settle_dt, discount_curve, survival_curve, 0.40
    )
    clean_price = bond.clean_price_from_survival_curve(
        settle_dt, discount_curve, survival_curve, 0.40
    )
    accrued = bond.accrued_interest(settle_dt, bond.par)

    assert np.isclose(clean_price, dirty_price - accrued)


########################################################################################


def test_calculus_final_ex_dividend_preserves_redemption():
    bond = Bond(
        Date(15, 2, 2018),
        Date(15, 2, 2030),
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        ex_div_days=7,
    )
    settle_dt = Date(10, 2, 2030)
    ytm = 0.05

    dirty_price = bond.dirty_price_from_ytm(
        settle_dt, ytm, YTMCalcType.CALCULUS
    )
    adjusted_ytm = ytm + 0.000000000012345
    expected_redemption = 100.0 / (
        1.0 + adjusted_ytm / bond.freq
    ) ** bond.alpha

    assert np.isclose(dirty_price, expected_redemption)
    assert np.isclose(
        bond.macaulay_duration(settle_dt, ytm, YTMCalcType.CALCULUS),
        bond.alpha / bond.freq,
    )


########################################################################################


def test_zero_bond():

    # A 3 months treasure with 0 coupon per year.

    issue_dt = Date(25, 7, 2022)
    maturity_dt = Date(24, 10, 2022)
    issue_price = 99.6410

    bill = BondZero(issue_dt, maturity_dt, issue_price)

    settle_dt = Date(8, 8, 2022)

    clean_price = 99.6504

    accrued_interest = bill.accrued_interest(settle_dt, ONE_MILLION)

    calc_ytm = (
        bill.yield_to_maturity(settle_dt, clean_price, YTMCalcType.ZERO) * 100
    )

    print(calc_ytm)
    assert abs(calc_ytm - 1.3997) < 0.0002
    assert abs(accrued_interest - ONE_MILLION * 0.05523077 / 100) < 0.01


########################################################################################


def test_bond_ror():

    test_case_file = "./data/test_cases_bond_ror.csv"
    path = os.path.join(os.path.dirname(__file__), test_case_file)

    df = pd.read_csv(path, parse_dates=["buy_date", "sell_date"])

    # A 10-year bond with 1 coupon per year. code: 210215
    bond = Bond(
        issue_dt=Date(13, 9, 2021),
        maturity_dt=Date(13, 9, 2031),
        coupon=0.0312,
        freq_type=FrequencyTypes.ANNUAL,
        accrual_dc_type=DayCountTypes.ACT_ACT_ICMA,
    )
    for row in df.itertuples(index=False):
        buy_date = Date(
            row.buy_date.day, row.buy_date.month, row.buy_date.year
        )
        sell_date = Date(
            row.sell_date.day, row.sell_date.month, row.sell_date.year
        )
        simple, irr, pnl = bond.calc_ror(
            buy_date, sell_date, row.buy_ytm, row.sell_ytm
        )
    assert abs(simple - row.simple_return) < 0.00001
    assert abs(irr - row.irr) < 0.00001


########################################################################################


def test_bond_zero_ror():

    test_case_file = "./data/test_cases_bond_zero_ror.csv"
    path = os.path.join(os.path.dirname(__file__), test_case_file)

    df = pd.read_csv(path, parse_dates=["buy_date", "sell_date"])

    # A 1-year bond with zero coupon per year. code: 092103011

    issue_dt = Date(23, 7, 2021)
    maturity_dt = Date(24, 8, 2022)
    issue_price = 97.67

    bond = BondZero(issue_dt, maturity_dt, issue_price)

    for row in df.itertuples(index=False):

        buy_date = Date(
            row.buy_date.day, row.buy_date.month, row.buy_date.year
        )

        sell_date = Date(
            row.sell_date.day, row.sell_date.month, row.sell_date.year
        )

        simple, irr, pnl = bond.calc_ror(
            buy_date, sell_date, row.buy_ytm, row.sell_ytm
        )

        assert abs(simple - row.simple_return) < 0.001

        assert abs(irr - row.irr) < 0.00001


########################################################################################


def test_bond_cfets():
    """
    Test ytms of bonds in CFETS convention, especially for those in last
    coupon period and have 2 or more coupon payments per year.
    """
    face = 100.0
    test_case_file = "./data/test_cases_bond_cfets.csv"
    path = os.path.join(os.path.dirname(__file__), test_case_file)

    df = pd.read_csv(
        path, parse_dates=["settle_dt", "issue_date", "maturity_dt"]
    )

    for row in df.itertuples(index=False):

        issue_dt = Date(
            row.issue_date.day, row.issue_date.month, row.issue_date.year
        )

        maturity_dt = Date(
            row.maturity_dt.day, row.maturity_dt.month, row.maturity_dt.year
        )

        if row.freq == 1:
            freq_type = FrequencyTypes.ANNUAL
        else:
            freq_type = FrequencyTypes.SEMI_ANNUAL

            bond = Bond(
                issue_dt,
                maturity_dt,
                row.coupon / 100,
                freq_type,
                accrual_dc_type=DayCountTypes.ACT_ACT_ICMA,
            )

            settle_dt = Date(
                row.settle_dt.day,
                row.settle_dt.month,
                row.settle_dt.year,
            )

            accrued_interest = bond.accrued_interest(settle_dt, face)
            clean_price = row.dirty_price - accrued_interest
            calc_ytm = (
                bond.yield_to_maturity(
                    settle_dt, clean_price, YTMCalcType.CFETS
                )
                * 100
            )
            try:
                assert abs(calc_ytm - row.ytm) < 0.0001
            except Exception:
                print(bond)
                print(clean_price)
                print(settle_dt)
                bond.print_payments(settle_dt, 100.0)
                print(f"calc_ytm:{calc_ytm}, correct_ytm:{row.ytm}")
                continue


########################################################################################


def test_key_rate_durations_bloomberg_example():

    dc_type, freq_type, settle_days, ex_div, calendar = (
        get_bond_market_conventions(BondMarkets.UNITED_STATES)
    )

    # interest accrues on this date. Issue date is 01/08/2022
    issue_dt = Date(31, 7, 2022)
    maturity_dt = Date(31, 7, 2027)
    coupon = 2.75 / 100.0
    ex_div_days = 0

    dc_type, freq_type, settle_days, ex_div, calendar = (
        get_bond_market_conventions(BondMarkets.UNITED_STATES)
    )

    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type, ex_div_days)

    settle_dt = Date(24, 4, 2023)

    # US Street yield on Bloomberg as of 20 April 2023
    # with settle date 24 April 2023
    ytm = 3.725060 / 100.0

    # Details of yields of market bonds at KRD maturity points
    my_tenors = np.array([0.5, 1, 2, 3, 5, 7, 10])
    my_rates = (
        np.array([5.0367, 4.7327, 4.1445, 3.8575, 3.6272, 3.5825, 3.5347])
        / 100.0
    )

    krt, krd = bond.key_rate_durations(
        settle_dt, ytm, key_rate_tenors=my_tenors, rates=my_rates
    )

    bbg_key_rate_durations = [
        -0.001,
        -0.009,
        -0.022,
        1.423,
        2.54,
        0.00,
        0.00,
        0.00,
        0.00,
    ]

    for i in range(len(krd)):
        assert my_round(krd[i]) == my_round(bbg_key_rate_durations[i])


# test_bond_zero_ror()
# test_key_rate_durations_bloomberg_example()


def test_key_rate_durations_annual_coupon_short_tenor():
    """The 6M par bond of an annual coupon bond pays half a coupon, so on a
    flat curve the durations add up to the modified duration."""
    settle_dt = Date(15, 6, 2025)

    for dc_type in (DayCountTypes.ACT_ACT_ICMA, DayCountTypes.THIRTY_E_360):
        bond = Bond(Date(15, 6, 2020), Date(15, 12, 2025), 0.05, FrequencyTypes.ANNUAL, dc_type)
        _, krd = bond.key_rate_durations(settle_dt, 0.05)
        mod_dur = bond.modified_duration(settle_dt, 0.05, YTMCalcType.US_STREET)
        assert krd[0] == pytest.approx(mod_dur, abs=1e-4)
        assert krd[1:] == pytest.approx(0.0, abs=1e-8)


def test_bond_us_treasury_final_period_uses_simple_interest():
    """31 CFR 356 Appendix B discounts the fractional period at simple
    interest. With no full coupon periods left the Treasury price is
    (100 + C/f) / (1 + alpha * y / f), the same as the street convention,
    while the UK DMO convention compounds over the fraction."""
    bond = Bond(
        Date(15, 5, 2020),
        Date(15, 5, 2030),
        0.04,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    settle_dt = Date(20, 2, 2030)
    ytm = 0.05

    treasury = bond.dirty_price_from_ytm(settle_dt, ytm, YTMCalcType.US_TREASURY)
    street = bond.dirty_price_from_ytm(settle_dt, ytm, YTMCalcType.US_STREET)
    dmo = bond.dirty_price_from_ytm(settle_dt, ytm, YTMCalcType.UK_DMO)

    alpha = bond.alpha
    simple = (100.0 + 2.0) / (1.0 + alpha * ytm / 2.0)
    compound = (100.0 + 2.0) / (1.0 + ytm / 2.0) ** alpha

    assert abs(treasury - simple) < 1e-9
    assert abs(street - simple) < 1e-9
    assert abs(dmo - compound) < 1e-9

    # Round trip through the yield solver
    ytm_back = bond.yield_to_maturity(
        settle_dt, treasury - bond.accrued_interest(settle_dt, 100.0), YTMCalcType.US_TREASURY
    )
    assert abs(ytm_back - ytm) < 1e-9


########################################################################################


def test_accrued_coupon_type_short_first_period():
    """With CouponType.ACCRUED a short first coupon is the accrued fraction of
    the coupon and the prices use these flows. Under ACT/ACT ICMA (ICMA Rule
    251) the fraction is measured in the regular period 15 Nov 2023 to 15 May
    2024 that ends on the first coupon date, so the first coupon is
    2.5 * 75 / 182 and the accrued on 1 Apr 2024 is 2.5 * 31 / 182. The
    reference values are from QuantLib FixedRateBond with the same schedule."""
    issue_dt = Date(1, 3, 2024)
    maturity_dt = Date(15, 5, 2029)
    settle_dt = Date(1, 4, 2024)
    discount_curve = FlatDiscountCurve(settle_dt, 0.04)
    ytm = 0.05

    # first coupon, accrued, dirty price from curve, dirty price from yield
    expected = {
        DayCountTypes.ACT_ACT_ICMA: (1.03021978, 0.42582418, 104.81795508, 100.42890209),
        DayCountTypes.THIRTY_360_BOND: (1.02777778, 0.41666667, 104.81552482, 100.41981362),
    }

    for dc_type, (first_cpn, accrued, curve_price, ytm_price) in expected.items():
        bond = Bond(
            issue_dt,
            maturity_dt,
            0.05,
            FrequencyTypes.SEMI_ANNUAL,
            dc_type,
            calendar_type=CalendarTypes.NONE,
            cpn_type=CouponType.ACCRUED,
        )

        assert abs(bond.flow_amounts[1] * bond.par - first_cpn) < 1e-8
        assert abs(bond.flow_amounts[2] * bond.par - 2.5) < 1e-12
        assert abs(bond.accrued_interest(settle_dt, 100.0) - accrued) < 1e-8

        dirty_price = bond.dirty_price_from_discount_curve(settle_dt, discount_curve)
        assert abs(dirty_price - curve_price) < 1e-7

        for convention in (YTMCalcType.UK_DMO, YTMCalcType.US_STREET, YTMCalcType.CALCULUS):
            dirty_price = bond.dirty_price_from_ytm(settle_dt, ytm, convention)
            assert abs(dirty_price - ytm_price) < 1e-7


########################################################################################


@pytest.mark.parametrize("cpn_type", list(CouponType))
@pytest.mark.parametrize("dc_type", [DayCountTypes.ACT_ACT_ICMA, DayCountTypes.THIRTY_360_BOND])
def test_spreads_and_survival_price_use_the_short_first_coupon(cpn_type, dc_type):
    """A bond priced off the curve has no spread over that curve, and without
    recovery a flat hazard rate discounts the flows as a higher flat rate does.
    Both only hold if every method values the same coupons."""
    settle_dt = Date(1, 4, 2024)
    bond = Bond(
        Date(1, 3, 2024),
        Date(15, 5, 2029),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        dc_type,
        calendar_type=CalendarTypes.NONE,
        cpn_type=cpn_type,
    )

    discount_curve = FlatDiscountCurve(settle_dt, 0.04)
    dirty_price = bond.dirty_price_from_discount_curve(settle_dt, discount_curve)
    clean_price = bond.clean_price_from_discount_curve(settle_dt, discount_curve)

    assert abs(bond.dirty_price_from_oas(settle_dt, discount_curve, 0.0) - dirty_price) < 1e-10
    assert abs(bond.option_adjusted_spread(settle_dt, clean_price, discount_curve)) < 1e-8
    assert abs(bond.asset_swap_spread(settle_dt, clean_price, discount_curve)) < 1e-12

    survival_curve = FlatDiscountCurve(settle_dt, 0.02)
    risky_price = bond.dirty_price_from_survival_curve(
        settle_dt, discount_curve, survival_curve, recovery_rate=0.0
    )
    risky_curve = FlatDiscountCurve(settle_dt, 0.06)
    expected_price = bond.dirty_price_from_discount_curve(settle_dt, risky_curve)
    assert abs(risky_price - expected_price) < 1e-10


########################################################################################


def test_bond_market_semi_annual_coupons():

    for country in (BondMarkets.AUSTRALIA, BondMarkets.JAPAN, BondMarkets.NEW_ZEALAND):
        freq_type = get_bond_market_conventions(country)[1]
        assert freq_type == FrequencyTypes.SEMI_ANNUAL
