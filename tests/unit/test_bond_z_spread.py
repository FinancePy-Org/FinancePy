import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pytest

from financepy.utils.global_vars import G_PERCENT
from financepy.utils.calendar import CalendarTypes
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.date import Date, from_datetime
from financepy.utils.global_types import SwapTypes
from financepy.market.curves.interpolator import InterpTypes
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.ibor_single_curve import IborSingleCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond import Bond
from financepy.products.rates.ibor_benchmarks_report import (
    dataframe_to_benchmarks,
)
from financepy.products.rates.swap_float_leg import SwapFloatLeg

# Set to True to run this file spandalone and see some useful info
diagnostics_mode = False

########################################################################################


def test_z_spread_flat_curve():

    settle_dt = Date(19, 9, 2012)
    base_curve = FlatDiscountCurve(settle_dt, flat_zero_rate=1 * G_PERCENT)
    return _test_z_spread_for_curve(base_curve)


########################################################################################


def test_z_spread_actual_curve():

    path = os.path.join(os.path.dirname(__file__), "./data/GBP_OIS_20120919.csv")
    dfbm = pd.read_csv(path, index_col=0)

    dfbm["base_date"] = pd.to_datetime(dfbm["base_date"], format="%d/%m/%Y")

    dfbm["start_dt"] = pd.to_datetime(dfbm["start_dt"], format="%d/%m/%Y")

    dfbm["maturity_dt"] = pd.to_datetime(dfbm["maturity_dt"], format="%d/%m/%Y")

    value_dt = from_datetime(dfbm.loc[0, "base_date"])
    cal = CalendarTypes.LONDON
    bms = dataframe_to_benchmarks(dfbm, asof_date=value_dt, calendar_type=cal)
    depos = bms["IborDeposit"]
    fras = bms["IborFRA"]
    swaps = bms["IborSwap"]

    fras.sort(key=lambda fra: fra.maturity_dt)
    libor_curve = IborSingleCurve(value_dt, depos, fras, swaps, InterpTypes.LINEAR_ZERO_RATES)

    return _test_z_spread_for_curve(libor_curve)


########################################################################################


def _test_z_spread_for_curve(base_curve: DiscountCurve):

    path = os.path.join(os.path.dirname(__file__), "./data/gilt_bond_prices.txt")
    bond_dataframe = pd.read_csv(path, sep="\t")

    bond_dataframe["mid"] = 0.5 * (bond_dataframe["bid"] + bond_dataframe["ask"])

    bond_dataframe["maturity"] = pd.to_datetime(bond_dataframe["maturity"], format="mixed")

    freq_type = FrequencyTypes.SEMI_ANNUAL
    accrual_type = DayCountTypes.ACT_ACT_ICMA

    for bdf_index, bond_row in bond_dataframe.iterrows():
        mat_date_time = bond_row["maturity"]
        maturity_dt = from_datetime(mat_date_time)
        issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
        coupon = bond_row["coupon"] / 100.0
        clean_price = bond_row["mid"]
        bond = Bond(issue_dt, maturity_dt, coupon, freq_type, accrual_type)
        z_spread = bond.z_spread(base_curve.anchor_dt, clean_price, base_curve)
        asset_swap_spread = bond.asset_swap_spread(base_curve.anchor_dt, clean_price, base_curve)
        bond_dataframe.loc[bdf_index, "z_spread"] = z_spread
        bond_dataframe.loc[bdf_index, "asset_swap_spread"] = asset_swap_spread

    if diagnostics_mode:
        print(bond_dataframe)
        plt.plot(
            bond_dataframe["maturity"],
            bond_dataframe["gross redemption yield"],
            ".",
            label="yield",
        )
        plt.plot(
            bond_dataframe["maturity"],
            bond_dataframe["z_spread"] * 100,
            ".",
            label="z_spread",
        )
        plt.plot(
            bond_dataframe["maturity"],
            bond_dataframe["asset_swap_spread"] * 100,
            ".",
            label="asset_swap_spread",
        )
        plt.legend(loc="best")
        plt.show()

    assert bond_dataframe["z_spread"].isnull().values.any() == False


########################################################################################

@pytest.mark.parametrize(
    "settle_dt",
    [
        Date(26, 8, 2026),  # the last day with the 7 Sep 2026 coupon
        Date(27, 8, 2026),  # ex-dividend
        Date(4, 9, 2026),  # ex-dividend
        Date(7, 9, 2026),  # coupon date
        Date(7, 3, 2026),  # coupon date on a Saturday, paid on Monday 9 Mar
    ],
)
def test_asset_swap_spread_is_zero_at_the_curve_price(settle_dt):
    # A bond priced off the curve of the asset swap has a spread of zero, also when
    # it settles ex-dividend. The coupons go ex seven UK business days before the
    # coupon date, so the 7 Sep 2026 coupon goes ex on 26 Aug 2026.
    bond = Bond(
        Date(7, 3, 2020),
        Date(7, 3, 2035),
        0.04,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        ex_div_days=7,
        calendar_type=CalendarTypes.UNITED_KINGDOM,
    )
    curve = FlatDiscountCurve(settle_dt, 0.04)
    dirty_price = bond.dirty_price_from_discount_curve(settle_dt, curve)
    clean_price = dirty_price - bond.accrued_interest(settle_dt)

    asw = bond.asset_swap_spread(settle_dt, clean_price, curve)

    assert asw == pytest.approx(0.0, abs=1e-12)


########################################################################################


def test_asset_swap_spread_published_example():
    # Figure 2 of D. O'Kane, Introduction to Asset Swaps, Lehman Brothers, January
    # 2000: an annual 5.625% bond last paid a coupon on 20 May 1999 and settles on
    # 20 Oct 1999 at a full price of 104.047. The semi-annual ACT/365 floating side
    # pays its first coupon for the 31 days from settlement to 20 Nov 1999. The
    # published par asset swap spread is 52.40bp.
    settle_dt = Date(20, 10, 1999)
    flow_dts = [
        Date(20, 11, 1999),
        Date(20, 5, 2000),
        Date(20, 11, 2000),
        Date(20, 5, 2001),
        Date(20, 11, 2001),
        Date(20, 5, 2002),
    ]
    forward_libors = [0.02742, 0.03771, 0.03699, 0.04385, 0.04846, 0.05312]

    df_dts = [settle_dt] + flow_dts
    dfs = [1.0]
    for start_dt, end_dt, libor in zip(df_dts, flow_dts, forward_libors):
        dfs.append(dfs[-1] / (1.0 + libor * (end_dt - start_dt) / 365.0))
    curve = DiscountCurve(settle_dt, df_dts, np.array(dfs))

    bond = Bond(
        Date(20, 5, 1997),
        Date(20, 5, 2002),
        0.05625,
        FrequencyTypes.ANNUAL,
        DayCountTypes.THIRTY_360_BOND,
        calendar_type=CalendarTypes.NONE,
    )
    clean_price = 104.047 - 2.34375

    asw = bond.asset_swap_spread(
        settle_dt,
        clean_price,
        curve,
        DayCountTypes.ACT_365F,
        FrequencyTypes.SEMI_ANNUAL,
        CalendarTypes.NONE,
    )

    assert asw * 10000.0 == pytest.approx(52.40, abs=0.05)


########################################################################################


@pytest.mark.parametrize("float_freq_type", [FrequencyTypes.QUARTERLY, FrequencyTypes.ANNUAL])
@pytest.mark.parametrize(
    "settle_dt",
    [
        Date(15, 6, 2026),  # coupon date
        Date(16, 6, 2026),
        Date(15, 9, 2026),
        Date(14, 12, 2026),  # the day before a coupon date
    ],
)
def test_asset_swap_package_is_worth_par(settle_dt, float_freq_type):
    # The buyer of a par asset swap pays 100 for the bond and a swap that pays the
    # coupons and receives Ibor plus the spread from the settlement date. The swap
    # is valued here with SwapFloatLeg, at the spread of asset_swap_spread.
    bond = Bond(
        Date(15, 6, 2020),
        Date(15, 6, 2029),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    curve = FlatDiscountCurve(settle_dt, 0.04)
    clean_prices = np.array([90.0, 100.0, 110.0])

    asws = bond.asset_swap_spread(
        settle_dt,
        clean_prices,
        curve,
        swap_float_frequency_type=float_freq_type,
    )

    pv_par = 100.0 * curve.df(bond.payment_dts[-1])
    pv_coupons = bond.dirty_price_from_discount_curve(settle_dt, curve) - pv_par

    for clean_price, asw in zip(clean_prices, asws):
        float_leg = SwapFloatLeg(
            settle_dt,
            bond.maturity_dt,
            SwapTypes.RECEIVE,
            float(asw),
            float_freq_type,
            DayCountTypes.ACT_360,
            notional=100.0,
        )
        dirty_price = clean_price + bond.accrued_interest(settle_dt)
        package = dirty_price - pv_coupons + float_leg.value(settle_dt, curve, curve)

        assert package == pytest.approx(100.0, abs=1e-8)


########################################################################################


def test_asset_swap_spread_does_not_jump_on_a_coupon_date():
    # The paper above notes that accruing from settlement stops the spread from
    # jumping as we move through coupon dates.
    bond = Bond(
        Date(15, 6, 2020),
        Date(15, 6, 2029),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )

    asws = []
    for settle_dt in [Date(14, 12, 2026), Date(15, 12, 2026)]:
        curve = FlatDiscountCurve(settle_dt, 0.04)
        asws.append(bond.asset_swap_spread(settle_dt, 90.0, curve) * 10000.0)

    assert asws[1] == pytest.approx(asws[0], abs=1.0)


########################################################################################


@pytest.mark.parametrize(
    "anchor_dt",
    [
        Date(15, 9, 2026),  # settlement date
        Date(11, 9, 2026),  # trade date, two business days before settlement
        Date(15, 9, 2025),
    ],
)
def test_asset_swap_spread_when_the_curve_starts_before_settlement(anchor_dt):
    # Only the discounting after settlement matters to the spread. A flat curve
    # has the same discount factors from settlement wherever it starts, so the
    # spread must not depend on its anchor date.
    settle_dt = Date(15, 9, 2026)
    bond = Bond(
        Date(15, 6, 2020),
        Date(15, 6, 2029),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    curve = FlatDiscountCurve(anchor_dt, 0.04)

    # A bond priced off the curve has no spread over that curve
    curve_price = bond.clean_price_from_discount_curve(settle_dt, curve)
    asw = bond.asset_swap_spread(settle_dt, curve_price, curve)
    assert asw == pytest.approx(0.0, abs=1e-12)

    expected = bond.asset_swap_spread(settle_dt, 100.0, FlatDiscountCurve(settle_dt, 0.04))
    asw = bond.asset_swap_spread(settle_dt, 100.0, curve)
    assert asw == pytest.approx(expected, abs=1e-12)


########################################################################################


@pytest.mark.parametrize(
    "anchor_dt",
    [
        Date(15, 9, 2026),  # settlement date
        Date(11, 9, 2026),  # trade date, two business days before settlement
        Date(15, 9, 2025),
    ],
)
def test_z_spread_when_the_curve_starts_before_settlement(anchor_dt):
    settle_dt = Date(15, 9, 2026)
    bond = Bond(
        Date(15, 6, 2020),
        Date(15, 6, 2029),
        0.05,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )
    curve = FlatDiscountCurve(anchor_dt, 0.04)

    # A bond priced off the curve has no spread over that curve
    curve_price = bond.clean_price_from_discount_curve(settle_dt, curve)
    assert bond.z_spread(settle_dt, curve_price, curve) == pytest.approx(0.0, abs=1e-8)

    # On a flat curve at 4%, adding the spread gives a flat curve at 4% plus the spread
    z_spread = bond.z_spread(settle_dt, 100.0, curve)
    bumped_curve = FlatDiscountCurve(anchor_dt, 0.04 + z_spread)
    price = bond.clean_price_from_discount_curve(settle_dt, bumped_curve)
    assert price == pytest.approx(100.0, abs=1e-6)
    # Solved separately from the six coupons of 2.5 and the principal
    assert z_spread == pytest.approx(0.00931817, abs=1e-7)


########################################################################################

if __name__ == "__main__":
    test_z_spread_flat_curve()
    test_z_spread_actual_curve()
