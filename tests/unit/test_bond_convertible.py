# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.models.bond_convertible_bs_tree import value_convertible
from financepy.products.bonds.bond_convertible import BondConvertible
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve

maturity_dt = Date(15, 3, 2022)
coupon = 0.0575
freq_type = FrequencyTypes.SEMI_ANNUAL
start_convert_date = Date(31, 12, 2003)
conversion_ratio = 3.84615  # adjust for face

call_dts = [Date(20, 3, 2007), Date(15, 3, 2012), Date(15, 3, 2017)]
call_price = 1100
call_prices = np.array([call_price, call_price, call_price])

put_dts = [Date(20, 3, 2007), Date(15, 3, 2012), Date(15, 3, 2017)]

put_price = 90.0
put_prices = np.array([put_price, put_price, put_price])
accrual_basis = DayCountTypes.ACT_365F

bond = BondConvertible(
    maturity_dt,
    coupon,
    freq_type,
    start_convert_date,
    conversion_ratio,
    call_dts,
    call_prices,
    put_dts,
    put_prices,
    accrual_basis,
)

settle_dt = Date(31, 12, 2003)
stock_price = 28.5
stock_volatility = 0.370
dividend_dts = [
    Date(20, 3, 2007),
    Date(15, 3, 2008),
    Date(15, 3, 2009),
    Date(15, 3, 2010),
    Date(15, 3, 2011),
    Date(15, 3, 2012),
    Date(15, 3, 2013),
    Date(15, 3, 2014),
    Date(15, 3, 2015),
    Date(15, 3, 2016),
    Date(15, 3, 2017),
    Date(15, 3, 2018),
    Date(15, 3, 2019),
    Date(15, 3, 2020),
    Date(15, 3, 2021),
    Date(15, 3, 2022),
]
rate = 0.04

discount_curve = FlatDiscountCurve(settle_dt, rate, FrequencyTypes.CONTINUOUS)
credit_spread = 0.00
recovery_rate = 0.40

########################################################################################


def test_calls_or_puts():

    dividend_yields = [0.00] * 16

    num_steps_per_year = 5

    res = bond.value(
        settle_dt,
        stock_price,
        stock_volatility,
        dividend_dts,
        dividend_yields,
        discount_curve,
        credit_spread,
        recovery_rate,
        num_steps_per_year,
    )

    print(res)

    assert round(res["cbprice"], 4) == 202.6465
    assert round(res["bond"], 4) == 123.5343
    assert round(res["delta"], 4) == 3.4270
    assert round(res["gamma"], 4) == 0.0137
    assert round(res["theta"], 4) == -4.4748

    num_steps_per_year = 20
    res = bond.value(
        settle_dt,
        stock_price,
        stock_volatility,
        dividend_dts,
        dividend_yields,
        discount_curve,
        credit_spread,
        recovery_rate,
        num_steps_per_year,
    )

    print("==>", res)
    assert round(res["cbprice"], 4) == 202.5659
    assert round(res["bond"], 4) == 123.5343
    assert round(res["delta"], 4) == 3.4229
    assert round(res["gamma"], 4) == 0.0135
    assert round(res["theta"], 4) == 3.4604


########################################################################################


def test_dividends():

    dividend_yields = [0.02] * 16

    num_steps_per_year = 5
    res = bond.value(
        settle_dt,
        stock_price,
        stock_volatility,
        dividend_dts,
        dividend_yields,
        discount_curve,
        credit_spread,
        recovery_rate,
        num_steps_per_year,
    )

    print(res)

    assert round(res["cbprice"], 4) == 183.3088
    assert round(res["bond"], 4) == 123.5343
    assert round(res["delta"], 4) == 2.8224
    assert round(res["gamma"], 4) == 0.0245
    assert round(res["theta"], 4) == -5.1595

    num_steps_per_year = 20
    res = bond.value(
        settle_dt,
        stock_price,
        stock_volatility,
        dividend_dts,
        dividend_yields,
        discount_curve,
        credit_spread,
        recovery_rate,
        num_steps_per_year,
    )

    print(res)

    assert round(res["cbprice"], 4) == 183.4629
    assert round(res["bond"], 4) == 123.5343
    assert round(res["delta"], 4) == 2.8329
    assert round(res["gamma"], 4) == 0.0245
    assert round(res["theta"], 4) == 2.7554


########################################################################################
# When the issuer calls, the holder can still convert, so a call caps the value of
# holding the bond but never the conversion value. With no dividends the discounted
# stock price is a martingale, so a bond that converts on or after its call date
# is worth at least its conversion value today.


def _callable_convertible(start_convert_dt, call_dt):
    """Five year zero coupon bond converting into one share and callable at par."""

    return BondConvertible(
        Date(1, 1, 2030),
        0.0,
        FrequencyTypes.ANNUAL,
        start_convert_dt,
        1.0,
        [call_dt],
        np.array([100.0]),
        [],
        np.array([]),
        DayCountTypes.ACT_365F,
    )


@pytest.mark.parametrize("spot", [120.0, 150.0, 200.0])
def test_call_does_not_cap_conversion_on_the_call_date(spot):

    today = Date(1, 1, 2025)
    call_dt = Date(1, 1, 2026)
    convertible = _callable_convertible(call_dt, call_dt)

    curve = FlatDiscountCurve(today, 0.03)
    res = convertible.value(today, spot, 0.25, [], [], curve, 0.0, 0.40, 200)

    assert res["cbprice"] >= spot


@pytest.mark.parametrize("spot", [120.0, 150.0, 200.0])
def test_bond_callable_today_is_worth_its_conversion_value(spot):

    today = Date(1, 1, 2025)
    convertible = _callable_convertible(today, today)

    curve = FlatDiscountCurve(today, 0.03)
    res = convertible.value(today, spot, 0.25, [], [], curve, 0.0, 0.40, 200)

    assert res["cbprice"] == pytest.approx(spot)


########################################################################################
# The tree Greeks come from the nodes of its first two steps. A bond that cannot
# convert does not depend on the stock price, and a bond so deep in the money that
# it is worth its conversion value plus its coupons only loses the carry on those
# coupons as time passes with the stock price held fixed.


def _convertible(ratio):
    """Five year 4% annual coupon bond convertible from today with no calls or puts."""

    return BondConvertible(
        Date(1, 1, 2030),
        0.04,
        FrequencyTypes.ANNUAL,
        Date(1, 1, 2025),
        ratio,
        [],
        np.array([]),
        [],
        np.array([]),
        DayCountTypes.ACT_365F,
    )


def _value(convertible, spot, num_steps_per_year):
    today = Date(1, 1, 2025)
    curve = FlatDiscountCurve(today, 0.03)
    return convertible.value(today, spot, 0.25, [], [], curve, 0.0, 0.40, num_steps_per_year)


def test_bond_that_cannot_convert_has_no_gamma():

    res = _value(_convertible(0.0), 100.0, 50)

    assert res["delta"] == pytest.approx(0.0, abs=1e-12)
    assert res["gamma"] == pytest.approx(0.0, abs=1e-12)


def test_tree_gamma_matches_bumped_prices():

    convertible = _convertible(1.0)
    res = _value(convertible, 100.0, 100)
    up = _value(convertible, 105.0, 100)["cbprice"]
    down = _value(convertible, 95.0, 100)["cbprice"]

    bumped_gamma = (up - 2.0 * res["cbprice"] + down) / 25.0

    assert res["gamma"] == pytest.approx(bumped_gamma, rel=0.02)


def test_deep_in_the_money_theta_is_the_carry_on_the_coupons():

    res = _value(_convertible(1.0), 1000.0, 50)

    assert res["theta"] == pytest.approx(0.03 * (res["cbprice"] - 1000.0), abs=0.01)


@pytest.mark.parametrize(
    "flat_rate, volatility, spread, message",
    [
        (-0.05, 0.01, 0.0, "transition probabilities"),  # Negative up probability
        (0.0, 0.25155, 0.03125, "transition probabilities"),  # Down negative, up < 1
        (0.0, 0.25, 0.03125, "variance"),  # Volatility squared equals the hazard rate
        (0.0, 1e-16, 0.0, "variance"),
        (0.0, 0.0, 0.0, "variance"),
        (0.0, -0.2, 0.0, "volatility"),
        (0.0, np.nan, 0.0, "finite"),
        (0.0, np.inf, 0.0, "finite"),
    ],
)
def test_invalid_convertible_tree(flat_rate, volatility, spread, message):

    today = Date(1, 1, 2025)
    curve = FlatDiscountCurve(today, flat_rate)
    convertible = _convertible(1.0)

    with pytest.raises(FinError, match=message):
        convertible.value(today, 100.0, volatility, [], [], curve, spread, 0.5, 5)


########################################################################################
# Two events can map onto the same tree date: two contractual dates closer together
# than one tree step, or a call and a put on the same date. Mapping them onto the
# tree must not lose one of them, and the price must not depend on the order in
# which the dates are given.


def _tree_price(call_times=(), call_prices=(), put_times=(), put_prices=(), dividend_times=(), dividend_yields=()):
    """One year 2% bond convertible into two shares, on a four step tree."""

    return value_convertible(
        1.0,
        100.0,
        np.array([0.5]),
        np.array([0.02]),
        np.array(call_times, dtype=float),
        np.array(call_prices, dtype=float),
        np.array(put_times, dtype=float),
        np.array(put_prices, dtype=float),
        2.0,
        0.0,
        50.0,
        np.array([0.0, 1.0]),
        np.array([1.0, np.exp(-0.04)]),
        np.array(dividend_times, dtype=float),
        np.array(dividend_yields, dtype=float),
        0.30,
        0.01,
        0.40,
        4,
    )[0]


def test_two_call_dates_on_one_tree_date_use_the_cheaper_call():

    both = _tree_price([0.24, 0.26], [105.0, 120.0])
    reversed_order = _tree_price([0.26, 0.24], [120.0, 105.0])
    cheaper_only = _tree_price([0.24], [105.0])

    assert both == pytest.approx(reversed_order)
    assert both == pytest.approx(cheaper_only)


def test_two_put_dates_on_one_tree_date_use_the_dearer_put():

    both = _tree_price(put_times=[0.24, 0.26], put_prices=[200.0, 180.0])
    reversed_order = _tree_price(put_times=[0.26, 0.24], put_prices=[180.0, 200.0])
    dearer_only = _tree_price(put_times=[0.24], put_prices=[200.0])

    assert both == pytest.approx(reversed_order)
    assert both == pytest.approx(dearer_only)


def test_two_dividend_dates_on_one_tree_date_compose():

    both = _tree_price(dividend_times=[0.24, 0.26], dividend_yields=[0.02, 0.03])
    combined = _tree_price(dividend_times=[0.24], dividend_yields=[1.0 - 0.98 * 0.97])

    assert both == pytest.approx(combined)


def test_call_dates_one_day_apart_do_not_change_the_price():
    """Two call dates a day apart land on the same tree date at five steps a year.

    The issuer calls at the cheaper of the two, so the price matches the cheaper
    date on its own. Before the fix the later date overwrote the earlier one and
    the bond priced as if only the 130 call existed.
    """

    today = Date(1, 1, 2025)
    curve = FlatDiscountCurve(today, 0.03)

    def price(call_dts, call_prices):
        convertible = BondConvertible(
            Date(1, 1, 2030),
            0.04,
            FrequencyTypes.ANNUAL,
            Date(1, 1, 2025),
            1.0,
            call_dts,
            np.array(call_prices),
            [],
            np.array([]),
            DayCountTypes.ACT_365F,
        )
        return convertible.value(today, 120.0, 0.25, [], [], curve, 0.0, 0.40, 5)["cbprice"]

    both = price([Date(1, 1, 2026), Date(2, 1, 2026)], [110.0, 130.0])
    cheaper_only = price([Date(1, 1, 2026)], [110.0])

    assert both == pytest.approx(cheaper_only)


########################################################################################


def test_rolling_tree_delayed_conversion_and_non_flat_curve():
    """Verify delayed conversion lock-out and multi-interval flat-forward discounting."""
    t_mat = 5.0
    cpn_times = np.linspace(0.0, t_mat, 11)
    cpn_flows = np.full(11, 0.025)
    cpn_flows[0] = 0.0

    # Non-flat upward-sloping zero curve (multi-segment flat forward rates)
    zero_rates = np.array([0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.048, 0.05, 0.052, 0.054, 0.055])
    df_values = np.exp(-zero_rates * cpn_times)

    call_times = np.array([2.0, 3.0, 4.0])
    call_prices = np.array([105.0, 103.0, 101.0])
    put_times = np.array([3.0, 4.0])
    put_prices = np.array([95.0, 98.0])
    div_times = np.array([1.0, 2.0, 3.0, 4.0])
    div_yields = np.full(4, 0.02)

    # Immediate conversion vs conversion locked out until maturity (no optionality)
    res_imm = value_convertible(
        t_mat, 100.0, cpn_times, cpn_flows,
        call_times, call_prices, put_times, put_prices,
        2.5, 0.0, 50.0, cpn_times, df_values, div_times, div_yields,
        0.30, 0.015, 0.40, 100,
    )
    res_locked = value_convertible(
        t_mat, 100.0, cpn_times, cpn_flows,
        np.array([], dtype=float), np.array([], dtype=float),
        np.array([], dtype=float), np.array([], dtype=float),
        2.5, t_mat, 50.0, cpn_times, df_values, div_times, div_yields,
        0.30, 0.015, 0.40, 100,
    )
    res_mid = value_convertible(
        t_mat, 100.0, cpn_times, cpn_flows,
        call_times, call_prices, put_times, put_prices,
        2.5, 2.0, 50.0, cpn_times, df_values, div_times, div_yields,
        0.30, 0.015, 0.40, 100,
    )

    res_mid_nocall = value_convertible(
        t_mat, 100.0, cpn_times, cpn_flows,
        np.array([], dtype=float), np.array([], dtype=float),
        put_times, put_prices,
        2.5, 2.0, 50.0, cpn_times, df_values, div_times, div_yields,
        0.30, 0.015, 0.40, 100,
    )

    assert res_imm[0] > res_mid[0]
    assert res_mid_nocall[0] >= res_locked[0] - 1e-6
    assert res_imm[1] == pytest.approx(res_locked[1], rel=1e-10)

    # Verify grid interpolator matches _uinterpolate(FLAT_FWD_RATES) to machine precision
    from financepy.market.curves.interpolator import InterpTypes, _uinterpolate
    from financepy.models.bond_convertible_bs_tree import _interp_flat_fwd_grid

    grid_times = np.linspace(0.0, t_mat, 501)
    grid_dfs = np.empty(501, dtype=np.float64)
    _interp_flat_fwd_grid(grid_times, cpn_times, df_values, grid_dfs)
    for idx in range(0, 501):
        expected = _uinterpolate(grid_times[idx], cpn_times, df_values, InterpTypes.FLAT_FWD_RATES.value)
        assert grid_dfs[idx] == pytest.approx(expected, abs=1e-13)


def test_rolling_tree_high_step_count_convergence():
    """Verify high step counts remain accurate, smooth, and fast."""
    today = Date(1, 1, 2025)
    maturity = Date(1, 1, 2030)
    curve = FlatDiscountCurve(today, 0.04, FrequencyTypes.CONTINUOUS)
    bond = BondConvertible(
        maturity, 0.05, FrequencyTypes.SEMI_ANNUAL, today, 2.5,
        [Date(1, 1, 2027), Date(1, 1, 2028), Date(1, 1, 2029)],
        np.array([105.0, 103.0, 101.0]),
        [Date(1, 1, 2028), Date(1, 1, 2029)],
        np.array([95.0, 98.0]),
        DayCountTypes.ACT_365F,
    )
    div_dts = [Date(1, 1, 2026), Date(1, 1, 2027), Date(1, 1, 2028), Date(1, 1, 2029)]
    div_yields = np.full(4, 0.02)

    v_200 = bond.value(today, 50.0, 0.30, div_dts, div_yields, curve, 0.015, 0.40, 200)
    v_500 = bond.value(today, 50.0, 0.30, div_dts, div_yields, curve, 0.015, 0.40, 500)

    assert v_500["cbprice"] == pytest.approx(v_200["cbprice"], abs=0.05)
    assert v_500["delta"] == pytest.approx(v_200["delta"], abs=0.01)
    assert v_500["gamma"] == pytest.approx(v_200["gamma"], abs=0.002)
    assert v_500["bond"] == pytest.approx(v_200["bond"], abs=1e-3)



@pytest.mark.parametrize(
    "accrual_dc_type", [DayCountTypes.ACT_ACT_ICMA, DayCountTypes.ACT_365L]
)
def test_value_with_day_counts_that_need_the_frequency(accrual_dc_type):
    """ACT/ACT ICMA and ACT/365L read the coupon frequency type."""

    today = Date(1, 1, 2025)
    curve = FlatDiscountCurve(today, 0.03)

    def price(dc_type):
        convertible = BondConvertible(
            Date(1, 1, 2030),
            0.04,
            FrequencyTypes.SEMI_ANNUAL,
            Date(1, 1, 2025),
            1.0,
            [],
            np.array([]),
            [],
            np.array([]),
            dc_type,
        )
        return convertible.value(today, 120.0, 0.25, [], [], curve, 0.0, 0.40, 5)["cbprice"]

    assert price(accrual_dc_type) == pytest.approx(price(DayCountTypes.ACT_365F))
