# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from math import exp

import numpy as np
import pytest

from financepy.products.bonds.bond_portfolio import BondPortfolio
from financepy.products.bonds.bond import Bond
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes

settle_dt = Date(19, 9, 2012)

########################################################################################


def test_1():

    dc_type = DayCountTypes.THIRTY_360_BOND
    maturity_dt = Date(7, 3, 2013)
    coupon = 0.045
    clean_price = 101.99500000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.001500
    assert round(ytm * 100, 4) == 0.2203


########################################################################################


def test_2():

    dc_type = DayCountTypes.THIRTY_360_BOND
    maturity_dt = Date(7, 3, 2013)
    coupon = 0.045
    clean_price = 101.99500000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.001500
    assert round(ytm * 100, 4) == 0.2203


########################################################################################


def test_3():

    dc_type = DayCountTypes.THIRTY_E_360
    maturity_dt = Date(27, 9, 2013)
    coupon = 0.080000
    clean_price = 107.92000000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0382
    assert round(ytm * 100, 4) == 0.2380


########################################################################################


def test_4():

    dc_type = DayCountTypes.THIRTY_E_360_ISDA
    maturity_dt = Date(7, 3, 2014)
    coupon = 0.022500
    clean_price = 102.9750

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0008
    assert round(ytm * 100, 4) == 0.2172


########################################################################################


def test_5():

    dc_type = DayCountTypes.THIRTY_E_PLUS_360
    maturity_dt = Date(7, 9, 2014)
    coupon = 0.0500000000
    clean_price = 109.35500000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0017
    assert round(ytm * 100, 4) == 0.2297


########################################################################################


def test_6():

    dc_type = DayCountTypes.ACT_ACT_ISDA
    maturity_dt = Date(22, 1, 2015)
    coupon = 0.0275000000
    clean_price = 105.62500000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0044
    assert round(ytm * 100, 4) == 0.3334


########################################################################################


def test_7():

    dc_type = DayCountTypes.ACT_ACT_ICMA
    maturity_dt = Date(7, 9, 2015)
    coupon = 0.0475000000
    clean_price = 112.98000000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0016
    assert round(ytm * 100, 4) == 0.3485


########################################################################################


def test_8():

    dc_type = DayCountTypes.ACT_365F
    maturity_dt = Date(7, 12, 2015)
    coupon = 0.0800000000
    clean_price = 124.47000000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0228
    assert round(ytm * 100, 4) == 0.3405


########################################################################################


def test_9():

    dc_type = DayCountTypes.ACT_360
    maturity_dt = Date(22, 1, 2016)
    coupon = 0.0200000000
    clean_price = 104.98000000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0033
    assert round(ytm * 100, 4) == 0.4930


########################################################################################


def test_10():

    dc_type = DayCountTypes.ACT_365L
    maturity_dt = Date(7, 9, 2016)
    coupon = 0.0400000000
    clean_price = 113.49500000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 4) == 0.0013
    assert round(ytm * 100, 4) == 0.5559


########################################################################################


def test_11():

    dc_type = DayCountTypes.ACT_360
    maturity_dt = Date(25, 8, 2017)
    coupon = 0.0875000000
    clean_price = 138.57000000

    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    freq_type = FrequencyTypes.SEMI_ANNUAL
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)

    ytm = bond.yield_to_maturity(settle_dt, clean_price)
    assert round(bond.accrued_int, 3) == 0.006
    assert round(ytm * 100, 4) == 0.7639


########################################################################################


def _portfolio_bonds():
    issue = Date(15, 1, 2024)
    dc = DayCountTypes.ACT_ACT_ICMA
    return [
        Bond(issue, Date(15, 1, 2025), 0.04, FrequencyTypes.ANNUAL, dc),
        Bond(issue, Date(15, 1, 2026), 0.06, FrequencyTypes.SEMI_ANNUAL, dc),
    ]


@pytest.mark.parametrize("rate", [0.04, -0.005])
def test_portfolio_cash_flow_moments(rate):
    curve = FlatDiscountCurve(Date(15, 1, 2024), rate)
    settlement = Date(15, 10, 2024)

    # The July 2024 coupon has passed. In January 2025 the first bond
    # pays 208 and the second pays its semi-annual coupon of 15.
    payments = [Date(15, 1, 2025), Date(15, 7, 2025), Date(15, 1, 2026)]
    times = [(dt - settlement) / 365.0 for dt in payments]
    values = [cf * exp(-rate * t) for cf, t in zip([223, 15, 515], times)]
    price = sum(values)
    duration = sum(t * v for t, v in zip(times, values)) / price
    convexity = sum(t**2 * v for t, v in zip(times, values)) / price

    for scale in (1, 10):
        portfolio = BondPortfolio(_portfolio_bonds(), scale * np.array([200, 500]))
        actual = portfolio.dirty_price_from_discount_curve(settlement, curve)
        assert actual == pytest.approx(scale * price, rel=1e-12)
        # A 1 bp central difference has O(h^2) error. The second
        # difference also amplifies price round-off by 1/h^2.
        assert portfolio.effective_duration(settlement, curve) == pytest.approx(duration, abs=1e-8)
        assert portfolio.convexity(settlement, curve) == pytest.approx(convexity, abs=1e-7)


def test_single_bond_portfolio_on_non_flat_curve():
    settlement = Date(15, 10, 2024)
    maturity = Date(15, 1, 2025)
    curve = DiscountCurve(settlement, [Date(15, 11, 2024), maturity], [0.997, 0.98])
    portfolio = BondPortfolio([_portfolio_bonds()[0]], [100])
    time = (maturity - settlement) / 365.0

    assert portfolio.dirty_price_from_discount_curve(settlement, curve) == pytest.approx(104 * 0.98)
    assert portfolio.effective_duration(settlement, curve) == pytest.approx(time, abs=1e-8)
    assert portfolio.convexity(settlement, curve) == pytest.approx(time**2, abs=1e-7)


def test_portfolio_settlement_limits():
    bond = _portfolio_bonds()[0]
    portfolio = BondPortfolio([bond], [200])
    curve = FlatDiscountCurve(Date(15, 10, 2024), 0.04)

    assert portfolio.dirty_price_from_discount_curve(bond.maturity_dt, curve) == pytest.approx(208)
    with pytest.raises(FinError):
        portfolio.dirty_price_from_discount_curve(Date(14, 10, 2024), curve)
    with pytest.raises(FinError):
        portfolio.dirty_price_from_discount_curve(Date(16, 1, 2025), curve)


def test_portfolio_rejects_invalid_positions():
    bonds = _portfolio_bonds()
    with pytest.raises(FinError):
        BondPortfolio([], [])
    with pytest.raises(FinError):
        BondPortfolio(bonds, [100])
    with pytest.raises(FinError):
        BondPortfolio([object()], [100])
    for faces in ([100, np.nan], [np.inf, 100], [100, "invalid"], [True, 1], np.ones((2, 1))):
        with pytest.raises(FinError):
            BondPortfolio(bonds, faces)


@pytest.mark.parametrize("faces", [[0, 0], [100, -100], [100, -100 + 1e-11]])
def test_zero_or_nearly_zero_portfolio_value(faces):
    bond = _portfolio_bonds()[0]
    portfolio = BondPortfolio([bond, bond], faces)
    settlement = Date(15, 10, 2024)
    curve = FlatDiscountCurve(settlement, 0.04)

    assert portfolio.dirty_price_from_discount_curve(settlement, curve) == pytest.approx(0, abs=2e-11)
    with pytest.raises(FinError, match="zero"):
        portfolio.effective_duration(settlement, curve)
    with pytest.raises(FinError, match="zero"):
        portfolio.convexity(settlement, curve)
