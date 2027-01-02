# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import datetime as dt
import os

import numpy as np
import pandas as pd
import pytest

import financepy.market.curves.bond_bootstrap_discount_curve as bond_curve_mod
from financepy.products.bonds.bond import Bond
from financepy.market.curves.bond_bootstrap_discount_curve import (
    BondBootstrapDiscountCurve,
    _f_fast,
)
from financepy.market.curves.interpolator import InterpTypes
from financepy.utils.date import Date, from_datetime
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes

path = os.path.join(os.path.dirname(__file__), "./data/gilt_bond_prices.txt")
bond_dataframe = pd.read_csv(path, sep="\t")
bond_dataframe["mid"] = 0.5 * (bond_dataframe["bid"] + bond_dataframe["ask"])

freq_type = FrequencyTypes.SEMI_ANNUAL
dc_type = DayCountTypes.ACT_ACT_ICMA
settle_dt = Date(19, 9, 2012)

bonds = []
clean_prices = []
interp_type = InterpTypes.FLAT_FWD_RATES

for _, bond_row in bond_dataframe.iterrows():

    date_string = bond_row["maturity"]
    mat_date_time = dt.datetime.strptime(date_string, "%d-%b-%y")
    maturity_dt = from_datetime(mat_date_time)
    issue_dt = Date(maturity_dt.d, maturity_dt.m, 2000)
    coupon = bond_row["coupon"] / 100.0
    clean_price = bond_row["mid"]
    bond = Bond(issue_dt, maturity_dt, coupon, freq_type, dc_type)
    bonds.append(bond)
    clean_prices.append(clean_price)

    bond_curve = BondBootstrapDiscountCurve(
        settle_dt, bonds, clean_prices, interp_type)

########################################################################################


def test_zero_curve():

    maturity_dt = Date(7, 3, 2013)
    zero_rate = bond_curve.zero_rate(maturity_dt)
    assert round(zero_rate, 4) == 0.0022

    maturity_dt = Date(7, 9, 2019)
    zero_rate = bond_curve.zero_rate(maturity_dt)
    assert round(zero_rate, 4) == 0.0129

    maturity_dt = Date(22, 1, 2060)
    zero_rate = bond_curve.zero_rate(maturity_dt)
    assert round(zero_rate, 4) == 0.0357


########################################################################################


def _build_negative_yield_bonds():
    anchor_dt = Date(15, 6, 2020)
    specs = [
        (Date(15, 6, 2021), 0.01, 101.51),
        (Date(15, 6, 2022), 0.01, 103.04),
        (Date(15, 6, 2024), 0.01, 106.17),
        (Date(15, 6, 2027), 0.01, 111.00),
        (Date(15, 6, 2030), 0.01, 116.00),
    ]
    bonds = []
    prices = []
    for maturity_dt, coupon, clean_price in specs:
        bond = Bond(
            anchor_dt,
            maturity_dt,
            coupon,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
        )
        bonds.append(bond)
        prices.append(clean_price)
    return anchor_dt, bonds, prices


NON_LOCAL_INTERPOLATORS = [
    InterpTypes.FINCUBIC_ZERO_RATES,
    InterpTypes.NATCUBIC_ZERO_RATES,
    InterpTypes.NATCUBIC_LOG_DISCOUNT,
    InterpTypes.PCHIP_ZERO_RATES,
    InterpTypes.PCHIP_LOG_DISCOUNT,
    InterpTypes.TENSION_ZERO_RATES,
    InterpTypes.MONOTONE_CONVEX,
]


@pytest.mark.parametrize("interp_type", NON_LOCAL_INTERPOLATORS)
def test_negative_yield_bond_curve_non_local_interpolators(interp_type):
    anchor_dt, bonds, prices = _build_negative_yield_bonds()

    curve = BondBootstrapDiscountCurve(
        anchor_dt,
        bonds,
        prices,
        interp_type=interp_type,
        check_refit_flag=True,
    )

    for bond, mkt_price in zip(bonds, prices):
        model_price = bond.clean_price_from_discount_curve(anchor_dt, curve)
        assert model_price == pytest.approx(mkt_price, abs=1e-6)
        assert curve.df(bond.maturity_dt) > 1.0
        assert curve.zero_rate(bond.maturity_dt) < 0.0


def test_negative_yield_bond_curve_slow_least_squares_path(monkeypatch):
    anchor_dt, bonds, prices = _build_negative_yield_bonds()
    monkeypatch.setattr(bond_curve_mod, "FAST", False)

    curve = BondBootstrapDiscountCurve(
        anchor_dt,
        bonds,
        prices,
        interp_type=InterpTypes.NATCUBIC_LOG_DISCOUNT,
        check_refit_flag=True,
    )

    for bond, mkt_price in zip(bonds, prices):
        model_price = bond.clean_price_from_discount_curve(anchor_dt, curve)
        assert model_price == pytest.approx(mkt_price, abs=1e-6)
        assert curve.df(bond.maturity_dt) > 1.0


@pytest.mark.parametrize("bad_df", [0.0, -0.05, np.nan, np.inf])
def test_fast_objective_guards_non_positive_df(bad_df):
    anchor_dt, bonds, prices = _build_negative_yield_bonds()
    curve = BondBootstrapDiscountCurve(
        anchor_dt,
        bonds,
        prices,
        interp_type=InterpTypes.FLAT_FWD_RATES,
    )
    val = _f_fast(bad_df, curve, 0, prices[0])
    assert np.isfinite(val)
    assert val == 1.0e10


