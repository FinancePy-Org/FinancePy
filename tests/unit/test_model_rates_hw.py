# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.utils.global_vars import G_DAYS_IN_YEAR
from financepy.models.hw_tree import HWTree, HWEuropeanCalcTypes
from financepy.utils.date import Date
from financepy.utils.global_types import ExerciseTypes

########################################################################################


def test_hull_white_example_two():

    # HULL BOOK ZERO COUPON BOND EXAMPLE 28.1 SEE TABLE 28.3
    # Replication may not be exact as I am using dates rather than times

    zero_days = [
        0,
        3,
        31,
        62,
        94,
        185,
        367,
        731,
        1096,
        1461,
        1826,
        2194,
        2558,
        2922,
        3287,
        3653,
    ]

    zero_rates = [
        5.0,
        5.01772,
        4.98282,
        4.97234,
        4.96157,
        4.99058,
        5.09389,
        5.79733,
        6.30595,
        6.73464,
        6.94816,
        7.08807,
        7.27527,
        7.30852,
        7.39790,
        7.49015,
    ]

    times = np.array(zero_days) / 365.0
    zeros = np.array(zero_rates) / 100.0
    dfs = np.exp(-zeros * times)

    start_dt = Date(1, 12, 2019)
    sigma = 0.01
    a = 0.1
    strike = 63.0
    face = 100.0

    expiry_dt = start_dt.add_tenor("3Y")
    maturity_dt = start_dt.add_tenor("9Y")

    t_exp = (expiry_dt - start_dt) / G_DAYS_IN_YEAR
    t_mat = (maturity_dt - start_dt) / G_DAYS_IN_YEAR

    num_time_steps = None
    model = HWTree(sigma, a, num_time_steps)
    v_anal = model.option_on_zcb(t_exp, t_mat, strike, face, times, dfs)

    num_time_steps = 200

    model = HWTree(sigma, a, num_time_steps)
    model.build_tree(t_exp, times, dfs)
    v_tree1 = model.option_on_zero_cpn_bond_tree(t_exp, t_mat, strike, face)

    model = HWTree(sigma, a, num_time_steps + 1)
    model.build_tree(t_exp, times, dfs)
    v_tree2 = model.option_on_zero_cpn_bond_tree(t_exp, t_mat, strike, face)

    v_tree_call = (v_tree1[0] + v_tree2[0]) / 2.0
    v_tree_put = (v_tree1[1] + v_tree2[1]) / 2.0

    assert round(v_tree_call, 4) == 1.0450
    assert round(v_anal[0], 4) == 1.0448
    assert round(v_tree_put, 4) == 1.8237
    assert round(v_anal[1], 4) == 1.8239


@pytest.mark.parametrize("t_exp", [2.0, 3.0])
def test_hw_expiry_only_bond_option_expiry_on_coupon_date(t_exp):
    """The coupon paid on the expiry date is not part of the clean price at
    expiry, so EXPIRY_ONLY must agree with Jamshidian."""

    dts = np.linspace(0, 12, 97)
    dfs = np.exp(-0.04 * dts)
    cpn_times = np.arange(0.0, 10.01, 0.5)
    cpn_amounts = np.full(len(cpn_times), 0.03)
    cpn_amounts[0] = 0.0

    prices = {}
    for calc_type in (HWEuropeanCalcTypes.JAMSHIDIAN, HWEuropeanCalcTypes.EXPIRY_ONLY):
        model = HWTree(0.01, 0.1, 288, calc_type)
        model.build_tree(10.5, dts, dfs)
        prices[calc_type] = model.bond_option(
            t_exp, 100.0, 100.0, cpn_times, cpn_amounts, ExerciseTypes.EUROPEAN
        )

    jam = prices[HWEuropeanCalcTypes.JAMSHIDIAN]
    exp_only = prices[HWEuropeanCalcTypes.EXPIRY_ONLY]
    assert abs(exp_only[0] - jam[0]) < 0.05
    assert abs(exp_only[1] - jam[1]) < 0.02


def test_hw_expiry_only_bond_option_expiry_at_maturity():
    """No flow is left after expiry: the bond is worth par, so a strike 100
    option on it is worth about nothing and must not raise."""

    dts = np.linspace(0, 12, 97)
    dfs = np.exp(-0.04 * dts)
    cpn_times = np.arange(0.0, 10.01, 0.5)
    cpn_amounts = np.full(len(cpn_times), 0.03)
    cpn_amounts[0] = 0.0

    model = HWTree(0.01, 0.1, 288, HWEuropeanCalcTypes.EXPIRY_ONLY)
    model.build_tree(10.5, dts, dfs)
    call, put = model.bond_option(
        10.0, 100.0, 100.0, cpn_times, cpn_amounts, ExerciseTypes.EUROPEAN
    )
    assert abs(call) < 0.01
    assert abs(put) < 0.01
