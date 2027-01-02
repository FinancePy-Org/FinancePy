# Copyright (C) 2018-2026 Dominic O'Kane

"""Direct tests of the tree rollback routines in
financepy.models.fixed_to_floating_tree, without the BondFixedToFloating
product class."""

import numpy as np
import pytest

from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.fixed_to_floating_tree import (
    fixed_to_floating_binomial_tree,
    fixed_to_floating_trinomial_tree,
    value_fixed_to_floating_tree,
    zcb_binomial_tree,
    zcb_trinomial_tree,
)
from financepy.models.hw_tree import HWTree
from financepy.utils.error import FinError

RATE = 0.04
T_MAT = 5.0
EMPTY = np.array([], dtype=float)


def _flat_dfs(t_mat=T_MAT, rate=RATE):
    df_times = np.linspace(0.0, t_mat + 1.0, 61)
    return df_times, np.exp(-rate * df_times)


def _models(num_time_steps=100):
    return [
        HWTree(0.01, 0.05, num_time_steps),
        BKTree(0.20, 0.05, num_time_steps),
        BDTTree(0.20, num_time_steps),
    ]


def _annual_fixed_flows(cpn, t_mat=T_MAT):
    times = np.arange(1.0, t_mat + 0.5, 1.0)
    return times, np.full(len(times), cpn)


def _quarterly_float_periods(t_start, t_mat=T_MAT):
    starts = np.arange(t_start, t_mat - 1e-9, 0.25)
    ends = starts + 0.25
    return starts, ends, np.full(len(starts), 0.25)


########################################################################################


@pytest.mark.parametrize("model_type", [HWTree, BKTree])
def test_trinomial_zcb_reprices_the_curve(model_type):
    """At the root of a calibrated tree, the price of a zero-coupon bond that
    pays 1 at step n is the discount factor of the curve at that step."""

    df_times, df_values = _flat_dfs()
    sigma = 0.01 if model_type is HWTree else 0.20
    model = model_type(sigma, 0.05, 50)
    model.build_tree(T_MAT, df_times, df_values)
    r_t = model.r_t if model_type is HWTree else model.rt
    j_max = (r_t.shape[1] - 1) // 2

    for n in (1, 10, 25, 50):
        z = zcb_trinomial_tree(0, n, j_max, model.pu, model.pm, model.pd, r_t, model.dt)
        expected = np.exp(-RATE * model.tree_times[n])
        assert z[j_max] == pytest.approx(expected, rel=1e-6)


def test_binomial_zcb_reprices_the_curve():
    df_times, df_values = _flat_dfs()
    model = BDTTree(0.20, 50)
    model.build_tree(T_MAT, df_times, df_values)

    for n in (1, 10, 25, 50):
        z = zcb_binomial_tree(0, n, model.rt, model._dt)
        expected = np.exp(-RATE * model._tree_times[n])
        assert z[0] == pytest.approx(expected, rel=1e-6)


def test_zcb_is_one_at_its_maturity_step():
    df_times, df_values = _flat_dfs()
    model = HWTree(0.01, 0.05, 20)
    model.build_tree(T_MAT, df_times, df_values)
    j_max = (model.r_t.shape[1] - 1) // 2
    z = zcb_trinomial_tree(7, 7, j_max, model.pu, model.pm, model.pd, model.r_t, model.dt)
    assert np.all(z == 1.0)


########################################################################################


@pytest.mark.parametrize("model", _models(), ids=["HW", "BK", "BDT"])
def test_fixed_flows_match_discounted_cash_flows(model):
    """With only known coupons and no options, both values are the sum of the
    discounted cash flows, with the credit spread added to the rate."""

    df_times, df_values = _flat_dfs()
    cpn_times, cpn_flows = _annual_fixed_flows(0.05)
    spread = 0.01

    v_opt, v_pure = value_fixed_to_floating_tree(
        model,
        T_MAT,
        df_times,
        df_values,
        cpn_times,
        cpn_flows,
        EMPTY,
        EMPTY,
        EMPTY,
        0.0,
        EMPTY,
        EMPTY,
        EMPTY,
        EMPTY,
        100.0,
        spread,
    )

    disc = np.exp(-(RATE + spread) * cpn_times)
    expected = 100.0 * (np.sum(cpn_flows * disc) + disc[-1])
    assert v_pure == pytest.approx(expected, abs=1e-4)
    assert v_opt == pytest.approx(v_pure, abs=1e-10)


@pytest.mark.parametrize("model", _models(), ids=["HW", "BK", "BDT"])
def test_floating_rate_note_prices_at_par(model):
    """A note that pays the reference rate with no margin and no credit
    spread, resetting today, is worth its face value on any calibrated tree."""

    df_times, df_values = _flat_dfs()
    starts, ends, alphas = _quarterly_float_periods(0.0)

    v_opt, v_pure = value_fixed_to_floating_tree(
        model,
        T_MAT,
        df_times,
        df_values,
        EMPTY,
        EMPTY,
        starts,
        ends,
        alphas,
        0.0,
        EMPTY,
        EMPTY,
        EMPTY,
        EMPTY,
    )

    assert v_pure == pytest.approx(100.0, abs=1e-6)
    assert v_opt == pytest.approx(v_pure, abs=1e-10)


@pytest.mark.parametrize("model", _models(), ids=["HW", "BK", "BDT"])
def test_call_and_put_bound_the_bond(model):
    """A call at par lowers the value of a bond that trades above par, and a
    put above its value raises it."""

    df_times, df_values = _flat_dfs()
    cpn_times, cpn_flows = _annual_fixed_flows(0.05, 2.0)
    starts, ends, alphas = _quarterly_float_periods(2.0)
    exercise_times = np.array([2.0, 3.0, 4.0])
    call_prices = np.full(3, 100.0)
    put_prices = np.full(3, 106.0)

    common = (
        model,
        T_MAT,
        df_times,
        df_values,
        cpn_times,
        cpn_flows,
        starts,
        ends,
        alphas,
        0.01,
    )
    v_call, pure = value_fixed_to_floating_tree(
        *common, exercise_times, call_prices, EMPTY, EMPTY
    )
    v_put, pure_put = value_fixed_to_floating_tree(
        *common, EMPTY, EMPTY, exercise_times, put_prices
    )

    assert pure_put == pytest.approx(pure, abs=1e-10)
    assert v_call < pure
    assert v_put > pure


def test_value_uses_the_rollback_of_the_tree_type():
    """value_fixed_to_floating_tree averages the rollbacks on trees of N and
    N + 1 steps, and leaves the model with N steps."""

    df_times, df_values = _flat_dfs()
    cpn_times, cpn_flows = _annual_fixed_flows(0.05, 2.0)
    starts, ends, alphas = _quarterly_float_periods(2.0)
    flows = (cpn_times, cpn_flows, starts, ends, starts, ends, alphas, 0.01)
    options = (np.array([3.0]), np.array([100.0]), EMPTY, EMPTY, 100.0, 0.005)
    wrapper_flows = (cpn_times, cpn_flows, starts, ends, alphas, 0.01)

    hw = HWTree(0.01, 0.05, 40)
    value = value_fixed_to_floating_tree(
        hw, T_MAT, df_times, df_values, *wrapper_flows, *options
    )
    assert hw.num_time_steps == 40

    results = []
    for num_time_steps in (40, 41):
        tree = HWTree(0.01, 0.05, num_time_steps)
        tree.build_tree(T_MAT, df_times, df_values)
        results.append(
            fixed_to_floating_trinomial_tree(
                *flows,
                *options,
                T_MAT,
                tree.pu,
                tree.pm,
                tree.pd,
                tree.r_t,
                tree.dt,
                tree.tree_times,
                tree.df_times,
                tree.dfs,
            )
        )
    expected = 0.5 * (np.array(results[0]) + np.array(results[1]))
    assert value == pytest.approx(tuple(expected), abs=1e-12)

    bdt = BDTTree(0.20, 40)
    value = value_fixed_to_floating_tree(
        bdt, T_MAT, df_times, df_values, *wrapper_flows, *options
    )
    assert bdt.num_time_steps == 40
    results = []
    for num_time_steps in (40, 41):
        tree = BDTTree(0.20, num_time_steps)
        tree.build_tree(T_MAT, df_times, df_values)
        results.append(
            fixed_to_floating_binomial_tree(
                *flows,
                *options,
                T_MAT,
                tree.rt,
                tree._dt,
                tree._tree_times,
                tree._df_times,
                tree._df_values,
            )
        )
    expected = 0.5 * (np.array(results[0]) + np.array(results[1]))
    assert value == pytest.approx(tuple(expected), abs=1e-12)


def test_unknown_model_raises():
    df_times, df_values = _flat_dfs()
    with pytest.raises(FinError, match="Unknown model type"):
        value_fixed_to_floating_tree(
            object(),
            T_MAT,
            df_times,
            df_values,
            EMPTY,
            EMPTY,
            EMPTY,
            EMPTY,
            EMPTY,
            0.0,
            EMPTY,
            EMPTY,
            EMPTY,
            EMPTY,
        )


########################################################################################


def _sloped_dfs(t_mat=T_MAT):
    """Discount factors of a curve whose zero rate rises from 3% to 5%."""
    df_times = np.linspace(0.0, t_mat + 1.0, 121)
    zero_rates = 0.03 + 0.02 * df_times / (t_mat + 1.0)
    return df_times, np.exp(-zero_rates * df_times)


def _curve_df(dfs, t):
    """Discount factor of the curve (flat forward rates between its times)."""
    return np.exp(np.interp(t, dfs[0], np.log(dfs[1])))


def _value(
    model,
    floats=(EMPTY, EMPTY, EMPTY),
    fixed=(EMPTY, EMPTY),
    calls=(EMPTY, EMPTY),
    puts=(EMPTY, EMPTY),
    margin=0.0,
    index=(None, None),
    dfs=None,
):
    df_times, df_values = _flat_dfs() if dfs is None else dfs
    return value_fixed_to_floating_tree(
        model,
        T_MAT,
        df_times,
        df_values,
        *fixed,
        *floats,
        margin,
        *calls,
        *puts,
        100.0,
        0.0,
        *index,
    )


@pytest.mark.parametrize("model", _models(), ids=["HW", "BK", "BDT"])
def test_floating_periods_off_the_tree_steps_keep_their_forward_value(model):
    """On a sloped curve, floating periods whose start, payment and index
    dates are not on tree steps, and whose index dates differ from the
    payment dates, are worth their forward value with no options."""

    dfs = _sloped_dfs()
    starts = np.arange(0.013, T_MAT - 0.2, 0.25)
    ends = starts + 0.251
    ends[-1] = T_MAT
    index_starts = starts - 0.004
    index_ends = ends - 0.006
    alphas = np.full(len(starts), 0.2528)
    margin = 0.012

    _, v_pure = _value(
        model,
        floats=(starts, ends, alphas),
        margin=margin,
        index=(index_starts, index_ends),
        dfs=dfs,
    )

    index_growth = _curve_df(dfs, index_starts) / _curve_df(dfs, index_ends)
    fwd = np.sum(_curve_df(dfs, ends) * (index_growth - 1.0 + margin * alphas))
    assert v_pure == pytest.approx(100.0 * (fwd + _curve_df(dfs, T_MAT)), abs=1e-6)


@pytest.mark.parametrize("model", _models(), ids=["HW", "BK", "BDT"])
def test_exercise_inside_a_floating_period_raises(model):
    """The whole floating coupon is valued at the reset, so a call between
    reset and payment would keep a coupon that the holder does not get."""

    starts, ends, alphas = _quarterly_float_periods(0.0)
    with pytest.raises(FinError, match="inside a floating coupon period"):
        _value(model, floats=(starts, ends, alphas), calls=(np.array([1.1]), np.array([100.0])))
    with pytest.raises(FinError, match="inside a floating coupon period"):
        _value(model, floats=(starts, ends, alphas), puts=(np.array([2.6]), np.array([100.0])))

    # On a coupon date it is fine
    v_opt, v_pure = _value(
        model, floats=(starts, ends, alphas), calls=(np.array([1.0]), np.array([99.0]))
    )
    assert v_opt < v_pure


@pytest.mark.parametrize("model_type", [HWTree, BDTTree])
def test_tree_too_coarse_for_the_schedule_raises(model_type):
    def coarse():
        return HWTree(0.01, 0.05, 10) if model_type is HWTree else BDTTree(0.20, 10)

    # Monthly floating periods on a tree with steps of about half a year
    starts = np.arange(0.0, T_MAT - 1e-9, 1.0 / 12.0)
    ends = starts + 1.0 / 12.0
    alphas = np.full(len(starts), 1.0 / 12.0)
    with pytest.raises(FinError, match="same tree time step"):
        _value(coarse(), floats=(starts, ends, alphas))

    # A single floating period shorter than one step
    with pytest.raises(FinError, match="starts and ends on the same tree time step"):
        _value(coarse(), floats=(np.array([1.0]), np.array([1.1]), np.array([0.1])))

    # Two call dates, or two put dates, on one step
    two = (np.array([2.0, 2.05]), np.array([100.0, 100.0]))
    with pytest.raises(FinError, match="Two call dates"):
        _value(coarse(), calls=two)
    with pytest.raises(FinError, match="Two put dates"):
        _value(coarse(), puts=two)

    # A coupon paid after a call date but on the same step would be received
    # on exercise
    fixed = _annual_fixed_flows(0.05)
    with pytest.raises(FinError, match="coupon paid after an exercise date"):
        _value(coarse(), fixed=fixed, calls=(np.array([0.95]), np.array([100.0])))

    # With enough steps all of these are accepted
    fine = HWTree(0.01, 0.05, 200) if model_type is HWTree else BDTTree(0.20, 200)
    _value(fine, floats=(starts, ends, alphas))
    _value(fine, fixed=fixed, calls=(np.array([0.95, 2.0, 2.05]), np.full(3, 100.0)))


@pytest.mark.parametrize("model", _models(200), ids=["HW", "BK", "BDT"])
def test_certain_exercise_pays_the_dirty_price_on_the_exercise_date(model):
    """A call far below the bond's value is exercised for sure on its date,
    so the value is the dirty call price and the coupons before it,
    discounted from their own dates, even when the date is not a tree step."""

    dfs = _sloped_dfs()
    fixed = _annual_fixed_flows(0.05)
    t_call, dirty_call = 1.37, 80.0 + 1.85

    calls = (np.array([t_call]), np.array([dirty_call]))
    v_opt, _ = _value(model, fixed=fixed, calls=calls, dfs=dfs)

    expected = 100.0 * 0.05 * _curve_df(dfs, 1.0) + dirty_call * _curve_df(dfs, t_call)

    # BK and BDT fit the curve numerically, to a few parts in a million here;
    # without moving the call price to its tree step the error is about 0.005
    assert v_opt == pytest.approx(expected, abs=5e-4)
