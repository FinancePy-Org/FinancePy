##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

"""Short-rate tree valuation of callable and puttable fixed-to-floating bonds.

The bond pays known coupons (the fixed leg, plus any floating coupon that has
already been fixed) and then floating coupons of reference rate plus a quoted
margin. The rollback works on a tree that has already been built by HWTree or
BKTree (trinomial) or BDTTree (binomial).

Floating periods
----------------
A floating period runs on the tree from its start time t_s, where it resets,
to its payment time t_e. The reference rate accrues over its own index
period, from t_is to t_ie (the unadjusted accrual dates of the coupon), which
need not be t_s and t_e. The coupon alpha * (L + margin) is paid at t_e, where
L is the simple rate over the index period.

The period resets at tree step m and pays at step n, the steps nearest to
t_s and t_e. Its value at the reset node is

    float_pv = exp(-s * (t_e - t_m)) * (A - B * (1 - margin * alpha) * P) * face

where P is the risk-free zero-coupon bond price P(m, n) at the node, s is the
flat credit spread, and, with P0 the discount factors of the curve,

    A = P0(t_is) / P0(t_ie) * P0(t_e) / P0(t_m)
    B = P0(t_e) / P0(t_n).

A and B correct for the index dates and for t_s and t_e not being on tree
steps, in the same way that known coupons are mapped onto the tree, so that
with no options and no credit spread the period is worth its forward value
P0(t_e) * (P0(t_is) / P0(t_ie) - 1 + margin * alpha) on any calibrated tree.
When the index dates, t_s and t_e are all on tree steps, A = B = 1 and this
is 1 - P + margin * alpha * P, the value of a floating rate note. The credit
spread is added to the short rate when discounting the bond's own cash flows,
but not when computing P, because the reference rate is a risk-free rate.

The whole coupon of a period is valued at its reset node, so the bond cannot
be exercised strictly inside a floating period. An exercise time strictly
between the start and end times of a floating period raises a FinError.

Exercise
--------
Call and put prices are dirty prices: the amount paid on exercise, including
contractual accrued interest. Like the known coupons, they are moved from the
exercise time to the nearest tree step with the forward discount factor of
the curve and the credit spread. At a tree step with an exercise price, the
exercise decision is taken on the value of the bond excluding the coupons
paid at that step, and those coupons are then added, so a coupon paid on an
exercise date is received whether or not the bond is exercised.

Tree resolution
---------------
Each floating period must reset and pay on different tree steps, and no two
floating periods, call dates or put dates may fall on the same tree step. A
known coupon paid after an exercise date must not fall on the exercise step.
If the tree is too coarse for the schedule, a FinError asks for more time
steps instead of silently merging dates.

The functions take only floats, integers and NumPy arrays so that they can be
called without the BondFixedToFloating product class.
"""

import numpy as np
from numba import njit

from ..market.curves.interpolator import InterpTypes, _uinterpolate
from ..utils.error import FinError
from .bdt_tree import BDTTree
from .bk_tree import BKTree
from .hw_tree import HWTree

INTERP_TYPE_VALUE = InterpTypes.FLAT_FWD_RATES.value

# Call price used on tree steps with no call date, so the call never binds
NO_CALL_PRICE_MULTIPLE = 1000.0

########################################################################################


@njit(fastmath=True, cache=True)
def zcb_trinomial_tree(
    m_start: int,
    m_end: int,
    j_max: int,
    pu: np.ndarray,
    pm: np.ndarray,
    pd: np.ndarray,
    r_t: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Return the risk-free price at every node of tree step m_start of a
    zero-coupon bond paying 1 at tree step m_end, on a trinomial short-rate
    tree (HWTree or BKTree).

    The result has one entry per node column of r_t. Node k (from -j_max to
    j_max) is at index k + j_max. Entries for nodes not yet reached at step
    m_start are not meaningful."""

    num_nodes = r_t.shape[1]
    z_next = np.ones(num_nodes)
    z_curr = np.zeros(num_nodes)

    for m in range(m_end - 1, m_start - 1, -1):
        nm = min(m, j_max)
        for k in range(-nm, nm + 1):
            kn = k + j_max
            df = np.exp(-r_t[m, kn] * dt)

            if k == j_max:
                vu = z_next[kn]
                vm = z_next[kn - 1]
                vd = z_next[kn - 2]
            elif k == -j_max:
                vu = z_next[kn + 2]
                vm = z_next[kn + 1]
                vd = z_next[kn]
            else:
                vu = z_next[kn + 1]
                vm = z_next[kn]
                vd = z_next[kn - 1]

            z_curr[kn] = (pu[kn] * vu + pm[kn] * vm + pd[kn] * vd) * df

        for i in range(num_nodes):
            z_next[i] = z_curr[i]

    return z_next


########################################################################################


@njit(fastmath=True, cache=True)
def zcb_binomial_tree(
    m_start: int,
    m_end: int,
    r_t: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Return the risk-free price at every node of tree step m_start of a
    zero-coupon bond paying 1 at tree step m_end, on a recombining binomial
    short-rate tree with probability one half on each branch (BDTTree).

    Node k (from 0 to m_start) is at index k."""

    num_nodes = r_t.shape[1]
    z_next = np.ones(num_nodes)
    z_curr = np.zeros(num_nodes)

    for m in range(m_end - 1, m_start - 1, -1):
        for k in range(0, m + 1):
            df = np.exp(-r_t[m, k] * dt)
            z_curr[k] = 0.5 * (z_next[k + 1] + z_next[k]) * df
        for i in range(m + 1):
            z_next[i] = z_curr[i]

    return z_next


########################################################################################


@njit(fastmath=True, cache=True)
def _move_to_step(
    t: float,
    t_step: float,
    credit_spread: float,
    df_times: np.ndarray,
    df_values: np.ndarray,
) -> float:
    """The factor that moves an amount paid at time t to the nearest tree
    step at time t_step with the forward discount factor of the curve and the
    credit spread, so that its value at the root is unchanged."""

    df_t = _uinterpolate(t, df_times, df_values, INTERP_TYPE_VALUE)
    df_step = _uinterpolate(t_step, df_times, df_values, INTERP_TYPE_VALUE)
    return (df_t / df_step) * np.exp(-credit_spread * (t - t_step))


########################################################################################


@njit(fastmath=True, cache=True)
def _map_flows_to_tree(
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_index_start_times: np.ndarray,
    float_index_end_times: np.ndarray,
    float_alphas: np.ndarray,
    float_margin: float,
    call_times: np.ndarray,
    call_dirty_prices: np.ndarray,
    put_times: np.ndarray,
    put_dirty_prices: np.ndarray,
    face: float,
    credit_spread: float,
    num_time_steps: int,
    dt: float,
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
):
    """Put the bond's cash flows, floating periods and exercise prices on the
    tree steps, and check that the tree resolves the schedule. This does not
    depend on the shape of the tree."""

    # Map known coupons onto the tree while preserving their risky PV
    fixed_tree_flows = np.zeros(num_time_steps)
    for i in range(len(fixed_cpn_times)):
        t_cpn = fixed_cpn_times[i]
        n = int(t_cpn / dt + 0.50)
        fixed_tree_flows[n] += fixed_cpn_flows[i] * _move_to_step(
            t_cpn, tree_times[n], credit_spread, df_times, df_values
        )

    # Map each floating period onto its reset step
    float_end_at_step = np.full(num_time_steps, -1, dtype=np.int64)
    float_a_at_step = np.zeros(num_time_steps)
    float_b_at_step = np.zeros(num_time_steps)
    float_spread_df_at_step = np.ones(num_time_steps)

    for i in range(len(float_start_times)):
        t_s = float_start_times[i]
        t_e = float_end_times[i]
        n_start = int(t_s / dt + 0.50)
        n_end = int(t_e / dt + 0.50)

        if n_end <= n_start:
            raise FinError(
                "A floating period starts and ends on the same tree time step. "
                "Increase the number of tree time steps."
            )
        if float_end_at_step[n_start] >= 0:
            raise FinError(
                "Two floating periods reset on the same tree time step. "
                "Increase the number of tree time steps."
            )

        df_is = _uinterpolate(float_index_start_times[i], df_times, df_values, INTERP_TYPE_VALUE)
        df_ie = _uinterpolate(float_index_end_times[i], df_times, df_values, INTERP_TYPE_VALUE)
        df_e = _uinterpolate(t_e, df_times, df_values, INTERP_TYPE_VALUE)
        df_m = _uinterpolate(tree_times[n_start], df_times, df_values, INTERP_TYPE_VALUE)
        df_n = _uinterpolate(tree_times[n_end], df_times, df_values, INTERP_TYPE_VALUE)

        float_end_at_step[n_start] = n_end
        float_a_at_step[n_start] = (df_is / df_ie) * df_e / df_m
        float_b_at_step[n_start] = (df_e / df_n) * (1.0 - float_margin * float_alphas[i])
        float_spread_df_at_step[n_start] = np.exp(-credit_spread * (t_e - tree_times[n_start]))

    # Map the call and put schedules onto the tree
    tree_call_value = np.ones(num_time_steps) * face * NO_CALL_PRICE_MULTIPLE
    has_call = np.zeros(num_time_steps, dtype=np.bool_)
    for i in range(len(call_times)):
        n = int(call_times[i] / dt + 0.50)
        if has_call[n]:
            raise FinError(
                "Two call dates fall on the same tree time step. "
                "Increase the number of tree time steps."
            )
        has_call[n] = True
        tree_call_value[n] = call_dirty_prices[i] * _move_to_step(
            call_times[i], tree_times[n], credit_spread, df_times, df_values
        )

    tree_put_value = np.zeros(num_time_steps)
    has_put = np.zeros(num_time_steps, dtype=np.bool_)
    for i in range(len(put_times)):
        n = int(put_times[i] / dt + 0.50)
        if has_put[n]:
            raise FinError(
                "Two put dates fall on the same tree time step. "
                "Increase the number of tree time steps."
            )
        has_put[n] = True
        tree_put_value[n] = put_dirty_prices[i] * _move_to_step(
            put_times[i], tree_times[n], credit_spread, df_times, df_values
        )

    # Exercise must be on the boundary of a floating period, and a known
    # coupon paid after an exercise date must be on a later tree step
    for j in range(len(call_times) + len(put_times)):
        if j < len(call_times):
            t_ex = call_times[j]
        else:
            t_ex = put_times[j - len(call_times)]
        n_ex = int(t_ex / dt + 0.50)

        for i in range(len(float_start_times)):
            if float_start_times[i] < t_ex < float_end_times[i]:
                raise FinError(
                    "An exercise date falls inside a floating coupon period. "
                    "During the floating period exercise is only supported on "
                    "coupon dates."
                )

        for i in range(len(fixed_cpn_times)):
            if fixed_cpn_times[i] > t_ex and int(fixed_cpn_times[i] / dt + 0.50) == n_ex:
                raise FinError(
                    "A coupon paid after an exercise date falls on the same tree "
                    "time step. Increase the number of tree time steps."
                )

    return (
        fixed_tree_flows,
        float_end_at_step,
        float_a_at_step,
        float_b_at_step,
        float_spread_df_at_step,
        tree_call_value,
        tree_put_value,
    )


########################################################################################


@njit(fastmath=True, cache=True)
def fixed_to_floating_trinomial_tree(
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_index_start_times: np.ndarray,
    float_index_end_times: np.ndarray,
    float_alphas: np.ndarray,
    float_margin: float,
    call_times: np.ndarray,
    call_dirty_prices: np.ndarray,
    put_times: np.ndarray,
    put_dirty_prices: np.ndarray,
    face: float,
    credit_spread: float,
    t_mat: float,
    pu: np.ndarray,
    pm: np.ndarray,
    pd: np.ndarray,
    r_t: np.ndarray,
    dt: float,
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
):
    """Value a callable/puttable fixed-to-floating bond by backward induction
    on a trinomial short-rate tree that has already been built (HWTree or
    BKTree).

    Times are in years from the valuation date. fixed_cpn_flows are coupon
    amounts per unit face, paid at fixed_cpn_times. Each floating period
    resets at its start time, pays at its end time, and accrues the reference
    rate over its index start and end times with accrual factor alpha. Call
    and put prices are dirty prices (including accrued interest) in the same
    units as face. The credit spread is a flat continuously compounded spread
    added to the short rate when discounting. The module docstring gives the
    conventions and the checks on tree resolution.

    Returns (dirty_price_with_option, dirty_price_pure)."""

    num_time_steps, num_nodes = r_t.shape
    j_max = (num_nodes - 1) // 2
    maturity_step = int(t_mat / dt + 0.50)

    (
        fixed_tree_flows,
        float_end_at_step,
        float_a_at_step,
        float_b_at_step,
        float_spread_df_at_step,
        tree_call_value,
        tree_put_value,
    ) = _map_flows_to_tree(
        fixed_cpn_times,
        fixed_cpn_flows,
        float_start_times,
        float_end_times,
        float_index_start_times,
        float_index_end_times,
        float_alphas,
        float_margin,
        call_times,
        call_dirty_prices,
        put_times,
        put_dirty_prices,
        face,
        credit_spread,
        num_time_steps,
        dt,
        tree_times,
        df_times,
        df_values,
    )

    opt_values = np.zeros((num_time_steps, num_nodes))
    bond_values = np.zeros((num_time_steps, num_nodes))

    # Terminal payoff at maturity: exercise against the principal, then the
    # coupons paid at maturity
    m = maturity_step
    nm = min(maturity_step, j_max)
    flow = fixed_tree_flows[m] * face
    value = min(max(face, tree_put_value[m]), tree_call_value[m]) + flow

    for k in range(-nm, nm + 1):
        kn = k + j_max
        bond_values[m, kn] = face + flow
        opt_values[m, kn] = value

    # Backward induction from maturity to the valuation date
    for m in range(maturity_step - 1, -1, -1):
        nm = min(m, j_max)
        flow = fixed_tree_flows[m] * face
        vcall = tree_call_value[m]
        vput = tree_put_value[m]

        n_end = float_end_at_step[m]
        has_float_reset = n_end > m
        if has_float_reset:
            p_rf = zcb_trinomial_tree(m, n_end, j_max, pu, pm, pd, r_t, dt)
            a_f = float_a_at_step[m]
            b_f = float_b_at_step[m]
            spread_df = float_spread_df_at_step[m]
        else:
            p_rf = np.zeros(1)
            a_f = 0.0
            b_f = 0.0
            spread_df = 1.0

        for k in range(-nm, nm + 1):
            kn = k + j_max
            df = np.exp(-(r_t[m, kn] + credit_spread) * dt)
            p_u = pu[kn]
            p_m = pm[kn]
            p_d = pd[kn]

            if k == j_max:
                vu_b = bond_values[m + 1, kn]
                vm_b = bond_values[m + 1, kn - 1]
                vd_b = bond_values[m + 1, kn - 2]
                vu_o = opt_values[m + 1, kn]
                vm_o = opt_values[m + 1, kn - 1]
                vd_o = opt_values[m + 1, kn - 2]
            elif k == -j_max:
                vu_b = bond_values[m + 1, kn + 2]
                vm_b = bond_values[m + 1, kn + 1]
                vd_b = bond_values[m + 1, kn]
                vu_o = opt_values[m + 1, kn + 2]
                vm_o = opt_values[m + 1, kn + 1]
                vd_o = opt_values[m + 1, kn]
            else:
                vu_b = bond_values[m + 1, kn + 1]
                vm_b = bond_values[m + 1, kn]
                vd_b = bond_values[m + 1, kn - 1]
                vu_o = opt_values[m + 1, kn + 1]
                vm_o = opt_values[m + 1, kn]
                vd_o = opt_values[m + 1, kn - 1]

            v_pure = (p_u * vu_b + p_m * vm_b + p_d * vd_b) * df
            v_hold = (p_u * vu_o + p_m * vm_o + p_d * vd_o) * df

            if has_float_reset:
                float_pv = spread_df * (a_f - b_f * p_rf[kn]) * face
                v_pure += float_pv
                v_hold += float_pv

            opt_values[m, kn] = min(max(v_hold, vput), vcall) + flow
            bond_values[m, kn] = v_pure + flow

    return (opt_values[0, j_max], bond_values[0, j_max])


########################################################################################


@njit(fastmath=True, cache=True)
def fixed_to_floating_binomial_tree(
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_index_start_times: np.ndarray,
    float_index_end_times: np.ndarray,
    float_alphas: np.ndarray,
    float_margin: float,
    call_times: np.ndarray,
    call_dirty_prices: np.ndarray,
    put_times: np.ndarray,
    put_dirty_prices: np.ndarray,
    face: float,
    credit_spread: float,
    t_mat: float,
    r_t: np.ndarray,
    dt: float,
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
):
    """Value a callable/puttable fixed-to-floating bond by backward induction
    on a binomial short-rate tree that has already been built (BDTTree). The
    inputs are as for fixed_to_floating_trinomial_tree.

    Returns (dirty_price_with_option, dirty_price_pure)."""

    num_time_steps, num_nodes = r_t.shape
    maturity_step = int(t_mat / dt + 0.50)

    (
        fixed_tree_flows,
        float_end_at_step,
        float_a_at_step,
        float_b_at_step,
        float_spread_df_at_step,
        tree_call_value,
        tree_put_value,
    ) = _map_flows_to_tree(
        fixed_cpn_times,
        fixed_cpn_flows,
        float_start_times,
        float_end_times,
        float_index_start_times,
        float_index_end_times,
        float_alphas,
        float_margin,
        call_times,
        call_dirty_prices,
        put_times,
        put_dirty_prices,
        face,
        credit_spread,
        num_time_steps,
        dt,
        tree_times,
        df_times,
        df_values,
    )

    opt_values = np.zeros((num_time_steps, num_nodes))
    bond_values = np.zeros((num_time_steps, num_nodes))

    # Terminal payoff at maturity: exercise against the principal, then the
    # coupons paid at maturity
    m = maturity_step
    flow = fixed_tree_flows[m] * face
    value = min(max(face, tree_put_value[m]), tree_call_value[m]) + flow

    for k in range(0, m + 1):
        bond_values[m, k] = face + flow
        opt_values[m, k] = value

    # Backward induction from maturity to the valuation date
    for m in range(maturity_step - 1, -1, -1):
        flow = fixed_tree_flows[m] * face
        vcall = tree_call_value[m]
        vput = tree_put_value[m]

        n_end = float_end_at_step[m]
        has_float_reset = n_end > m
        if has_float_reset:
            p_rf = zcb_binomial_tree(m, n_end, r_t, dt)
            a_f = float_a_at_step[m]
            b_f = float_b_at_step[m]
            spread_df = float_spread_df_at_step[m]
        else:
            p_rf = np.zeros(1)
            a_f = 0.0
            b_f = 0.0
            spread_df = 1.0

        for k in range(0, m + 1):
            df = np.exp(-(r_t[m, k] + credit_spread) * dt)
            v_pure = 0.5 * (bond_values[m + 1, k + 1] + bond_values[m + 1, k]) * df
            v_hold = 0.5 * (opt_values[m + 1, k + 1] + opt_values[m + 1, k]) * df

            if has_float_reset:
                float_pv = spread_df * (a_f - b_f * p_rf[k]) * face
                v_pure += float_pv
                v_hold += float_pv

            opt_values[m, k] = min(max(v_hold, vput), vcall) + flow
            bond_values[m, k] = v_pure + flow

    return (opt_values[0, 0], bond_values[0, 0])


########################################################################################


def value_fixed_to_floating_tree(
    model: HWTree | BKTree | BDTTree,
    t_mat: float,
    df_times: np.ndarray,
    df_values: np.ndarray,
    fixed_cpn_times: np.ndarray,
    fixed_cpn_flows: np.ndarray,
    float_start_times: np.ndarray,
    float_end_times: np.ndarray,
    float_alphas: np.ndarray,
    float_margin: float,
    call_times: np.ndarray,
    call_dirty_prices: np.ndarray,
    put_times: np.ndarray,
    put_dirty_prices: np.ndarray,
    face: float = 100.0,
    credit_spread: float = 0.0,
    float_index_start_times: np.ndarray | None = None,
    float_index_end_times: np.ndarray | None = None,
) -> tuple[float, float]:
    """Build the short-rate tree of model out to t_mat on the discount
    factors (df_times, df_values) and value a callable/puttable
    fixed-to-floating bond on it.

    Call and put prices are dirty prices. The index start and end times of
    the floating periods default to their start and end times.

    The bond is valued on trees of model.num_time_steps and
    model.num_time_steps + 1 steps and the two results are averaged, which
    removes most of the odd-even oscillation of the tree price. The model is
    left with its original number of time steps.

    Returns (dirty_price_with_option, dirty_price_pure) in the units of face.
    """

    float_start_times = np.asarray(float_start_times, dtype=float)
    float_end_times = np.asarray(float_end_times, dtype=float)
    if float_index_start_times is None:
        float_index_start_times = float_start_times
    if float_index_end_times is None:
        float_index_end_times = float_end_times
    float_index_start_times = np.asarray(float_index_start_times, dtype=float)
    float_index_end_times = np.asarray(float_index_end_times, dtype=float)

    if not (
        len(float_start_times)
        == len(float_end_times)
        == len(float_alphas)
        == len(float_index_start_times)
        == len(float_index_end_times)
    ):
        raise FinError("The floating period arrays must have the same length.")
    if len(call_times) != len(call_dirty_prices) or len(put_times) != len(put_dirty_prices):
        raise FinError("Each exercise time needs an exercise price.")

    flows = (
        fixed_cpn_times,
        fixed_cpn_flows,
        float_start_times,
        float_end_times,
        float_index_start_times,
        float_index_end_times,
        float_alphas,
        float_margin,
        call_times,
        call_dirty_prices,
        put_times,
        put_dirty_prices,
        face,
        credit_spread,
        t_mat,
    )

    if isinstance(model, (HWTree, BKTree)):

        def _run_tree() -> tuple[float, float]:
            model.build_tree(t_mat, df_times, df_values)
            r_t = model.r_t if isinstance(model, HWTree) else model.rt
            return fixed_to_floating_trinomial_tree(
                *flows,
                model.pu,
                model.pm,
                model.pd,
                r_t,
                model.dt,
                model.tree_times,
                model.df_times,
                model.dfs,
            )

    elif isinstance(model, BDTTree):

        def _run_tree() -> tuple[float, float]:
            model.build_tree(t_mat, df_times, df_values)
            return fixed_to_floating_binomial_tree(
                *flows,
                model.rt,
                model._dt,
                model._tree_times,
                model._df_times,
                model._df_values,
            )

    else:
        raise FinError("Unknown model type. Expected HWTree, BKTree, or BDTTree.")

    v1 = _run_tree()
    model.num_time_steps += 1
    try:
        v2 = _run_tree()
    finally:
        model.num_time_steps -= 1

    v_bond_with_option = 0.5 * (v1[0] + v2[0])
    v_bond_pure = 0.5 * (v1[1] + v2[1])
    return (float(v_bond_with_option), float(v_bond_pure))


########################################################################################
