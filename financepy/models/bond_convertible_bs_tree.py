##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

# TODO - MUST ADD ACCRUED INTEREST TO MODEL!!!!

from math import exp, sqrt

from numba import njit
import numpy as np

from ..utils.error import FinError
from ..utils.global_vars import G_SMALL

########################################################################################


@njit(cache=True)
def _interp_flat_fwd_scalar(
    t: float,
    times: np.ndarray,
    dfs: np.ndarray,
) -> float:
    """Scalar flat-forward discount factor interpolation matching _uinterpolate."""
    if abs(t) < G_SMALL:
        return 1.0
    n = len(times)
    if n == 0:
        return 1.0
    if n == 1:
        if abs(times[0]) < G_SMALL:
            return 1.0
        r0 = -np.log(dfs[0]) / times[0]
        res = np.exp(-r0 * t)
        return res

    if t <= times[0]:
        res = dfs[0]
        return res

    left = 0
    while left + 1 < n and times[left + 1] < t:
        left += 1
    if left >= n - 1:
        left = n - 2
    right = left + 1

    dt_seg = times[right] - times[left]
    if dt_seg > 0.0:
        y1 = -np.log(dfs[left])
        y2 = -np.log(dfs[right])
        y = y1 + (t - times[left]) * (y2 - y1) / dt_seg
        res = np.exp(-y)
        return res

    res = dfs[left]
    return res


########################################################################################


@njit(cache=True)
def _interp_flat_fwd_grid(
    tree_times: np.ndarray,
    df_times: np.ndarray,
    df_values: np.ndarray,
    tree_dfs: np.ndarray,
) -> None:
    """Evaluate flat-forward discount factors on sorted tree_times in O(N + M)."""
    num_times = len(tree_times)
    n = len(df_times)
    if n == 0:
        for i in range(0, num_times):
            tree_dfs[i] = 1.0
        return

    if n == 1:
        t0 = df_times[0]
        if abs(t0) < G_SMALL:
            for i in range(0, num_times):
                tree_dfs[i] = 1.0
        else:
            r0 = -np.log(df_values[0]) / t0
            for i in range(0, num_times):
                t = tree_times[i]
                if abs(t) < G_SMALL:
                    tree_dfs[i] = 1.0
                else:
                    tree_dfs[i] = np.exp(-r0 * t)
        return

    left = -1
    t_left = 0.0
    t_right = 0.0
    y1 = 0.0
    fwd = 0.0
    dt_seg = 0.0

    for i in range(0, num_times):
        t = tree_times[i]
        if abs(t) < G_SMALL:
            tree_dfs[i] = 1.0
            continue

        if left == -1:
            if t <= df_times[0]:
                tree_dfs[i] = df_values[0]
                continue
            left = 0

        while left + 1 < n and df_times[left + 1] < t:
            left += 1

        if left >= n - 1:
            left = n - 2
        right = left + 1

        if t_left != df_times[left] or t_right != df_times[right]:
            t_left = df_times[left]
            t_right = df_times[right]
            y1 = -np.log(df_values[left])
            y2 = -np.log(df_values[right])
            dt_seg = t_right - t_left
            if dt_seg > 0.0:
                fwd = (y2 - y1) / dt_seg
            else:
                fwd = 0.0

        if dt_seg > 0.0:
            y = y1 + (t - t_left) * fwd
        else:
            y = y1
        tree_dfs[i] = np.exp(-y)


########################################################################################


@njit(cache=True, nogil=True)
def _backward_step_inplace(
    v: np.ndarray,
    u2_pow: np.ndarray,
    n_nodes: int,
    p_up_df: float,
    p_dn_df: float,
    c_const: float,
    call: float,
    put: float,
    conv_0: float,
    can_convert: bool,
) -> None:
    """SIMD-friendly in-place rolling backward step on an O(N) 1D value array."""
    if can_convert:
        for i in range(0, n_nodes):
            hold = p_up_df * v[i + 1] + p_dn_df * v[i] + c_const
            h = hold if hold < call else call
            conv = conv_0 * u2_pow[i]
            if conv > h:
                h = conv
            v[i] = put if put > h else h
    else:
        for i in range(0, n_nodes):
            hold = p_up_df * v[i + 1] + p_dn_df * v[i] + c_const
            h = hold if hold < call else call
            v[i] = put if put > h else h


########################################################################################


@njit(cache=True)
def value_convertible(
    t_mat,
    face_amount,
    cpn_times,
    cpn_flows,
    call_times,
    call_prices,
    put_times,
    put_prices,
    conv_ratio,
    start_convert_time,
    # Market inputs
    stock_price,
    df_times,
    df_values,
    dividend_times,
    dividend_yields,
    stock_volatility,
    credit_spread,
    recovery_rate,
    # Tree details
    num_steps_per_year,
):

    if len(cpn_times) > 0:
        if cpn_times[-1] > t_mat:
            raise FinError("Coupon after maturity")

    if len(call_times) > 0:
        if call_times[-1] > t_mat:
            raise FinError("Call times after maturity")

    if len(put_times) > 0:
        if put_times[-1] > t_mat:
            raise FinError("Put times after maturity")

    if len(df_times) > 0:
        if df_times[-1] > t_mat:
            raise FinError("Discount times after maturity")

    if len(dividend_times) > 0:
        if dividend_times[-1] > t_mat:
            raise FinError("Last dividend is after bond maturity.")

    if credit_spread < 0.0:
        raise FinError("Credit spread negative.")

    if recovery_rate < 0.0 or recovery_rate > 1.0:
        raise FinError("Recovery rate should be between 0 and 1.")

    if not np.isfinite(stock_volatility) or stock_volatility < 0.0:
        raise FinError("Stock volatility must be finite and non-negative.")

    if num_steps_per_year < 1:
        raise FinError("Num Steps per year must more than 1.")

    if recovery_rate > 0.999 or recovery_rate < 0.0:
        raise FinError("Recovery rate must be between 0 and 0.999.")

    num_times = int(num_steps_per_year * t_mat) + 1  # add one for today time 0

    if num_times < 5:
        raise FinError("Numsteps must be greater than 5.")

    dt = t_mat / (num_times - 1)

    tree_times = np.linspace(0.0, t_mat, num_times)
    tree_dfs = np.empty(num_times, dtype=np.float64)
    _interp_flat_fwd_grid(tree_times, df_times, df_values, tree_dfs)

    h = credit_spread / (1.0 - recovery_rate)
    survival_prob = exp(-h * dt)
    p_def = 1.0 - survival_prob

    # map coupons onto tree but preserve their present value using risky dfs
    tree_flows = np.zeros(num_times, dtype=np.float64)
    num_cpns = len(cpn_times)
    for i in range(0, num_cpns):
        flow_time = cpn_times[i]
        n = int(round(flow_time / dt, 0))
        tree_time = tree_times[n]
        if abs(flow_time) < G_SMALL:
            df_flow = 1.0
        else:
            df_flow = _interp_flat_fwd_scalar(flow_time, df_times, df_values)
        df_flow *= exp(-h * flow_time)
        df_tree = tree_dfs[n] * exp(-h * tree_time)
        tree_flows[n] += cpn_flows[i] * df_flow / df_tree

    # map call onto tree - issuer calls at the cheapest of any colliding dates
    tree_call_value = np.full(num_times, face_amount * 1000.0, dtype=np.float64)
    num_calls = len(call_times)
    for i in range(0, num_calls):
        call_time = call_times[i]
        n = int(round(call_time / dt, 0))
        if call_prices[i] < tree_call_value[n]:
            tree_call_value[n] = call_prices[i]

    # map puts onto tree - holder puts at the dearest of any colliding dates
    tree_put_value = np.zeros(num_times, dtype=np.float64)
    num_puts = len(put_times)
    for i in range(0, num_puts):
        put_time = put_times[i]
        n = int(round(put_time / dt, 0))
        if put_prices[i] > tree_put_value[n]:
            tree_put_value[n] = put_prices[i]

    # map discrete dividend yields onto tree dates (compounding colliding dates)
    tree_dividend_yld = np.zeros(num_times, dtype=np.float64)
    num_dividends = len(dividend_times)
    for i in range(0, num_dividends):
        dividend_time = dividend_times[i]
        n = int(round(dividend_time / dt, 0))
        if tree_dividend_yld[n] == 0.0:
            tree_dividend_yld[n] = dividend_yields[i]
        else:
            tree_dividend_yld[n] = 1.0 - (1.0 - tree_dividend_yld[n]) * (1.0 - dividend_yields[i])

    e = stock_volatility**2 - h
    if e <= G_SMALL:
        raise FinError("Effective variance is negative or too close to zero.")

    u = exp(sqrt(e * dt))
    d = 1.0 / u
    u2 = u * u

    # Pre-validate transition probabilities and cache O(N) step factors
    tree_p_up_df = np.empty(num_times, dtype=np.float64)
    tree_p_dn_df = np.empty(num_times, dtype=np.float64)
    tree_df_step = np.empty(num_times, dtype=np.float64)
    tree_s0 = np.empty(num_times, dtype=np.float64)
    tree_s0[0] = stock_price
    for i_time in range(1, num_times):
        df = tree_dfs[i_time] / tree_dfs[i_time - 1]
        a = tree_dfs[i_time - 1] / tree_dfs[i_time]
        p_up = (a - d * survival_prob) / (u - d)
        p_dn = (u * survival_prob - a) / (u - d)
        if not (
            0.0 <= p_up <= survival_prob
            and 0.0 <= p_dn <= survival_prob
            and abs(p_up + p_dn - survival_prob) <= G_SMALL
        ):
            raise FinError("Invalid transition probabilities. Increase time steps.")
        tree_df_step[i_time] = df
        tree_p_up_df[i_time] = df * p_up
        tree_p_dn_df[i_time] = df * p_dn
        tree_s0[i_time] = tree_s0[i_time - 1] * d * (1.0 - tree_dividend_yld[i_time])

    # Precompute u^(2 * i_node) once for loop-independent SIMD conversion values
    u2_pow = np.empty(num_times, dtype=np.float64)
    u2_pow[0] = 1.0
    for i_node in range(1, num_times):
        u2_pow[i_node] = u2_pow[i_node - 1] * u2

    ###########################################################################
    # O(N) rolling backward induction (replaces 3 x O(N^2) 2D tree matrices)
    ###########################################################################

    last_idx = num_times - 1

    # Terminal payoff at maturity (i_time = last_idx)
    flow = tree_flows[last_idx]
    bullet_pv = (1.0 + flow) * face_amount
    can_convert_last = tree_times[last_idx] >= start_convert_time

    v = np.empty(num_times, dtype=np.float64)
    if can_convert_last:
        conv_0_last = tree_s0[last_idx] * conv_ratio
        for i_node in range(0, num_times):
            conv_val = conv_0_last * u2_pow[i_node]
            v[i_node] = bullet_pv if bullet_pv >= conv_val else conv_val
    else:
        for i_node in range(0, num_times):
            v[i_node] = bullet_pv

    if bullet_pv < v[0]:
        bullet_pv = v[0]

    v2_0 = 0.0
    v2_1 = 0.0
    v2_2 = 0.0
    v1_0 = 0.0
    v1_1 = 0.0

    for i_time in range(num_times - 2, -1, -1):
        p_up_df = tree_p_up_df[i_time + 1]
        p_dn_df = tree_p_dn_df[i_time + 1]
        df = tree_df_step[i_time + 1]
        call = tree_call_value[i_time]
        put = tree_put_value[i_time]
        flow = tree_flows[i_time]
        c_const = (p_def * df * recovery_rate + flow) * face_amount

        n_nodes = i_time + 1
        can_convert = tree_times[i_time] >= start_convert_time
        conv_0 = tree_s0[i_time] * conv_ratio if can_convert else 0.0

        _backward_step_inplace(
            v,
            u2_pow,
            n_nodes,
            p_up_df,
            p_dn_df,
            c_const,
            call,
            put,
            conv_0,
            can_convert,
        )

        bullet_pv = df * bullet_pv * survival_prob + c_const

        if i_time == 2:
            v2_0 = v[0]
            v2_1 = v[1]
            v2_2 = v[2]
        elif i_time == 1:
            v1_0 = v[0]
            v1_1 = v[1]

    price = v[0]

    # Reconstruct stock nodes at steps 1 and 2 in O(1) for delta, gamma, theta
    s1_0 = stock_price * d * (1.0 - tree_dividend_yld[1])
    s1_1 = s1_0 * u2
    ds1 = s1_1 - s1_0

    s2_0 = s1_0 * d * (1.0 - tree_dividend_yld[2])
    s2_1 = s2_0 * u2
    s2_2 = s2_1 * u2

    delta = (v1_1 - v1_0) / ds1
    delta_up = (v2_2 - v2_1) / (s2_2 - s2_1)
    delta_dn = (v2_1 - v2_0) / (s2_1 - s2_0)
    gamma = (delta_up - delta_dn) / ds1
    theta = (v2_1 - price) / (2.0 * dt)

    results = np.array([price, bullet_pv, delta, gamma, theta], dtype=np.float64)
    return results


########################################################################################
