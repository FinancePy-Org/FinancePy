# Copyright (C) 2022 Dominic O'Kane

# https://people.math.ethz.ch/~hjfurrer/teaching/LongstaffSchwartzAmericanOptionsLeastSquareMonteCarlo.pdf

from enum import Enum, auto

import numpy as np
from numba import njit, prange

from ..utils.error import FinError
from ..utils.global_types import OptionTypes
from ..models.sobol import get_gaussian_sobol

########################################################################################


class BoundaryFitTypes(Enum):
    """Enum for polynomial fit types."""

    HERMITE_E = auto()
    LAGUERRE = auto()
    HERMITE = auto()
    LEGENDRE = auto()
    CHEBYCHEV = auto()
    POLYNOMIAL = auto()


########################################################################################


@njit(cache=True, inline="always")
def _fast_hypot(x0: float, x1: float) -> float:
    """Overflow-safe Euclidean norm for Givens rotations."""
    ax = abs(x0)
    ay = abs(x1)
    if ax >= ay:
        if ax == 0.0:
            return 0.0
        t = ay / ax
        res = ax * np.sqrt(1.0 + t * t)
        return res
    t = ax / ay
    res = ay * np.sqrt(1.0 + t * t)
    return res


########################################################################################


@njit(cache=True, inline="always")
def _eval_poly_basis(
    u: float,
    fit_type_value: int,
    poly_degree: int,
    phi: np.ndarray,
) -> None:
    """Evaluate orthogonal or monomial basis functions at mapped u in [-1, 1]."""
    phi[0] = 1.0
    if poly_degree == 0:
        return

    if fit_type_value == 1:  # HERMITE_E
        phi[1] = u
        for k in range(2, poly_degree + 1):
            phi[k] = u * phi[k - 1] - (k - 1) * phi[k - 2]
    elif fit_type_value == 2:  # LAGUERRE
        phi[1] = 1.0 - u
        for k in range(2, poly_degree + 1):
            km1 = k - 1
            phi[k] = ((2.0 * km1 + 1.0 - u) * phi[km1] - km1 * phi[k - 2]) / k
    elif fit_type_value == 3:  # HERMITE
        phi[1] = 2.0 * u
        for k in range(2, poly_degree + 1):
            phi[k] = 2.0 * u * phi[k - 1] - 2.0 * (k - 1) * phi[k - 2]
    elif fit_type_value == 4:  # LEGENDRE
        phi[1] = u
        for k in range(2, poly_degree + 1):
            km1 = k - 1
            phi[k] = ((2.0 * km1 + 1.0) * u * phi[km1] - km1 * phi[k - 2]) / k
    elif fit_type_value == 5:  # CHEBYCHEV
        phi[1] = u
        for k in range(2, poly_degree + 1):
            phi[k] = 2.0 * u * phi[k - 1] - phi[k - 2]
    else:  # POLYNOMIAL
        phi[1] = u
        for k in range(2, poly_degree + 1):
            phi[k] = phi[k - 1] * u


########################################################################################


@njit(cache=True, inline="always")
def _eval_poly_scalar(
    u: float,
    fit_type_value: int,
    poly_degree: int,
    coeffs: np.ndarray,
) -> float:
    """Evaluate fitted polynomial at mapped u in [-1, 1] in scalar registers."""
    if fit_type_value == 6:  # POLYNOMIAL (Horner's rule)
        acc = coeffs[poly_degree]
        for k in range(poly_degree - 1, -1, -1):
            acc = acc * u + coeffs[k]
        return acc

    p0 = 1.0
    acc = coeffs[0]
    if poly_degree == 0:
        return acc

    if fit_type_value == 1:  # HERMITE_E
        p1 = u
        acc += p1 * coeffs[1]
        for k in range(2, poly_degree + 1):
            p2 = u * p1 - (k - 1) * p0
            acc += p2 * coeffs[k]
            p0 = p1
            p1 = p2
    elif fit_type_value == 2:  # LAGUERRE
        p1 = 1.0 - u
        acc += p1 * coeffs[1]
        for k in range(2, poly_degree + 1):
            km1 = k - 1
            p2 = ((2.0 * km1 + 1.0 - u) * p1 - km1 * p0) / k
            acc += p2 * coeffs[k]
            p0 = p1
            p1 = p2
    elif fit_type_value == 3:  # HERMITE
        p1 = 2.0 * u
        acc += p1 * coeffs[1]
        for k in range(2, poly_degree + 1):
            p2 = 2.0 * u * p1 - 2.0 * (k - 1) * p0
            acc += p2 * coeffs[k]
            p0 = p1
            p1 = p2
    elif fit_type_value == 4:  # LEGENDRE
        p1 = u
        acc += p1 * coeffs[1]
        for k in range(2, poly_degree + 1):
            km1 = k - 1
            p2 = ((2.0 * km1 + 1.0) * u * p1 - km1 * p0) / k
            acc += p2 * coeffs[k]
            p0 = p1
            p1 = p2
    else:  # CHEBYCHEV
        p1 = u
        acc += p1 * coeffs[1]
        for k in range(2, poly_degree + 1):
            p2 = 2.0 * u * p1 - p0
            acc += p2 * coeffs[k]
            p0 = p1
            p1 = p2
    return acc


########################################################################################


@njit(cache=True)
def _hh_qr_block(
    B: np.ndarray,
    rhs: np.ndarray,
    m: int,
    p: int,
) -> None:
    """In-place Householder QR of an m x p block and length-m rhs."""
    for k in range(p):
        norm_sq = 0.0
        for i in range(k, m):
            val = B[i, k]
            norm_sq += val * val
        if norm_sq == 0.0:
            continue
        norm = np.sqrt(norm_sq)
        x0 = B[k, k]
        alpha = -norm if x0 >= 0.0 else norm
        v0 = x0 - alpha
        v_norm_sq = v0 * v0 + (norm_sq - x0 * x0)
        if v_norm_sq == 0.0:
            continue
        inv_v = 2.0 / v_norm_sq
        B[k, k] = alpha
        for j in range(k + 1, p):
            dot = 0.0
            for i in range(k + 1, m):
                dot += B[i, k] * B[i, j]
            tau = (v0 * B[k, j] + dot) * inv_v
            B[k, j] -= tau * v0
            for i in range(k + 1, m):
                B[i, j] -= tau * B[i, k]
        dot_y = 0.0
        for i in range(k + 1, m):
            dot_y += B[i, k] * rhs[i]
        tau_y = (v0 * rhs[k] + dot_y) * inv_v
        rhs[k] -= tau_y * v0
        for i in range(k + 1, m):
            rhs[i] -= tau_y * B[i, k]


########################################################################################


@njit(cache=True)
def _hh_qr_soa_p4(
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    rhs: np.ndarray,
    m: int,
) -> None:
    """Stride-1 SoA Householder QR specialization for degree 3 (p = 4)."""
    for k in range(4):
        if k == 0:
            ck = c0
        elif k == 1:
            ck = c1
        elif k == 2:
            ck = c2
        else:
            ck = c3

        norm_sq = 0.0
        for i in range(k, m):
            val = ck[i]
            norm_sq += val * val
        if norm_sq == 0.0:
            continue

        norm = np.sqrt(norm_sq)
        x0 = ck[k]
        alpha = -norm if x0 >= 0.0 else norm
        v0 = x0 - alpha
        v_norm_sq = v0 * v0 + (norm_sq - x0 * x0)
        if v_norm_sq == 0.0:
            continue
        inv_v = 2.0 / v_norm_sq
        ck[k] = alpha

        for j in range(k + 1, 4):
            if j == 1:
                cj = c1
            elif j == 2:
                cj = c2
            else:
                cj = c3
            dot = 0.0
            for i in range(k + 1, m):
                dot += ck[i] * cj[i]
            tau = (v0 * cj[k] + dot) * inv_v
            cj[k] -= tau * v0
            for i in range(k + 1, m):
                cj[i] -= tau * ck[i]

        dot_y = 0.0
        for i in range(k + 1, m):
            dot_y += ck[i] * rhs[i]
        tau_y = (v0 * rhs[k] + dot_y) * inv_v
        rhs[k] -= tau_y * v0
        for i in range(k + 1, m):
            rhs[i] -= tau_y * ck[i]


########################################################################################


@njit(cache=True, inline="always")
def _givens_fold(
    R: np.ndarray,
    rhs: np.ndarray,
    row: np.ndarray,
    y_val: float,
    p: int,
) -> None:
    """Fold one 1 x p row into upper-triangular R and rhs via Givens rotations."""
    for k in range(p):
        x0 = R[k, k]
        x1 = row[k]
        if x1 == 0.0:
            continue
        r = _fast_hypot(x0, x1)
        if r == 0.0:
            continue
        c = x0 / r
        s = x1 / r
        R[k, k] = r
        for j in range(k + 1, p):
            rkj = R[k, j]
            xkj = row[j]
            R[k, j] = c * rkj + s * xkj
            row[j] = -s * rkj + c * xkj
        rk = rhs[k]
        rhs[k] = c * rk + s * y_val
        y_val = -s * rk + c * y_val


########################################################################################


@njit(cache=True)
def _tsqr_p4_chunk(
    s_row: np.ndarray,
    cashflow_pv: np.ndarray,
    j0: int,
    j1: int,
    strike_price: float,
    is_call: bool,
    exp_rt: float,
    mid: float,
    inv_span: float,
    fit_type_value: int,
    R_loc: np.ndarray,
    rhs_loc: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c3: np.ndarray,
    rhs_blk: np.ndarray,
    row_buf: np.ndarray,
) -> None:
    """Parallel-chunk blocked Householder TSQR specialized for poly_degree == 3."""
    for r_i in range(4):
        rhs_loc[r_i] = 0.0
        for c_i in range(4):
            R_loc[r_i, c_i] = 0.0

    blk_size = len(c0)
    blk_count = 0
    initialized = False

    for j in range(j0, j1):
        s_val = s_row[j]
        if is_call:
            if s_val <= strike_price:
                continue
        else:
            if s_val >= strike_price:
                continue

        u = (s_val - mid) * inv_span if inv_span != 0.0 else 0.0
        c0[blk_count] = 1.0
        if fit_type_value == 2:  # LAGUERRE
            p1 = 1.0 - u
            p2 = 0.5 * ((3.0 - u) * p1 - 1.0)
            p3 = 0.3333333333333333 * ((5.0 - u) * p2 - 2.0 * p1)
        elif fit_type_value == 1:  # HERMITE_E
            u2 = u * u
            p1 = u
            p2 = u2 - 1.0
            p3 = u * (u2 - 3.0)
        elif fit_type_value == 4:  # LEGENDRE
            u2 = u * u
            p1 = u
            p2 = 0.5 * (3.0 * u2 - 1.0)
            p3 = 0.5 * u * (5.0 * u2 - 3.0)
        elif fit_type_value == 5:  # CHEBYCHEV
            u2 = u * u
            p1 = u
            p2 = 2.0 * u2 - 1.0
            p3 = u * (4.0 * u2 - 3.0)
        elif fit_type_value == 3:  # HERMITE
            u2 = 4.0 * u * u
            p1 = 2.0 * u
            p2 = u2 - 2.0
            p3 = 2.0 * u * (u2 - 6.0)
        else:  # POLYNOMIAL
            u2 = u * u
            p1 = u
            p2 = u2
            p3 = u2 * u

        c1[blk_count] = p1
        c2[blk_count] = p2
        c3[blk_count] = p3
        rhs_blk[blk_count] = cashflow_pv[j] * exp_rt
        blk_count += 1

        if blk_count == blk_size:
            _hh_qr_soa_p4(c0, c1, c2, c3, rhs_blk, blk_size)
            if not initialized:
                R_loc[0, 0] = c0[0]
                R_loc[0, 1] = c1[0]
                R_loc[0, 2] = c2[0]
                R_loc[0, 3] = c3[0]
                R_loc[1, 1] = c1[1]
                R_loc[1, 2] = c2[1]
                R_loc[1, 3] = c3[1]
                R_loc[2, 2] = c2[2]
                R_loc[2, 3] = c3[2]
                R_loc[3, 3] = c3[3]
                rhs_loc[0] = rhs_blk[0]
                rhs_loc[1] = rhs_blk[1]
                rhs_loc[2] = rhs_blk[2]
                rhs_loc[3] = rhs_blk[3]
                initialized = True
            else:
                row_buf[0] = c0[0]
                row_buf[1] = c1[0]
                row_buf[2] = c2[0]
                row_buf[3] = c3[0]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[0], 4)
                row_buf[0] = 0.0
                row_buf[1] = c1[1]
                row_buf[2] = c2[1]
                row_buf[3] = c3[1]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[1], 4)
                row_buf[0] = 0.0
                row_buf[1] = 0.0
                row_buf[2] = c2[2]
                row_buf[3] = c3[2]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[2], 4)
                row_buf[0] = 0.0
                row_buf[1] = 0.0
                row_buf[2] = 0.0
                row_buf[3] = c3[3]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[3], 4)
            blk_count = 0

    if blk_count > 0:
        if not initialized:
            if blk_count >= 4:
                _hh_qr_soa_p4(c0, c1, c2, c3, rhs_blk, blk_count)
                R_loc[0, 0] = c0[0]
                R_loc[0, 1] = c1[0]
                R_loc[0, 2] = c2[0]
                R_loc[0, 3] = c3[0]
                R_loc[1, 1] = c1[1]
                R_loc[1, 2] = c2[1]
                R_loc[1, 3] = c3[1]
                R_loc[2, 2] = c2[2]
                R_loc[2, 3] = c3[2]
                R_loc[3, 3] = c3[3]
                rhs_loc[0] = rhs_blk[0]
                rhs_loc[1] = rhs_blk[1]
                rhs_loc[2] = rhs_blk[2]
                rhs_loc[3] = rhs_blk[3]
            else:
                for r_i in range(blk_count):
                    R_loc[r_i, 0] = c0[r_i]
                    R_loc[r_i, 1] = c1[r_i]
                    R_loc[r_i, 2] = c2[r_i]
                    R_loc[r_i, 3] = c3[r_i]
                    rhs_loc[r_i] = rhs_blk[r_i]
        else:
            if blk_count >= 4:
                _hh_qr_soa_p4(c0, c1, c2, c3, rhs_blk, blk_count)
                row_buf[0] = c0[0]
                row_buf[1] = c1[0]
                row_buf[2] = c2[0]
                row_buf[3] = c3[0]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[0], 4)
                row_buf[0] = 0.0
                row_buf[1] = c1[1]
                row_buf[2] = c2[1]
                row_buf[3] = c3[1]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[1], 4)
                row_buf[0] = 0.0
                row_buf[1] = 0.0
                row_buf[2] = c2[2]
                row_buf[3] = c3[2]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[2], 4)
                row_buf[0] = 0.0
                row_buf[1] = 0.0
                row_buf[2] = 0.0
                row_buf[3] = c3[3]
                _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[3], 4)
            else:
                for r_i in range(blk_count):
                    row_buf[0] = c0[r_i]
                    row_buf[1] = c1[r_i]
                    row_buf[2] = c2[r_i]
                    row_buf[3] = c3[r_i]
                    _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[r_i], 4)


########################################################################################


@njit(cache=True)
def _tsqr_general_chunk(
    s_row: np.ndarray,
    cashflow_pv: np.ndarray,
    j0: int,
    j1: int,
    strike_price: float,
    is_call: bool,
    exp_rt: float,
    mid: float,
    inv_span: float,
    poly_degree: int,
    fit_type_value: int,
    blk_size: int,
    R_loc: np.ndarray,
    rhs_loc: np.ndarray,
    B_blk: np.ndarray,
    rhs_blk: np.ndarray,
    row_buf: np.ndarray,
) -> None:
    """Parallel-chunk blocked Householder TSQR for arbitrary poly_degree."""
    p = poly_degree + 1
    for r_i in range(p):
        rhs_loc[r_i] = 0.0
        for c_i in range(p):
            R_loc[r_i, c_i] = 0.0

    blk_count = 0
    initialized = False

    for j in range(j0, j1):
        s_val = s_row[j]
        if is_call:
            if s_val <= strike_price:
                continue
        else:
            if s_val >= strike_price:
                continue

        u = (s_val - mid) * inv_span if inv_span != 0.0 else 0.0
        y = cashflow_pv[j] * exp_rt
        _eval_poly_basis(u, fit_type_value, poly_degree, row_buf)
        for col in range(p):
            B_blk[blk_count, col] = row_buf[col]
        rhs_blk[blk_count] = y
        blk_count += 1

        if blk_count == blk_size:
            _hh_qr_block(B_blk, rhs_blk, blk_size, p)
            if not initialized:
                for r_i in range(p):
                    for c_i in range(r_i, p):
                        R_loc[r_i, c_i] = B_blk[r_i, c_i]
                    rhs_loc[r_i] = rhs_blk[r_i]
                initialized = True
            else:
                for r_i in range(p):
                    for c_i in range(r_i):
                        row_buf[c_i] = 0.0
                    for c_i in range(r_i, p):
                        row_buf[c_i] = B_blk[r_i, c_i]
                    _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[r_i], p)
            blk_count = 0

    if blk_count > 0:
        if not initialized:
            if blk_count >= p:
                _hh_qr_block(B_blk, rhs_blk, blk_count, p)
                for r_i in range(p):
                    for c_i in range(r_i, p):
                        R_loc[r_i, c_i] = B_blk[r_i, c_i]
                    rhs_loc[r_i] = rhs_blk[r_i]
            else:
                for r_i in range(blk_count):
                    for c_i in range(p):
                        R_loc[r_i, c_i] = B_blk[r_i, c_i]
                    rhs_loc[r_i] = rhs_blk[r_i]
        else:
            if blk_count >= p:
                _hh_qr_block(B_blk, rhs_blk, blk_count, p)
                for r_i in range(p):
                    for c_i in range(r_i):
                        row_buf[c_i] = 0.0
                    for c_i in range(r_i, p):
                        row_buf[c_i] = B_blk[r_i, c_i]
                    _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[r_i], p)
            else:
                for r_i in range(blk_count):
                    for c_i in range(p):
                        row_buf[c_i] = B_blk[r_i, c_i]
                    _givens_fold(R_loc, rhs_loc, row_buf, rhs_blk[r_i], p)


########################################################################################


@njit(cache=True, parallel=True)
def _generate_paths_numba(
    g: np.ndarray,
    spot_price: float,
    strike_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    sigma: float,
    dt: float,
    times: np.ndarray,
    is_call: bool,
    is_american: bool,
    use_sobol: bool,
    st: np.ndarray,
    cashflow_pv: np.ndarray,
) -> None:
    """Fused path simulation with exact per-step forward normalization."""
    num_steps = g.shape[1]
    num_paths = len(cashflow_pv)
    half = num_paths // 2
    drift = (risk_free_rate - dividend_yield - 0.5 * sigma * sigma) * dt
    exp_2_drift = np.exp(2.0 * drift)
    vol_rootdt = sigma * np.sqrt(dt)
    r_minus_q = risk_free_rate - dividend_yield
    df_T = np.exp(-risk_free_rate * times[num_steps])

    s_cur = np.full(num_paths, spot_price, dtype=np.float64)
    if half >= 4096:
        nc = 16
    elif half >= 512:
        nc = 8
    elif half < 64:
        nc = 1
    else:
        nc = half // 64
    partial = np.empty(nc, dtype=np.float64)
    chunk_size = (half + nc - 1) // nc
    cs_sobol = (num_paths + nc - 1) // nc

    for it in range(num_steps):
        if not use_sobol:
            for c in prange(nc):
                j0 = c * chunk_size
                j1 = min(j0 + chunk_size, half)
                s_acc = 0.0
                for j in range(j0, j1):
                    e_pos = np.exp(drift + vol_rootdt * g[j, it])
                    s_p = s_cur[j] * e_pos
                    s_n = s_cur[j + half] * (exp_2_drift / e_pos)
                    s_cur[j] = s_p
                    s_cur[j + half] = s_n
                    s_acc += s_p + s_n
                partial[c] = s_acc
        else:
            for c in prange(nc):
                j0 = c * cs_sobol
                j1 = min(j0 + cs_sobol, num_paths)
                s_acc = 0.0
                for j in range(j0, j1):
                    s_val = s_cur[j] * np.exp(drift + vol_rootdt * g[j, it])
                    s_cur[j] = s_val
                    s_acc += s_val
                partial[c] = s_acc

        total_sum = 0.0
        for c in range(nc):
            total_sum += partial[c]

        fexact = spot_price * np.exp(r_minus_q * times[it + 1])
        scale = (fexact * num_paths) / total_sum if total_sum > 0.0 else 1.0

        if it == num_steps - 1:
            if is_call:
                for j in prange(num_paths):
                    s_val = s_cur[j] * scale
                    if s_val > strike_price:
                        cashflow_pv[j] = (s_val - strike_price) * df_T
                    else:
                        cashflow_pv[j] = 0.0
            else:
                for j in prange(num_paths):
                    s_val = s_cur[j] * scale
                    if strike_price > s_val:
                        cashflow_pv[j] = (strike_price - s_val) * df_T
                    else:
                        cashflow_pv[j] = 0.0
        elif is_american:
            st_row = st[it]
            for j in prange(num_paths):
                st_row[j] = s_cur[j] * scale
        else:
            for j in prange(num_paths):
                s_cur[j] *= scale


########################################################################################


@njit(cache=True, parallel=True)
def _backward_induction_numba(
    st: np.ndarray,
    cashflow_pv: np.ndarray,
    strike_price: float,
    risk_free_rate: float,
    times: np.ndarray,
    poly_degree: int,
    fit_type_value: int,
    is_call: bool,
) -> None:
    """Fused backward LSMC induction with 1D PV cashflow and parallel TSQR."""
    num_steps_m1 = st.shape[0]
    num_paths = st.shape[1]
    p = poly_degree + 1
    blk_size = 128
    if num_paths >= 2048:
        nc = 16
    elif num_paths >= 512:
        nc = 8
    else:
        nc = 1
    cs = (num_paths + nc - 1) // nc

    # Pre-allocate tiny L1/L2 scratch buffers once across all time steps
    cc = np.empty(nc, dtype=np.int64)
    cmin = np.empty(nc, dtype=np.float64)
    cmax = np.empty(nc, dtype=np.float64)
    R_chunks = np.empty((nc, p, p), dtype=np.float64)
    rhs_chunks = np.empty((nc, p), dtype=np.float64)
    rhs_blk_chunks = np.empty((nc, blk_size), dtype=np.float64)
    R_tot = np.empty((p, p), dtype=np.float64)
    rhs_tot = np.empty(p, dtype=np.float64)
    coeffs = np.empty(p, dtype=np.float64)
    rcond_eps = 2.220446049250313e-16

    if poly_degree == 3:
        c0_chunks = np.empty((nc, blk_size), dtype=np.float64)
        c1_chunks = np.empty((nc, blk_size), dtype=np.float64)
        c2_chunks = np.empty((nc, blk_size), dtype=np.float64)
        c3_chunks = np.empty((nc, blk_size), dtype=np.float64)
        row4_chunks = np.empty((nc, 4), dtype=np.float64)
    else:
        B_chunks = np.empty((nc, blk_size, p), dtype=np.float64)
        row_chunks = np.empty((nc, p), dtype=np.float64)

    for it in range(num_steps_m1 - 1, -1, -1):
        s_row = st[it]

        # Pass 1: Parallel ITM count and domain [xmin, xmax]
        for c in prange(nc):
            j0 = c * cs
            j1 = min(j0 + cs, num_paths)
            cnt = 0
            mn = 1e308
            mx = -1e308
            if is_call:
                for j in range(j0, j1):
                    v = s_row[j]
                    if v > strike_price:
                        cnt += 1
                        if v < mn:
                            mn = v
                        if v > mx:
                            mx = v
            else:
                for j in range(j0, j1):
                    v = s_row[j]
                    if v < strike_price:
                        cnt += 1
                        if v < mn:
                            mn = v
                        if v > mx:
                            mx = v
            cc[c] = cnt
            cmin[c] = mn
            cmax[c] = mx

        n_itm = 0
        xmin = 1e308
        xmax = -1e308
        for c in range(nc):
            cnt_c = cc[c]
            if cnt_c > 0:
                n_itm += cnt_c
                if cmin[c] < xmin:
                    xmin = cmin[c]
                if cmax[c] > xmax:
                    xmax = cmax[c]

        if n_itm <= poly_degree:
            continue

        t_it = times[it + 1]
        exp_rt = np.exp(risk_free_rate * t_it)
        exp_neg_rt = np.exp(-risk_free_rate * t_it)
        if xmax > xmin:
            inv_span = 2.0 / (xmax - xmin)
            mid = 0.5 * (xmax + xmin)
        else:
            inv_span = 0.0
            mid = xmin

        # Pass 2: Parallel blocked Householder TSQR + Givens folding
        if poly_degree == 3:
            for c in prange(nc):
                j0 = c * cs
                j1 = min(j0 + cs, num_paths)
                _tsqr_p4_chunk(
                    s_row,
                    cashflow_pv,
                    j0,
                    j1,
                    strike_price,
                    is_call,
                    exp_rt,
                    mid,
                    inv_span,
                    fit_type_value,
                    R_chunks[c],
                    rhs_chunks[c],
                    c0_chunks[c],
                    c1_chunks[c],
                    c2_chunks[c],
                    c3_chunks[c],
                    rhs_blk_chunks[c],
                    row4_chunks[c],
                )
        else:
            for c in prange(nc):
                j0 = c * cs
                j1 = min(j0 + cs, num_paths)
                _tsqr_general_chunk(
                    s_row,
                    cashflow_pv,
                    j0,
                    j1,
                    strike_price,
                    is_call,
                    exp_rt,
                    mid,
                    inv_span,
                    poly_degree,
                    fit_type_value,
                    blk_size,
                    R_chunks[c],
                    rhs_chunks[c],
                    B_chunks[c],
                    rhs_blk_chunks[c],
                    row_chunks[c],
                )

        initialized = False
        for c in range(nc):
            if cc[c] == 0:
                continue
            if not initialized:
                for r_i in range(p):
                    for c_i in range(p):
                        R_tot[r_i, c_i] = R_chunks[c, r_i, c_i]
                    rhs_tot[r_i] = rhs_chunks[c, r_i]
                initialized = True
            else:
                for r_i in range(p):
                    for c_i in range(p):
                        if poly_degree == 3:
                            row4_chunks[0, c_i] = R_chunks[c, r_i, c_i]
                        else:
                            row_chunks[0, c_i] = R_chunks[c, r_i, c_i]
                    if poly_degree == 3:
                        _givens_fold(R_tot, rhs_tot, row4_chunks[0], rhs_chunks[c, r_i], p)
                    else:
                        _givens_fold(R_tot, rhs_tot, row_chunks[0], rhs_chunks[c, r_i], p)

        # Back-substitution with SVD fallback for rank-deficient / near-singular R_tot
        r0 = abs(R_tot[0, 0])
        tol = max(1, n_itm) * rcond_eps * r0
        ill = False
        for r_i in range(p):
            if abs(R_tot[r_i, r_i]) <= tol:
                ill = True
                break

        if not ill:
            for r_i in range(p - 1, -1, -1):
                sv = rhs_tot[r_i]
                for c_i in range(r_i + 1, p):
                    sv -= R_tot[r_i, c_i] * coeffs[c_i]
                coeffs[r_i] = sv / R_tot[r_i, r_i]
        else:
            rcond = max(1, n_itm) * rcond_eps
            c_svd, _, _, _ = np.linalg.lstsq(R_tot, rhs_tot, rcond=rcond)
            for r_i in range(p):
                coeffs[r_i] = c_svd[r_i]

        # Pass 3: Parallel register-only evaluation and cashflow update on ITM paths
        for j in prange(num_paths):
            s_val = s_row[j]
            if is_call:
                if s_val <= strike_price:
                    continue
                pay = s_val - strike_price
            else:
                if s_val >= strike_price:
                    continue
                pay = strike_price - s_val
            u = (s_val - mid) * inv_span if inv_span != 0.0 else 0.0
            cont = _eval_poly_scalar(u, fit_type_value, poly_degree, coeffs)
            if cont < 0.0:
                cont = 0.0
            if pay > cont:
                cashflow_pv[j] = pay * exp_neg_rt


########################################################################################


def equity_lsmc(
    spot_price,
    risk_free_rate,
    dividend_yield,
    sigma,
    num_paths,
    num_steps_per_year,
    time_to_expiry,
    opt_type_value,
    strike_price,
    poly_degree,
    fit_type_value,
    use_sobol,
    seed,
):
    """Value an American or European vanilla option using Longstaff-Schwartz MC."""

    if fit_type_value not in (
        BoundaryFitTypes.HERMITE_E.value,
        BoundaryFitTypes.LAGUERRE.value,
        BoundaryFitTypes.HERMITE.value,
        BoundaryFitTypes.LEGENDRE.value,
        BoundaryFitTypes.CHEBYCHEV.value,
        BoundaryFitTypes.POLYNOMIAL.value,
    ):
        raise ValueError(f"Unknown fit type: {fit_type_value}")

    if num_paths <= 0:
        raise FinError("num_paths must be positive.")

    if poly_degree < 0:
        raise FinError("poly_degree must be non-negative.")

    if time_to_expiry < 0.0:
        raise FinError("time_to_expiry must be non-negative.")

    rng = np.random.default_rng(seed)

    num_steps = int(num_steps_per_year * time_to_expiry)
    num_steps = max(num_steps, 1)

    num_times = num_steps + 1
    dt = time_to_expiry / num_steps
    times = np.linspace(0.0, time_to_expiry, num_times)

    n_paths = int(num_paths)
    if n_paths % 2 == 1:
        n_paths += 1
    half_num_paths = n_paths // 2

    is_call = opt_type_value in (
        OptionTypes.AMERICAN_CALL.value,
        OptionTypes.EUROPEAN_CALL.value,
    )
    is_american = opt_type_value in (
        OptionTypes.AMERICAN_CALL.value,
        OptionTypes.AMERICAN_PUT.value,
    )
    sobol_flag = bool(use_sobol)

    cashflow_pv = np.empty(n_paths, dtype=np.float64)

    if sobol_flag:
        g = get_gaussian_sobol(n_paths, num_steps)
    else:
        g = rng.standard_normal((half_num_paths, num_steps))

    if is_american and num_steps > 1:
        st = np.empty((num_steps - 1, n_paths), dtype=np.float64)
    else:
        st = np.empty((1, 1), dtype=np.float64)

    _generate_paths_numba(
        g,
        float(spot_price),
        float(strike_price),
        float(risk_free_rate),
        float(dividend_yield),
        float(sigma),
        float(dt),
        times,
        is_call,
        is_american,
        sobol_flag,
        st,
        cashflow_pv,
    )

    if is_american and num_steps > 1:
        _backward_induction_numba(
            st,
            cashflow_pv,
            float(strike_price),
            float(risk_free_rate),
            times,
            int(poly_degree),
            int(fit_type_value),
            is_call,
        )

    value = float(np.mean(cashflow_pv))

    if is_american:
        if is_call:
            intrinsic_0 = max(float(spot_price) - float(strike_price), 0.0)
        else:
            intrinsic_0 = max(float(strike_price) - float(spot_price), 0.0)
        if intrinsic_0 > value:
            value = intrinsic_0

    return value


########################################################################################
