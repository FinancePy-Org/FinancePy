##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

"""
Bivariate Gaussian copula for two default times
-----------------------------------------------

Name i has survival curve Q_i(t) and is alive at time t when X_i < a_i(t),
where a_i(t) = N^-1(Q_i(t)) and (X_1, X_2) are standard normal with
correlation rho. This is the dependence that gauss_default_times simulates.
See Li (2000), "On Default Correlation: A Copula Function Approach", and
O'Kane (2008), "Modelling Single-name and Multi-name Credit Derivatives".

The probability that both names survive to time t is the bivariate normal

    S(t) = Phi2(a_1(t), a_2(t); rho)

Differentiating S with respect to each default time in turn gives the two
first-default densities. Name 1 is the first to default, at time t, with
density

    f_1(t) = h_1(t) Q_1(t) N(d_1(t))

    d_1(t) = (a_2(t) - rho a_1(t)) / sqrt(1 - rho^2)

where h_1 is its hazard rate and N(d_1) is the probability that name 2 is
still alive when name 1 defaults at t. f_2 follows by swapping the names,
and f_1 + f_2 = -dS/dt.

The limits of perfect correlation are handled explicitly, as d is not finite:

    rho = +1    S = min(Q_1, Q_2). The name with the lower survival curve
                defaults first. Where the curves are equal both names
                default at the same instant and each density takes half,
                which is the limit of rho -> 1.

    rho = -1    S = max(Q_1 + Q_2 - 1, 0). Each name defaults on its own
                curve until Q_1 + Q_2 = 1, when a default is certain.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from ..utils.error import FinError
from ..utils.math import M

# Gauss-Legendre points used in each interval of the time grid
NUM_QUAD_POINTS = 16

# N^-1(Q) is unbounded where Q = 1. An interval of the time grid that starts
# at or just after such a time t_0 is integrated in s, with t - t_0
# proportional to s^GRADING.
GRADING = 4

# Close to rho = +/-1 the conditional survival probability N(d) moves from 0
# to 1 in a narrow layer. Intervals are split where d crosses these levels.
LAYER_LEVELS = (-6.0, 0.0, 6.0)

# At rho = +/-1 survival probabilities this close are taken to be equal, so
# that two curves that differ only by rounding default at the same instant
EQUAL_TOL = 1.0e-12

########################################################################################


def _check_correlation(rho):
    if not -1.0 <= rho <= 1.0:
        raise FinError("Correlation must lie in [-1.0, 1.0].")


########################################################################################


def gauss_joint_surv_prob(q1, q2, rho: float):
    """Probability that two names with survival probabilities q1 and q2 both
    survive, in the Gaussian copula with correlation rho."""

    _check_correlation(rho)

    scalar_input = np.ndim(q1) == 0 and np.ndim(q2) == 0
    q1, q2 = np.broadcast_arrays(np.atleast_1d(q1).astype(float), np.atleast_1d(q2).astype(float))

    if rho == 1.0:
        joint = np.minimum(q1, q2)
    elif rho == -1.0:
        joint = np.maximum(q1 + q2 - 1.0, 0.0)
    else:
        # If a name is certain to survive or to default the answer is the
        # smaller of the two probabilities, and N^-1 is not finite.
        joint = np.minimum(q1, q2)
        inside = (q1 > 0.0) & (q1 < 1.0) & (q2 > 0.0) & (q2 < 1.0)
        joint[inside] = M(ndtri(q1[inside]), ndtri(q2[inside]), rho)

    if scalar_input:
        return float(joint[0])

    return joint


########################################################################################


def gauss_cond_surv_prob(q_default, q_other, rho: float):
    """Probability that a name is still alive when the other name defaults,
    in the Gaussian copula with correlation rho. q_default and q_other are
    the survival probabilities of the defaulting name and of the other name
    at the time of the default."""

    _check_correlation(rho)

    scalar_input = np.ndim(q_default) == 0 and np.ndim(q_other) == 0
    q_default, q_other = np.broadcast_arrays(
        np.atleast_1d(q_default).astype(float), np.atleast_1d(q_other).astype(float)
    )

    if abs(rho) == 1.0:
        prob = 0.5 * (np.sign(_perfect_corr_margin(q_default, q_other, rho)) + 1.0)
    else:
        prob = ndtr(_cond_surv_argument(q_default, q_other, rho))

    # A name that cannot have defaulted is alive
    prob = np.where(q_other >= 1.0, 1.0, prob)

    if scalar_input:
        return float(prob[0])

    return prob


########################################################################################


def _perfect_corr_margin(q_default, q_other, rho):
    """For rho = +/-1, a margin that is positive where the other name is
    alive when a name defaults, negative where it has already defaulted and
    zero where the two default at the same instant."""

    if rho == 1.0:
        # One uniform drives both names
        margin = q_other - q_default
    else:
        # The uniforms of the two names add up to one
        margin = q_default + q_other - 1.0

    return np.where(np.abs(margin) <= EQUAL_TOL, 0.0, margin)


########################################################################################


def _cond_surv_argument(q_default, q_other, rho):
    """Argument d of the conditional survival probability N(d), for
    -1 < rho < 1. The probabilities are kept inside (0, 1) so that d is
    finite."""

    eps = np.finfo(float).eps
    tiny = np.finfo(float).tiny
    a_default = ndtri(np.clip(q_default, tiny, 1.0 - eps))
    a_other = ndtri(np.clip(q_other, tiny, 1.0 - eps))

    return (a_other - rho * a_default) / np.sqrt(1.0 - rho * rho)


########################################################################################


def _check_survival_curves(times, q1, q2):
    """Check the times and survival probabilities of the two names."""

    if times.ndim != 1 or len(times) < 2:
        raise FinError("At least two times are needed.")

    if q1.shape != times.shape or q2.shape != times.shape:
        raise FinError("Survival probabilities must have the same length as the times.")

    if np.any(np.diff(times) <= 0.0):
        raise FinError("Times must be increasing.")

    for q in (q1, q2):
        if np.any(q < 0.0) or np.any(q > 1.0) or np.any(np.diff(q) > 0.0):
            raise FinError("Survival probabilities must lie in [0.0, 1.0] and not increase.")


########################################################################################


def gauss_first_default_dbn(
    times: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    rho: float,
    num_points: int = NUM_QUAD_POINTS,
):
    """Distribution of the first default of two names in the Gaussian copula
    with correlation rho.

    The inputs are an increasing vector of times and the survival
    probabilities q1 and q2 of the two names at those times. The hazard rate
    of each name is flat between consecutive times.

    Returns the vectors (t, w1, w2, joint_qs). The weight w1[j] is the
    probability that name 1 defaults first, close to time t[j], and w2[j] is
    the same for name 2, so that for a payoff g paid at the first default if
    it falls between times[0] and times[-1]

        E[g(tau) 1(name i defaults first)] = sum(w_i * g(t))

    The weights are a Gauss-Legendre quadrature of the two first-default
    densities given at the top of this module. joint_qs holds the probability
    that both names survive to each of the input times. It starts from the
    bivariate normal at times[0] and falls by the weights in each interval,
    which is more accurate than evaluating the bivariate normal at each
    time."""

    _check_correlation(rho)

    times = np.asarray(times, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)

    _check_survival_curves(times, q1, q2)

    tiny = np.finfo(float).tiny
    log_q1 = np.log(np.maximum(q1, tiny))
    log_q2 = np.log(np.maximum(q2, tiny))

    widths = np.diff(times)
    h1 = -np.diff(log_q1) / widths
    h2 = -np.diff(log_q2) / widths

    # With the hazard rate of an interval, a name reaches a survival
    # probability of one this long before the start of the interval
    with np.errstate(divide="ignore", invalid="ignore"):
        lag1 = np.where(h1 > 0.0, -log_q1[:-1] / h1, np.inf)
        lag2 = np.where(h2 > 0.0, -log_q2[:-1] / h2, np.inf)

    lag = np.minimum(lag1, lag2)
    graded = lag < widths
    lag = np.where(graded, lag, 0.0)
    s_min = (lag / (lag + widths)) ** (1.0 / GRADING)

    def elapsed_time(interval, s):
        """Time from the start of an interval to its point s in (0, 1), and
        the derivative with respect to s. A graded interval is stretched
        around the time at which N^-1(Q) is not bounded."""
        stretched = s_min[interval] + (1.0 - s_min[interval]) * s
        span = lag[interval] + widths[interval]
        elapsed = span * stretched**GRADING - lag[interval]
        d_elapsed = span * GRADING * stretched ** (GRADING - 1) * (1.0 - s_min[interval])
        is_graded = graded[interval]
        elapsed = np.where(is_graded, elapsed, widths[interval] * s)
        d_elapsed = np.where(is_graded, d_elapsed, widths[interval])
        return elapsed, d_elapsed

    def survival_probs(interval, s):
        """Time and survival probabilities at the point s in (0, 1) of an
        interval of the time grid."""
        elapsed, _ = elapsed_time(interval, s)
        q1_s = np.exp(log_q1[interval] - h1[interval] * elapsed)
        q2_s = np.exp(log_q2[interval] - h2[interval] * elapsed)
        return times[interval] + elapsed, q1_s, q2_s

    x, w = np.polynomial.legendre.leggauss(num_points)
    nodes = 0.5 * (x + 1.0)
    weights = 0.5 * w

    interval, s_start, s_end = _split_at_layers(survival_probs, len(widths), nodes, rho)

    interval = interval[:, None]
    s_width = (s_end - s_start)[:, None]
    s = s_start[:, None] + s_width * nodes

    t, q1_s, q2_s = survival_probs(interval, s)

    dt = elapsed_time(interval, s)[1] * s_width * weights

    w1 = dt * h1[interval] * q1_s * gauss_cond_surv_prob(q1_s, q2_s, rho)
    w2 = dt * h2[interval] * q2_s * gauss_cond_surv_prob(q2_s, q1_s, rho)

    # Probability of a first default in each interval of the time grid
    default_probs = np.bincount(
        interval.ravel(), weights=np.sum(w1 + w2, axis=1), minlength=len(widths)
    )

    start_q = gauss_joint_surv_prob(q1[0], q2[0], rho)
    joint_qs = start_q - np.concatenate(([0.0], np.cumsum(default_probs)))
    joint_qs = np.maximum(joint_qs, 0.0)

    return t.ravel(), w1.ravel(), w2.ravel(), joint_qs


########################################################################################


def _split_at_layers(survival_probs, num_intervals, nodes, rho):
    """Split the intervals of the time grid where the argument d of a
    conditional survival probability N(d) crosses one of LAYER_LEVELS. At
    rho = +/-1 this is where a first-default density jumps.

    Returns, for each piece, the interval it belongs to and its start and
    end in the variable s of survival_probs."""

    intervals = np.arange(num_intervals)

    # Every interval starts a piece at s = 0, and so does every crossing
    piece_interval = list(intervals)
    piece_start = [0.0] * num_intervals

    if rho != 0.0:

        if abs(rho) < 1.0:
            levels = LAYER_LEVELS
        else:
            levels = (0.0,)

        def switch_1(k, s):
            _, q1_s, q2_s = survival_probs(k, s)
            return _switch(q1_s, q2_s, rho)

        def switch_2(k, s):
            _, q1_s, q2_s = survival_probs(k, s)
            return _switch(q2_s, q1_s, rho)

        def distance(s, switch, k, level):
            return switch(k, s) - level

        # Look for a change of sign between the interval ends and the nodes
        grid = np.concatenate([[0.0], nodes, [1.0]])

        for switch in (switch_1, switch_2):

            values = switch(intervals[:, None], grid)

            for level in levels:

                shifted = values - level
                rows, cols = np.nonzero(shifted[:, :-1] * shifted[:, 1:] < 0.0)

                for k, col in zip(rows, cols):
                    crossing = brentq(distance, grid[col], grid[col + 1], args=(switch, k, level))
                    piece_interval.append(k)
                    piece_start.append(crossing)

    order = np.lexsort((piece_start, piece_interval))
    interval = np.array(piece_interval)[order]
    s_start = np.array(piece_start)[order]

    # A piece ends where the next piece of the same interval starts
    s_end = np.append(s_start[1:], 1.0)
    s_end[np.append(np.diff(interval) > 0, True)] = 1.0

    return interval, s_start, s_end


########################################################################################


def _switch(q_default, q_other, rho):
    """The argument d of the conditional survival probability N(d). At
    rho = +/-1, where d is not finite, a function with the same sign."""

    if abs(rho) == 1.0:
        return _perfect_corr_margin(q_default, q_other, rho)

    return _cond_surv_argument(q_default, q_other, rho)
