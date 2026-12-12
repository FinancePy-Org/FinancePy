##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

import numpy as np

from numba import njit


@njit(fastmath=True, cache=True)
def default_times_from_uniforms_numba(u1,
                                      u2,
                                      curve_times,
                                      curve_qs):

    num_credits, num_trials = u1.shape

    corr_times = np.empty(
        (num_credits, 2 * num_trials)
    )

    for i_credit in range(num_credits):

        times = curve_times[i_credit]
        qs = curve_qs[i_credit]

        for i_trial in range(num_trials):

            corr_times[i_credit, i_trial] = (
                uniform_to_default_time(
                    u1[i_credit, i_trial], times, qs
                )
            )

            corr_times[i_credit, i_trial + num_trials] = (
                uniform_to_default_time(
                    u2[i_credit, i_trial], times, qs
                )
            )

    return corr_times


@njit(fastmath=True, cache=True, inline="always")
def _log_ratio(upper, lower):
    """Log survival ratio, avoiding overflow and cancellation near unity."""
    if upper - lower < 1e-8 * lower:
        return np.log1p((upper - lower) / lower)
    if lower < np.finfo(np.float64).tiny:
        return np.log(upper) - np.log(lower)
    return np.log(upper / lower)


@njit(fastmath=True, cache=True, inline="always")
def uniform_to_default_time(u, t, v):
    """Invert positive survival probabilities using flat forward hazards.

    A lone future quote implies a constant hazard from Q(0) = 1. An
    origin alone or a flat tail implies no further default (99999).
    """

    if u <= 0.0:
        return 99999.0

    if u >= 1.0:
        return 0.0

    num_points = len(v)
    if num_points == 1:
        if t[0] <= 0.0 or v[0] >= 1.0:
            return 99999.0
        return t[0] * np.log(u) / np.log(v[0])

    if u <= v[-1]:
        # Extrapolate beyond the final curve node using its last forward hazard.
        left = num_points - 2
        right = num_points - 1
        lam = _log_ratio(v[left], v[right]) / (t[right] - t[left])
        if lam <= 0.0:
            return 99999.0
        tau = t[right] + _log_ratio(v[right], u) / lam
    else:
        # The final node is strictly below u. Skip ties and zero-hazard intervals.
        index = 1
        while u <= v[index]:
            index += 1

        t1 = t[index - 1]
        q1 = v[index - 1]
        t2 = t[index]
        q2 = v[index]
        lam = _log_ratio(q1, q2) / (t2 - t1)
        tau = t1 + _log_ratio(q1, u) / lam

    return tau
