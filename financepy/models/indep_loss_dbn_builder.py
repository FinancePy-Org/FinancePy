# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from typing import Sequence

from numba import njit, float64, int64
import numpy as np

from ..utils.math import pair_gcd


########################################################################################


@njit(float64[:](int64, float64[:], float64[:]), fastmath=True, cache=True)
def indep_loss_dbn_hetero_adj_binomial(
    num_credits: int, cond_probs: Sequence[float], loss_ratio: Sequence[float]
) -> np.ndarray:
    """Adjusted binomial on an average-loss grid (D. O'Kane).

    Loss ratios must be non-negative and sum to num_credits. Match the
    conditional mean and, where admissible, the variance. Otherwise use
    the closest variance attainable within this particular adjustment
    family while retaining non-negative probabilities and the mean.
    """
    if num_credits < 0 or len(cond_probs) != num_credits or len(loss_ratio) != num_credits:
        raise ValueError("Inconsistent credit array sizes")

    indep_dbn = np.zeros(num_credits + 1)
    if num_credits == 0:
        indep_dbn[0] = 1.0
        return indep_dbn

    # Compute mean and exact variance in a single pass.
    mean_loss = 0.0
    v_exact = 0.0
    total_ratio = 0.0
    for i in range(num_credits):
        pi = cond_probs[i]
        ri = loss_ratio[i]
        if pi < 0.0 or pi > 1.0 or ri < 0.0:
            raise ValueError("Invalid probability or loss ratio")
        total_ratio += ri
        mean_loss += ri * pi
        v_exact += ri * ri * pi * (1.0 - pi)

    if abs(total_ratio - num_credits) > 1e-8 * num_credits:
        raise ValueError("Loss ratios must sum to num_credits")

    p = mean_loss / num_credits
    if p <= 0.0:
        indep_dbn[0] = 1.0
        return indep_dbn
    if p >= 1.0:
        indep_dbn[num_credits] = 1.0
        return indep_dbn

    # Endpoint recursion is fast for typical index portfolios.
    # If its starting mass underflows or is subnormal, use a recurrence
    # centred on the mode, followed by normalisation.
    if p < 0.5:
        seed = (1.0 - p) ** num_credits
    else:
        seed = p ** num_credits

    if seed < 1e-280:
        mode = min(int((num_credits + 1) * p), num_credits)
        indep_dbn[mode] = 1.0
        ratio = p / (1.0 - p)
        for i in range(mode + 1, num_credits + 1):
            indep_dbn[i] = indep_dbn[i - 1] * ratio * (num_credits - i + 1.0) / i
        ratio = (1.0 - p) / p
        for i in range(mode - 1, -1, -1):
            indep_dbn[i] = indep_dbn[i + 1] * ratio * (i + 1.0) / (num_credits - i)
        indep_dbn /= np.sum(indep_dbn)
    elif p < 0.5:
        ratio = p / (1.0 - p)
        indep_dbn[0] = seed
        for i in range(1, num_credits + 1):
            indep_dbn[i] = indep_dbn[i - 1] * ratio * (num_credits - i + 1.0) / i
    else:
        ratio = (1.0 - p) / p
        indep_dbn[num_credits] = seed
        for i in range(num_credits - 1, -1, -1):
            indep_dbn[i] = indep_dbn[i + 1] * ratio * (i + 1.0) / (num_credits - i)

    v_approx = num_credits * p * (1.0 - p)
    mean_below = min(int(np.floor(mean_loss)), num_credits - 1)
    mean_above = mean_below + 1
    theta = mean_loss - mean_below
    v_min = theta * (1.0 - theta)
    denom = v_approx - v_min

    if denom <= 1e-14:
        return indep_dbn

    alpha = (v_exact - v_min) / denom

    # The adjustment is a mixture of the binomial and a two-point
    # distribution. Alpha may exceed 1, but only until one of the two
    # modified probabilities becomes zero. Bound alpha to this interval.
    alpha = max(alpha, 0.0)
    w_below = 1.0 - theta
    w_above = theta
    b_below = indep_dbn[mean_below]
    b_above = indep_dbn[mean_above]
    if w_below > b_below:
        alpha = min(alpha, w_below / (w_below - b_below))
    if w_above > b_above:
        alpha = min(alpha, w_above / (w_above - b_above))

    for i in range(num_credits + 1):
        indep_dbn[i] *= alpha

    # max guards against tiny negative round-off at the admissible limit.
    indep_dbn[mean_below] = max(0.0, alpha * b_below + (1.0 - alpha) * w_below)
    indep_dbn[mean_above] = max(0.0, alpha * b_above + (1.0 - alpha) * w_above)
    return indep_dbn


########################################################################################


@njit(float64(float64[:]), fastmath=True, cache=True)
def portfolio_gcd(actual_losses: Sequence[float]) -> float:
    """GCD of loss amounts rounded to a grid of 1e-6."""
    scaling = 1_000_000
    temp = 0
    for i_credit in range(len(actual_losses)):
        
        num2 = int(round(abs(actual_losses[i_credit]) * scaling))
        
        if num2 != 0:
            if temp == 0:
                temp = num2
            else:
                temp = pair_gcd(temp, num2)
    return temp / scaling


########################################################################################


@njit(float64[:](int64, float64[:], float64[:]), fastmath=True, cache=True)
def indep_loss_dbn_recursion_gcd_old(
    num_credits: int, cond_default_probs: Sequence[float], loss_units: Sequence[float]
) -> np.ndarray:
    """Exact independent loss recursion on a non-negative integer grid."""
    if num_credits < 0 or len(cond_default_probs) != num_credits or len(loss_units) != num_credits:
        raise ValueError("Inconsistent credit array sizes")

    num_loss_units = 1
    for i in range(num_credits):
        loss = int(round(loss_units[i]))
        if loss < 0 or abs(loss_units[i] - loss) > 1e-8:
            raise ValueError("Loss units must be non-negative integers")
        num_loss_units += loss

    dbn = np.zeros(num_loss_units)
    dbn[0] = 1.0
    max_loss = 0

    for i_credit in range(num_credits):
        p = cond_default_probs[i_credit]
        if p < 0.0 or p > 1.0:
            raise ValueError("Invalid conditional default probability")
        loss = int(round(loss_units[i_credit]))
        if loss == 0 or p == 0.0:
            continue

        q = 1.0 - p
        new_max = max_loss + loss

        # Newly reachable loss levels (no old mass at these levels).
        for k in range(new_max, max(max_loss, loss - 1), -1):
            dbn[k] = p * dbn[k - loss]

        # Levels accessible with and without default. Descending order
        # preserves the old value of dbn[k-loss].
        for k in range(max_loss, loss - 1, -1):
            dbn[k] = q * dbn[k] + p * dbn[k - loss]

        # Levels below this credit's loss can only occur without default.
        for k in range(min(loss, max_loss + 1)):
            dbn[k] *= q

        max_loss = new_max

    return dbn

########################################################################################


@njit(float64[:](int64, float64[:], float64[:]),
      fastmath=True, cache=True)
def indep_loss_dbn_recursion_gcd(
    num_credits: int,
    cond_default_probs: np.ndarray,
    loss_units: np.ndarray,
) -> np.ndarray:
    """
    Calculate the conditional portfolio loss distribution
    using the Andersen-Sidenius-Basu recursion.

    Loss amounts must be expressed as non-negative integer
    multiples of a common loss unit.

    The default events are assumed to be conditionally
    independent.
    """

    max_loss = 0

    for i in range(num_credits):
        max_loss += int(round(loss_units[i]))

    loss_dbn = np.zeros(max_loss + 1)
    loss_dbn[0] = 1.0

    current_max_loss = 0

    for i in range(num_credits):

        p = cond_default_probs[i]
        n = int(round(loss_units[i]))

        if n == 0:
            continue

        current_max_loss += n

        # Update backwards to avoid overwriting the
        # previous portfolio loss distribution.

        for k in range(current_max_loss, n - 1, -1):
            loss_dbn[k] = (
                loss_dbn[k] * (1.0 - p)
                + loss_dbn[k - n] * p
            )

        for k in range(n):
            loss_dbn[k] *= 1.0 - p

    return loss_dbn
