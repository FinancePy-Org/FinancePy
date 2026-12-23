# Copyright (C) 2026 Dominic O'Kane

import numpy as np

########################################################################################


def swing_lsmc(
    times: np.ndarray,
    forwards: np.ndarray,
    dfs: np.ndarray,
    strike_price: float,
    call_put_sign: int,
    min_exercises: int,
    max_exercises: int,
    volatility: float,
    mean_reversion: float,
    num_paths: int,
    poly_degree: int,
    seed: int,
) -> float:
    """Value of a swing option, per unit of volume, by least squares Monte Carlo.

    The holder may exercise at most once at each time, at least min_exercises
    and at most max_exercises times in total. Each exercise pays S - K
    (call_put_sign = 1) or K - S (call_put_sign = -1).

    The spot price is S(t) = F(t) exp(X(t) - Var[X(t)] / 2), where F is the
    forward curve and dX = -mean_reversion X dt + volatility dW with X(0) = 0.
    This is the one-factor model of Schwartz (1997) fitted to the forward curve.
    With no mean reversion it is Black-Scholes.

    The algorithm of Longstaff and Schwartz (2001) is run backwards for every
    number of exercises already used. At each time the holder exercises if

        payoff + C(used + 1) > C(used)

    where C is the continuation value, regressed on polynomials in X. If too
    few times are left to reach min_exercises then the holder has to exercise,
    even at a loss."""

    num_times = len(times)
    half_num_paths = (num_paths + 1) // 2
    rng = np.random.default_rng(seed)

    # Simulate X exactly, with antithetic paths
    x = np.zeros((num_times, 2 * half_num_paths))
    x_prev = np.zeros(2 * half_num_paths)
    t_prev = 0.0

    for i, t in enumerate(times):
        dt = t - t_prev

        if mean_reversion == 0.0:
            var = dt
        else:
            var = -np.expm1(-2.0 * mean_reversion * dt) / (2.0 * mean_reversion)

        g = rng.standard_normal(half_num_paths)
        g = np.concatenate((g, -g))
        x[i] = x_prev * np.exp(-mean_reversion * dt) + volatility * np.sqrt(var) * g
        x_prev, t_prev = x[i], t

    # cash[k] holds, for each path, the discounted payoffs still to be received
    # by a holder who has used k rights
    cash = np.zeros((max_exercises + 1, 2 * half_num_paths))

    for i in range(num_times - 1, -1, -1):

        # Scale so that the mean of the paths is exactly the forward price
        s = np.exp(x[i])
        s *= forwards[i] / np.mean(s)
        payoff = dfs[i] * call_put_sign * (s - strike_price)

        # At most i rights can have been used before time i
        num_states = min(i + 2, max_exercises + 1)
        basis = np.vander(x[i] / max(np.std(x[i]), 1e-12), poly_degree + 1)
        coeffs = np.linalg.lstsq(basis, cash[:num_states].T, rcond=None)[0]
        continuation = (basis @ coeffs).T

        num_times_left = num_times - 1 - i

        for k in range(num_states - 1):

            if k + num_times_left < min_exercises:
                exercise = True
            else:
                exercise = payoff + continuation[k + 1] > continuation[k]

            # cash[k + 1] has not been updated yet for time i
            cash[k] = np.where(exercise, payoff + cash[k + 1], cash[k])

    return float(np.mean(cash[0]))


########################################################################################
