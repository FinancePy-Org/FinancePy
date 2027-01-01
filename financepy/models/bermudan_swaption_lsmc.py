# Copyright (C) 2026 Dominic O'Kane

import numpy as np

from .g2pp import G2PlusPlus, _b

# With fewer paths than this for each coefficient the regression follows the noise
_MIN_PATHS_PER_COEFF = 20

########################################################################################


def _polynomials(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """Columns x^i * y^j with i + j <= degree."""

    return np.stack(
        [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1
    )


########################################################################################


def _regression_degree(num_fit_paths: int, max_degree: int) -> int:
    """The highest degree, up to max_degree, with enough paths for each of the
    (degree + 1) * (degree + 2) / 2 coefficients. Degree zero is the mean."""

    degree = max_degree
    while degree > 0 and num_fit_paths < _MIN_PATHS_PER_COEFF * (degree + 1) * (degree + 2) / 2:
        degree -= 1
    return degree


########################################################################################


def _simulate_factors(
    model: G2PlusPlus, times: np.ndarray, half_num_paths: int, rng: np.random.Generator
) -> np.ndarray:
    """The two factors at each time as an array [time, factor, path], without
    their drift. The steps are exact. Path i + half_num_paths is the antithetic
    of path i."""

    factors = np.zeros((len(times), 2, 2 * half_num_paths))
    prev, t_prev = np.zeros((2, 2 * half_num_paths)), 0.0

    for i, t in enumerate(times):
        dt = t - t_prev
        _, cov = model.transition_moments(dt)
        sd_x, sd_y = np.sqrt(np.diag(cov))
        corr = np.clip(cov[0, 1] / (sd_x * sd_y), -1.0, 1.0) if sd_x * sd_y > 0.0 else 0.0

        g = rng.standard_normal((2, half_num_paths))
        g = np.concatenate((g, -g), axis=1)

        factors[i, 0] = np.exp(-model.a * dt) * prev[0] + sd_x * g[0]
        factors[i, 1] = np.exp(-model.b * dt) * prev[1] + sd_y * (
            corr * g[0] + np.sqrt(1.0 - corr**2) * g[1]
        )
        prev, t_prev = factors[i], t

    return factors


########################################################################################


def bermudan_swaption_lsmc(
    model: G2PlusPlus,
    exercise_times: np.ndarray,
    exercise_dfs: np.ndarray,
    cpn_times: np.ndarray,
    cpn_flows: np.ndarray,
    cpn_dfs: np.ndarray,
    payer_sign: int,
    num_paths: int,
    poly_degree: int,
    seed: int,
) -> np.ndarray:
    """Present values, per unit of notional, of an option to enter into a swap at
    any of the exercise times, by the least squares Monte Carlo of Longstaff and
    Schwartz (2001) in the two-factor Gaussian model. There is one value for each
    pair of antithetic paths.

    The swap entered at time t exchanges the fixed coupons after t for a floating
    leg that is worth par, so to pay fixed (payer_sign = 1) is worth

        1 - sum_j c_j * P(t, T_j) - P(t, T_n)

    and to receive fixed (payer_sign = -1) is worth minus this. The discount
    factors given are those of today's curve.

    All values are divided by the zero coupon bond that matures at the last
    exercise time U. In the measure of this numeraire P(t, T) / P(t, U) is a
    lognormal martingale. With z = (x, y) the factors less their means and V the
    covariance of z at time t it is

        P(0, T) / P(0, U) * exp(-c.z - c.V.c / 2),  c = B(T - t) - B(U - t)

    where B(s) = (1 - exp(-a * s)) / a, and the same with b. No drift and no
    integral of the short rate has to be simulated, and there is no time
    discretisation error.

    The continuation value is regressed on the polynomials in the two factors up
    to poly_degree, on the paths where exercise pays. If there are few of them
    then the degree is lower. The rule this gives is then applied to a second set
    of paths, independent of the first, and only these are used for the value.
    Any rule is worth at most as much as the best one, so the expected value of
    the result is not above the true value."""

    num_times = len(exercise_times)
    half_num_paths = (num_paths + 1) // 2
    rng = np.random.default_rng(seed)

    # The first set of paths gives the exercise rule, the second one the value
    factors = np.concatenate(
        [_simulate_factors(model, exercise_times, half_num_paths, rng) for _ in range(2)], axis=2
    )
    rule_paths = np.arange(factors.shape[2]) < 2 * half_num_paths

    t_num, df_num = exercise_times[-1], exercise_dfs[-1]

    def bond_loadings(maturity, t):
        return np.array([_b(model.a, maturity - t), _b(model.b, maturity - t)])

    cash = np.zeros(factors.shape[2])

    for i in range(num_times - 1, -1, -1):

        t = exercise_times[i]
        x, y = factors[i]

        # Payments of the swap, with the par value of the floating leg at t
        later = cpn_times > t
        times = np.concatenate(([t], cpn_times[later]))
        dfs = np.concatenate(([exercise_dfs[i]], cpn_dfs[later]))
        flows = np.concatenate(([1.0], -cpn_flows[later]))
        flows[-1] -= 1.0

        _, cov = model.transition_moments(t)
        exercise = np.zeros(len(cash))

        for time, df, flow in zip(times, dfs, flows):
            c = bond_loadings(time, t) - bond_loadings(t_num, t)
            bond = df / df_num * np.exp(-c[0] * x - c[1] * y - 0.5 * c @ cov @ c)
            exercise += payer_sign * flow * bond

        if i == num_times - 1:
            cash = np.maximum(exercise, 0.0)
            continue

        in_the_money = exercise > 0.0
        fit = in_the_money & rule_paths
        if not np.any(fit):
            continue

        # The scales are those of the model. A scale from the paths would let the
        # paths used for the value change a regression that is not of full rank.
        scale_x, scale_y = np.maximum(np.sqrt(np.diag(cov)), 1e-12)
        degree = _regression_degree(np.count_nonzero(fit), poly_degree)
        basis = _polynomials(x[in_the_money] / scale_x, y[in_the_money] / scale_y, degree)
        coeffs = np.linalg.lstsq(basis[rule_paths[in_the_money]], cash[fit], rcond=None)[0]

        cash[in_the_money] = np.where(
            exercise[in_the_money] > basis @ coeffs, exercise[in_the_money], cash[in_the_money]
        )

    values = df_num * cash[~rule_paths]
    return 0.5 * (values[:half_num_paths] + values[half_num_paths:])


########################################################################################
