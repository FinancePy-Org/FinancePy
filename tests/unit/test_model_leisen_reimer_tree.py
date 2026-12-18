# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""Theta of leisen_reimer_tree against values that do not use its code: the
Black-Scholes theta for European options and a CRR tree written here for
American options. Theta is per year.

The LR tree is centred on the strike, so u * d is not 1 and the middle node two
steps on is not at the stock price unless it equals the strike."""

from math import erf, exp, log, pi, sqrt

import numpy as np
import pytest

from financepy.models.equity_crr_tree import leisen_reimer_tree
from financepy.utils.global_types import OptionTypes

STRIKE = 100.0
VOL = 0.30
RATE = 0.05
NUM_STEPS = 201

# With 201 steps the largest error below is 0.016 for the Europeans and 0.005
# for the Americans, against the reference. Before the fix the off-strike cases
# were wrong by 3.4 or more.
TOLERANCE = 0.03

########################################################################################


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_pdf(x):
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def black_scholes_theta(spot, t, q, is_call):
    """Theta per year of a European option, -dV/dt from the closed form."""

    d1 = (log(spot / STRIKE) + (RATE - q + 0.5 * VOL**2) * t) / (VOL * sqrt(t))
    d2 = d1 - VOL * sqrt(t)
    decay = -spot * exp(-q * t) * norm_pdf(d1) * VOL / (2.0 * sqrt(t))

    if is_call:
        return (
            decay
            - RATE * STRIKE * exp(-RATE * t) * norm_cdf(d2)
            + q * spot * exp(-q * t) * norm_cdf(d1)
        )

    return (
        decay
        + RATE * STRIKE * exp(-RATE * t) * norm_cdf(-d2)
        - q * spot * exp(-q * t) * norm_cdf(-d1)
    )


def american_tree_theta(spot, t, q, is_call, num_steps=4000):
    """Theta of an American option from a CRR tree, the mean over num_steps and
    num_steps + 1. In CRR u * d = 1, so the middle node two steps on is at the
    stock price and theta is its value less today's over two time steps."""

    phi = 1.0 if is_call else -1.0
    thetas = []

    for n in (num_steps, num_steps + 1):
        dt = t / n
        up = exp(VOL * sqrt(dt))
        p = (exp((RATE - q) * dt) - 1.0 / up) / (up - 1.0 / up)
        spots = spot * up ** np.arange(-n, n + 1, 2.0)
        values = np.maximum(phi * (spots - STRIKE), 0.0)

        values_by_step = {}

        for step in range(n - 1, -1, -1):
            spots = spots[1:] / up
            hold = exp(-RATE * dt) * (p * values[1:] + (1.0 - p) * values[:-1])
            values = np.maximum(phi * (spots - STRIKE), hold)

            if step <= 2:
                values_by_step[step] = values

        middle_in_two_steps = values_by_step[2][1]
        thetas.append((middle_in_two_steps - values_by_step[0][0]) / (2.0 * dt))

    return np.mean(thetas)


def lr_theta(spot, t, q, opt_type):
    return leisen_reimer_tree(
        spot, RATE, q, VOL, NUM_STEPS, t, opt_type.value, STRIKE
    )["theta"]


########################################################################################


@pytest.mark.parametrize(
    "spot, t, q, opt_type",
    [
        (90.0, 0.5, 0.0, OptionTypes.EUROPEAN_PUT),
        (70.0, 1.0, 0.0, OptionTypes.EUROPEAN_CALL),
        (110.0, 2.0, 0.03, OptionTypes.EUROPEAN_CALL),
        (130.0, 1.0, 0.02, OptionTypes.EUROPEAN_PUT),
        # At the strike u * d is 1, so this case also passed before the fix.
        (100.0, 1.0, 0.0, OptionTypes.EUROPEAN_PUT),
    ],
)
def test_european_theta_is_black_scholes(spot, t, q, opt_type):

    is_call = opt_type is OptionTypes.EUROPEAN_CALL
    expected = black_scholes_theta(spot, t, q, is_call)

    assert lr_theta(spot, t, q, opt_type) == pytest.approx(expected, abs=TOLERANCE)


########################################################################################


@pytest.mark.parametrize(
    "spot, t, q, opt_type",
    [
        (90.0, 0.5, 0.0, OptionTypes.AMERICAN_PUT),
        (120.0, 1.0, 0.0, OptionTypes.AMERICAN_PUT),
        (110.0, 1.0, 0.04, OptionTypes.AMERICAN_CALL),
    ],
)
def test_american_theta_matches_crr_tree(spot, t, q, opt_type):

    is_call = opt_type is OptionTypes.AMERICAN_CALL
    expected = american_tree_theta(spot, t, q, is_call)

    assert lr_theta(spot, t, q, opt_type) == pytest.approx(expected, abs=TOLERANCE)


########################################################################################


def test_exercised_american_put_has_no_theta():
    """Deep in the money the put is exercised at once and at the next steps, so
    its value K - S does not change as time passes."""

    assert lr_theta(60.0, 1.0, 0.0, OptionTypes.AMERICAN_PUT) == pytest.approx(
        0.0, abs=1e-8
    )
