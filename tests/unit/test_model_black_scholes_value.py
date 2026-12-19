# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""BlackScholes.value for European and American options, with the inputs of
issue 586. The European prices are checked against the closed form."""

from math import erf, exp, log, sqrt

import pytest

from financepy.models.black_scholes import BlackScholes
from financepy.models.bs_american_analytic import BlackScholesAlgorithmTypes
from financepy.models.bs_american_analytic import american_value
from financepy.utils.global_types import OptionTypes

SPOT = 100.0
TIME_TO_EXPIRY = 1.0
STRIKE = 100.0
RATE = 0.05
DIVIDEND = 0.02
VOL = 0.20

# The library prices with the polynomial approximation of N(x) from Hull, which
# moves these prices by about 1e-5 from the closed form computed with erf.
TOLERANCE = 1e-4

########################################################################################


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black_scholes_price(is_call):

    t = TIME_TO_EXPIRY
    d1 = (log(SPOT / STRIKE) + (RATE - DIVIDEND + 0.5 * VOL**2) * t) / (VOL * sqrt(t))
    d2 = d1 - VOL * sqrt(t)
    phi = 1.0 if is_call else -1.0

    return phi * (
        SPOT * exp(-DIVIDEND * t) * norm_cdf(phi * d1)
        - STRIKE * exp(-RATE * t) * norm_cdf(phi * d2)
    )


def model_value(opt_type, bs_type=BlackScholesAlgorithmTypes.DEFAULT):
    return BlackScholes(VOL).value(
        SPOT, TIME_TO_EXPIRY, STRIKE, RATE, DIVIDEND, opt_type, bs_type
    )


########################################################################################


@pytest.mark.parametrize(
    "opt_type", [OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT]
)
def test_european_value_is_black_scholes(opt_type):

    is_call = opt_type is OptionTypes.EUROPEAN_CALL
    expected = black_scholes_price(is_call)

    assert model_value(opt_type) == pytest.approx(expected, abs=TOLERANCE)


def test_european_call_value():

    assert model_value(OptionTypes.EUROPEAN_CALL) == pytest.approx(9.22699, abs=1e-5)


########################################################################################


def test_american_put_value():

    v = model_value(OptionTypes.AMERICAN_PUT)

    assert v == pytest.approx(6.66268, abs=1e-5)
    assert v >= black_scholes_price(is_call=False)


@pytest.mark.parametrize(
    "opt_type", [OptionTypes.AMERICAN_CALL, OptionTypes.AMERICAN_PUT]
)
@pytest.mark.parametrize(
    "bs_type",
    [
        BlackScholesAlgorithmTypes.CRR_TREE,
        BlackScholesAlgorithmTypes.BARONE_ADESI_WHALEY,
        BlackScholesAlgorithmTypes.BJERKSUND_STENSLAND_2002,
    ],
)
def test_american_value_uses_algorithm(opt_type, bs_type):

    expected = american_value(
        SPOT, TIME_TO_EXPIRY, STRIKE, RATE, DIVIDEND, VOL, opt_type, bs_type
    )

    assert model_value(opt_type, bs_type) == pytest.approx(expected, abs=1e-10)
