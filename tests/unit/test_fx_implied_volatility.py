"""Tests of FXVanillaOption.implied_volatility() for all option types."""

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.utils.date import Date
from financepy.utils.global_types import OptionTypes

EUROPEAN_CALL = OptionTypes.EUROPEAN_CALL
EUROPEAN_PUT = OptionTypes.EUROPEAN_PUT
AMERICAN_CALL = OptionTypes.AMERICAN_CALL
AMERICAN_PUT = OptionTypes.AMERICAN_PUT

VALUE_DT = Date(13, 2, 2018)
MODEL = BlackScholes(0.20)

########################################################################################


def _option_and_args(opt_type, days, spot, r_d, r_f):

    option = FXVanillaOption(
        VALUE_DT.add_days(days), 1.25, "EURUSD", opt_type, 1000000, "USD"
    )
    args = (
        VALUE_DT,
        spot,
        FlatDiscountCurve(VALUE_DT, r_d),
        FlatDiscountCurve(VALUE_DT, r_f),
    )
    return option, args


########################################################################################


@pytest.mark.parametrize(
    "opt_type, days, spot, r_d, r_f, volatility",
    [
        # At a volatility of 20% these options hardly have a vega
        (EUROPEAN_CALL, 61, 0.8189, 0.0387, 0.0357, 0.6164),
        (EUROPEAN_CALL, 234, 1.9745, 0.0364, 0.0369, 0.6328),
        (EUROPEAN_PUT, 140, 1.8347, 0.0210, 0.0431, 0.4944),
        (AMERICAN_CALL, 507, 0.7863, 0.0113, 0.0319, 0.6226),
        (AMERICAN_CALL, 91, 1.9591, 0.0188, -0.0062, 0.3049),
        (AMERICAN_PUT, 226, 1.8656, 0.0013, 0.0066, 0.5697),
        (AMERICAN_PUT, 46, 1.4805, 0.0595, 0.0092, 0.6697),
        # Low and high volatilities, close to the strike
        (EUROPEAN_CALL, 365, 1.25, 0.03, 0.02, 0.01),
        (EUROPEAN_PUT, 365, 1.25, 0.03, 0.02, 3.0),
        (AMERICAN_CALL, 365, 1.25, 0.03, 0.02, 0.01),
        (AMERICAN_PUT, 365, 1.25, 0.03, 0.02, 3.0),
        # The price is about 1e-9
        (EUROPEAN_CALL, 100, 0.85, 0.02, 0.03, 0.1411),
    ],
)
def test_implied_volatility_is_the_one_of_the_price(
    opt_type, days, spot, r_d, r_f, volatility
):
    option, args = _option_and_args(opt_type, days, spot, r_d, r_f)
    price = option.value(*args, BlackScholes(volatility))["v"]

    implied = option.implied_volatility(*args, MODEL, price)

    assert implied == pytest.approx(volatility, abs=1e-5)


########################################################################################


@pytest.mark.parametrize(
    "opt_type, spot, price",
    [
        (EUROPEAN_CALL, 1.35, 0.05),
        (EUROPEAN_PUT, 1.15, 0.05),
        (AMERICAN_CALL, 1.35, 0.05),
        (AMERICAN_PUT, 1.15, 0.05),
        # More than the spot rate or the strike
        (EUROPEAN_CALL, 1.35, 1.36),
        (EUROPEAN_PUT, 1.15, 1.26),
        (AMERICAN_CALL, 1.35, 1.36),
        (AMERICAN_PUT, 1.15, 1.26),
    ],
)
def test_implied_volatility_of_an_impossible_price_is_nan(opt_type, spot, price):

    option, args = _option_and_args(opt_type, 365, spot, 0.03, 0.02)

    assert np.isnan(option.implied_volatility(*args, MODEL, price))


########################################################################################


def test_implied_volatility_of_an_option_to_exercise_at_once_is_zero():
    """This is its price for all low volatilities."""

    option, args = _option_and_args(AMERICAN_PUT, 365, 0.70, 0.05, 0.01)
    price = option.value(*args, BlackScholes(0.05))["v"]

    assert option.implied_volatility(*args, MODEL, price) == 0.0
