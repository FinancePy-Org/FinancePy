# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.date import Date
from financepy.products.equity.equity_index_option import EquityIndexOption
from financepy.utils.global_types import OptionTypes
from financepy.models.black import Black, BlackTypes
from financepy.models.equity_crr_tree import crr_tree_val_avg
from financepy.utils.global_vars import G_DAYS_IN_YEAR
from financepy.utils.error import FinError

########################################################################################


def test_equity_european_index_option_price():

    # https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1986.tb04495.x
    # exiray_dt is set so that time to maturity becomes 0.25
    value_dt = Date(8, 5, 2015)
    expiry_dt = Date(7, 8, 2015, hh=6)
    discount_rate = 0.08
    volatility = 0.15
    discount_curve = FlatDiscountCurve(value_dt, discount_rate)
    strike = 100.0
    future_prices = [80.0, 90.0, 100.0, 110.0, 120.0]
    # expected result
    expected_european_call_prices = [0.0027, 0.2529, 2.9321, 10.1752, 19.6239]
    expected_european_put_prices = [19.6067, 10.0549, 2.9321, 0.3732, 0.0199]

    # costruct each opton
    european_call_option = EquityIndexOption(
        expiry_dt, strike, OptionTypes.EUROPEAN_CALL
    )
    european_put_option = EquityIndexOption(expiry_dt, strike, OptionTypes.EUROPEAN_PUT)

    # construct black model
    model_bs_analytical = Black(volatility, implementation_type=BlackTypes.ANALYTICAL)
    for i in range(len(future_prices)):
        price = european_call_option.value(
            value_dt, future_prices[i], discount_curve, model_bs_analytical
        )
        assert round(price, 1) == round(expected_european_call_prices[i], 1)
        price = european_put_option.value(
            value_dt, future_prices[i], discount_curve, model_bs_analytical
        )
        assert round(price, 1) == round(expected_european_put_prices[i], 1)


########################################################################################


@pytest.mark.parametrize(
    "option_type, delta",
    [(OptionTypes.EUROPEAN_CALL, 0.5), (OptionTypes.EUROPEAN_PUT, -0.5)],
)
@pytest.mark.parametrize("volatility", [0.0, 0.2])
def test_european_index_greeks_at_expiry(option_type, delta, volatility):
    expiry_dt = Date(1, 7, 2026)
    curve = FlatDiscountCurve(expiry_dt, 0.04)
    option = EquityIndexOption(expiry_dt, 100.0, option_type)
    args = (expiry_dt, 100.0, curve, Black(volatility))

    # Use Black's expiry conventions even at the money.
    assert option.delta(*args) == delta
    assert option.gamma(*args) == 0.0
    assert option.vega(*args) == 0.0
    assert option.theta(*args) == 0.0


########################################################################################


def test_equity_american_index_option_price():

    # Just check crr_tree_val_avg can called correctly from EquityIndexOption
    # in case of American exercise
    value_dt = Date(8, 5, 2015)
    expiry_dt = Date(7, 8, 2015, hh=6)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    discount_rate = 0.08
    volatility = 0.15
    discount_curve = FlatDiscountCurve(value_dt, discount_rate)
    strike = 100.0
    future_prices = [80.0, 90.0, 100.0, 110.0, 120.0]
    num_steps = 200
    # the futures price has no carry while the option is discounted at the curve rate
    r = -np.log(discount_curve.df(expiry_dt)) / time_to_expiry
    # costruct each opton
    american_call_option = EquityIndexOption(
        expiry_dt, strike, OptionTypes.AMERICAN_CALL
    )
    american_put_option = EquityIndexOption(expiry_dt, strike, OptionTypes.AMERICAN_PUT)
    # construct black model
    model_bs_crr_tree = Black(
        volatility,
        implementation_type=BlackTypes.CRR_TREE,
        num_steps=num_steps,
    )
    for i in range(len(future_prices)):
        price = american_call_option.value(
            value_dt, future_prices[i], discount_curve, model_bs_crr_tree
        )
        result = crr_tree_val_avg(
            future_prices[i],
            r,
            r,
            volatility,
            num_steps,
            time_to_expiry,
            OptionTypes.AMERICAN_CALL.value,
            strike,
            True
        )
        price_expected = result["value"]
        assert round(price, 4) == round(price_expected, 4)
        price = american_put_option.value(
            value_dt, future_prices[i], discount_curve, model_bs_crr_tree
        )
        result = crr_tree_val_avg(
            future_prices[i],
            r,
            r,
            volatility,
            num_steps,
            time_to_expiry,
            OptionTypes.AMERICAN_PUT.value,
            strike,
            True
        )
        price_expected = result["value"]
        assert round(price, 4) == round(price_expected, 4)


########################################################################################


def test_implied_volatility_rejects_expiry_below_one_day():
    """A round trip through the pricer must fail loudly, not return a sentinel.

    implied_volatility() returns -999 when the expiry is under a day. The value
    looks like a number (np.isfinite(-999) is True) and feeds straight back
    into Black, so a caller cannot tell it apart from a real quote. The sibling
    product EquityVanillaOption raises FinError for the same input.
    """

    value_dt = Date(1, 1, 2026)
    expiry_dt = value_dt  # time to expiry is exactly zero
    discount_curve = FlatDiscountCurve(value_dt, 0.03)
    option = EquityIndexOption(expiry_dt, 100.0, OptionTypes.EUROPEAN_CALL)

    with pytest.raises(FinError):
        option.implied_volatility(
            value_dt, 100.0, discount_curve, Black(0.20), 1.0
        )


########################################################################################


@pytest.mark.parametrize("opt_type", [OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT])
def test_european_index_option_greeks_match_finite_differences(opt_type):
    """delta, gamma, vega and theta used to raise FinError because they passed
    the integer option type value to Black, which expects the OptionTypes enum."""

    value_dt = Date(1, 1, 2026)
    expiry_dt = Date(1, 1, 2027)
    forward = 105.0
    vol = 0.25
    discount_curve = FlatDiscountCurve(value_dt, 0.04)
    option = EquityIndexOption(expiry_dt, 100.0, opt_type)
    model = Black(vol)

    def value(f=forward, v=vol, dt=value_dt):
        return option.value(dt, f, FlatDiscountCurve(dt, 0.04), Black(v))

    h = 0.01
    delta_fd = (value(forward + h) - value(forward - h)) / (2.0 * h)
    gamma_fd = (value(forward + h) - 2.0 * value() + value(forward - h)) / h**2
    vega_fd = (value(v=vol + 1e-4) - value(v=vol - 1e-4)) / 2e-4
    theta_fd = (value(dt=value_dt.add_days(1)) - value()) * G_DAYS_IN_YEAR

    assert option.delta(value_dt, forward, discount_curve, model) == pytest.approx(delta_fd, abs=1e-6)
    assert option.gamma(value_dt, forward, discount_curve, model) == pytest.approx(gamma_fd, abs=1e-4)
    assert option.vega(value_dt, forward, discount_curve, model) == pytest.approx(vega_fd, abs=1e-4)
    assert option.theta(value_dt, forward, discount_curve, model) == pytest.approx(theta_fd, abs=5e-3)


########################################################################################


def test_european_index_option_greeks_scale_with_num_options():
    """value() scales with num_options, so the position greeks must too."""

    value_dt = Date(1, 1, 2026)
    expiry_dt = Date(1, 1, 2027)
    discount_curve = FlatDiscountCurve(value_dt, 0.04)
    model = Black(0.25)
    unit = EquityIndexOption(expiry_dt, 100.0, OptionTypes.EUROPEAN_CALL)
    position = EquityIndexOption(expiry_dt, 100.0, OptionTypes.EUROPEAN_CALL, 100.0)

    for greek in ("delta", "gamma", "vega", "theta"):
        expected = 100.0 * getattr(unit, greek)(value_dt, 105.0, discount_curve, model)
        assert getattr(position, greek)(value_dt, 105.0, discount_curve, model) == pytest.approx(expected), greek


########################################################################################


def test_implied_volatility_round_trip_with_num_options():
    """value() scales with num_options, so implied_volatility() must take the
    position price and return the model volatility."""

    value_dt = Date(1, 1, 2026)
    expiry_dt = Date(1, 1, 2027)
    discount_curve = FlatDiscountCurve(value_dt, 0.04)
    model = Black(0.25)
    position = EquityIndexOption(expiry_dt, 100.0, OptionTypes.EUROPEAN_CALL, 10.0)
    price = position.value(value_dt, 105.0, discount_curve, model)
    sigma = position.implied_volatility(value_dt, 105.0, discount_curve, model, price)
    assert sigma == pytest.approx(0.25)
