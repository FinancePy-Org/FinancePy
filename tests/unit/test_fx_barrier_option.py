# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest

from financepy.utils.date import Date
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.fx.fx_barrier_option import FXBarrierOption
from financepy.models.black_scholes import BlackScholes
from financepy.utils.error import FinError
from financepy.utils.global_types import BarrierTypes
from financepy.models.process_simulator import GBMNumericalSchemeTypes
from financepy.models.process_simulator import ProcessTypes


value_dt = Date(1, 1, 2015)
expiry_dt = Date(1, 1, 2016)
currency_pair = "USDJPY"
volatility = 0.20
dom_interest_rate = 0.05
for_interest_rate = 0.02

notional = 1.0
notional_currency = "USD"

drift = dom_interest_rate - for_interest_rate
scheme = GBMNumericalSchemeTypes.ANTITHETIC
process_type = ProcessTypes.GBM_PROCESS
domestic_curve = FlatDiscountCurve(value_dt, dom_interest_rate)
foreign_curve = FlatDiscountCurve(value_dt, for_interest_rate)
model = BlackScholes(volatility)
num_obs_per_year = 100

b = 105.0
k = 100.0

########################################################################################


def test_down_and_out_call():

    spot_fx_rate = 50
    opt_type = BarrierTypes.DOWN_AND_OUT_CALL

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 0.0000
    assert round(delta, 4) == 0.0000
    assert round(vega, 4) == 0.0000
    assert round(theta, 4) == 0.0000


########################################################################################


def test_down_and_in_call():

    spot_fx_rate = 100
    opt_type = BarrierTypes.DOWN_AND_IN_CALL

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 9.2220
    assert round(delta, 4) == 0.5865
    assert round(vega, 4) == 0.3789
    assert round(theta, 4) == -5.0896


########################################################################################


def test_up_and_out_call():

    spot_fx_rate = 50
    opt_type = BarrierTypes.UP_AND_OUT_CALL

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 0.0003
    assert round(delta, 4) == 0.0001
    assert round(vega, 4) == 0.0002
    assert round(theta, 4) == -0.0015


########################################################################################


def test_up_and_in_call():

    spot_fx_rate = 100
    opt_type = BarrierTypes.UP_AND_IN_CALL

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 9.2016
    assert round(delta, 4) == 0.5896
    assert round(vega, 4) == 0.3809
    assert round(theta, 4) == -5.1200


########################################################################################


def test_up_and_out_put():

    spot_fx_rate = 50
    opt_type = BarrierTypes.UP_AND_OUT_PUT

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 46.0893
    assert round(delta, 4) == -0.9791
    assert round(vega, 4) == 0.0013
    assert round(theta, 4) == 3.7633


########################################################################################


def test_up_and_in_put():

    spot_fx_rate = 100
    opt_type = BarrierTypes.UP_AND_IN_PUT

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 2.7429
    assert round(delta, 4) == 0.2101
    assert round(vega, 4) == 0.2678
    assert round(theta, 4) == -2.3489


########################################################################################


def test_down_and_out_put():

    spot_fx_rate = 50
    opt_type = BarrierTypes.DOWN_AND_OUT_PUT

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 0.0000
    assert round(delta, 4) == 0.0000
    assert round(vega, 4) == 0.0000
    assert round(theta, 4) == 0.0000


########################################################################################


def test_down_and_in_put():

    spot_fx_rate = 100
    opt_type = BarrierTypes.DOWN_AND_IN_PUT

    barrier_option = FXBarrierOption(
        expiry_dt,
        k,
        currency_pair,
        opt_type,
        b,
        num_obs_per_year,
        notional_currency,
        notional,
    )

    value = barrier_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    delta = barrier_option.delta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    vega = barrier_option.vega(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    theta = barrier_option.theta(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )

    assert round(value, 4) == 6.3266
    assert round(delta, 4) == -0.3931
    assert round(vega, 4) == 0.3789
    assert round(theta, 4) == -2.2951


########################################################################################


def test_in_plus_out_equals_vanilla_with_spot_lag():
    # EURUSD settles T+2, so the vanilla grows the forward from the spot date
    # and discounts from the delivery date. In-out parity must still hold.
    from financepy.products.fx.fx_vanilla_option import FXVanillaOption
    from financepy.utils.global_types import OptionTypes

    value_dt = Date(1, 3, 2024)
    expiry_dt = Date(1, 3, 2025)
    domestic_curve = FlatDiscountCurve(value_dt, 0.05)
    foreign_curve = FlatDiscountCurve(value_dt, 0.02)
    spot_fx_rate = 1.10
    strike = 1.10

    cases = [
        (BarrierTypes.DOWN_AND_IN_CALL, BarrierTypes.DOWN_AND_OUT_CALL, 1.0, OptionTypes.EUROPEAN_CALL),
        (BarrierTypes.UP_AND_IN_PUT, BarrierTypes.UP_AND_OUT_PUT, 1.2, OptionTypes.EUROPEAN_PUT),
    ]

    for knock_in, knock_out, barrier, opt_type in cases:
        values = [
            FXBarrierOption(
                expiry_dt, strike, "EURUSD", barrier_type, barrier, num_obs_per_year, "USD"
            ).value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)
            for barrier_type in (knock_in, knock_out)
        ]

        vanilla = FXVanillaOption(expiry_dt, strike, "EURUSD", opt_type, 1.0, "USD").value(
            value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
        )["cash_dom"]

        # The two pricers use different normal CDF approximations, worth ~1e-7 here.
        assert abs(sum(values) - vanilla) < 1e-6


########################################################################################


@pytest.mark.parametrize("ccy", ["USD", "JPY"])
def test_notional_currency_matches_vanilla(ccy):
    """A knock-out with an unreachable barrier is worth the vanilla option on
    the same notional, whichever currency of the pair the notional is in."""

    from financepy.products.fx.fx_vanilla_option import FXVanillaOption
    from financepy.utils.global_types import OptionTypes

    strike = 150.0
    spot = 145.0
    args = (value_dt, spot, domestic_curve, foreign_curve, model)

    barrier_option = FXBarrierOption(expiry_dt, strike, currency_pair, BarrierTypes.DOWN_AND_OUT_CALL,
                                     1.0, num_obs_per_year, ccy, 1000000.0)

    vanilla = FXVanillaOption(expiry_dt, strike, currency_pair, OptionTypes.EUROPEAN_CALL,
                              1000000.0, ccy).value(*args)["cash_dom"]

    assert barrier_option.value(*args) == pytest.approx(vanilla, rel=1e-5)

    value_mc = barrier_option.value_mc(*args, num_obs_per_year=12, num_paths=50000)
    assert value_mc == pytest.approx(vanilla, rel=0.03)


########################################################################################


def test_notional_currency_must_be_in_the_pair():

    with pytest.raises(FinError):
        FXBarrierOption(expiry_dt, k, currency_pair, BarrierTypes.DOWN_AND_OUT_CALL,
                        90.0, num_obs_per_year, "EUR", notional)


########################################################################################


def test_theta_restores_the_curves_when_valuation_raises():
    """theta() moves both curves forward one day. The day before expiry the bumped
    valuation raises, which used to leave the caller's curves on the wrong date."""

    last_dt = expiry_dt.add_days(-1)
    dom_curve = FlatDiscountCurve(last_dt, dom_interest_rate)
    for_curve = FlatDiscountCurve(last_dt, for_interest_rate)

    option = FXBarrierOption(expiry_dt, k, currency_pair, BarrierTypes.DOWN_AND_OUT_CALL,
                             90.0, num_obs_per_year, notional_currency, notional)

    value = option.value(last_dt, 100.0, dom_curve, for_curve, model)

    with pytest.raises(FinError):
        option.theta(last_dt, 100.0, dom_curve, for_curve, model)

    assert dom_curve.anchor_dt == last_dt
    assert for_curve.anchor_dt == last_dt
    assert option.value(last_dt, 100.0, dom_curve, for_curve, model) == value
