# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.utils.fx_conventions import fx_spot_date
from financepy.utils.global_types import OptionTypes
from financepy.utils.date import Date


# There is no FXAmericanOption class. It is embedded in the FXVanillaOption
# class. This test just compares it to the European

value_dt = Date(13, 2, 2018)
expiry_dt = Date(13, 2, 2019)

# In BS the FX rate is the price in domestic of one unit of foreign
# In case of EURUSD = 1.3 the domestic currency is USD and foreign is EUR
# DOM = USD , FOR = EUR
ccy1 = "EUR"
ccy2 = "USD"
ccy1_cc_rate = 0.030  # EUR
ccy2_cc_rate = 0.025  # USD

currency_pair = ccy1 + ccy2  # Always ccy1ccy2
strike_fx_rate = 1.250
volatility = 0.10

domestic_curve = FlatDiscountCurve(value_dt, ccy2_cc_rate)
foreign_curve = FlatDiscountCurve(value_dt, ccy1_cc_rate)

model = BlackScholes(volatility)

########################################################################################


def test_call():

    spot_fx_rate = 0.5

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_CALL,
        1000000,
        "USD",
    )

    value_european = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.AMERICAN_CALL,
        1000000,
        "USD",
    )

    value_american = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    diff = value_american - value_european
    assert round(value_american, 4) == 0.0
    assert round(value_european, 4) == 0.0

    spot_fx_rate = 1.2

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_CALL,
        1000000,
        "USD",
    )

    value_european = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.AMERICAN_CALL,
        1000000,
        "USD",
    )

    value_american = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    diff = value_american - value_european
    assert round(value_american, 4) == 0.0255
    assert round(value_european, 4) == 0.0251

    spot_fx_rate = 1.9

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_CALL,
        1000000,
        "USD",
    )

    value_european = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.AMERICAN_CALL,
        1000000,
        "USD",
    )

    value_american = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    diff = value_american - value_european
    assert round(value_american, 4) == 0.6499
    assert round(value_european, 4) == 0.6246


########################################################################################


def test_put():

    spot_fx_rate = 0.5

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_PUT,
        1000000,
        "USD",
    )

    value_european = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.AMERICAN_PUT,
        1000000,
        "USD",
    )

    value_american = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    diff = value_american - value_european
    assert round(value_american, 4) == 0.7499
    assert round(value_european, 4) == 0.7338

    spot_fx_rate = 1.2

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_PUT,
        1000000,
        "USD",
    )

    value_european = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.AMERICAN_PUT,
        1000000,
        "USD",
    )

    value_american = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    diff = value_american - value_european
    assert round(value_american, 4) == 0.0798
    assert round(value_european, 4) == 0.0797

    spot_fx_rate = 1.9

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_PUT,
        1000000,
        "USD",
    )

    value_european = call_option.value(
        value_dt, spot_fx_rate,  domestic_curve, foreign_curve, model
    )["v"]

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.AMERICAN_PUT,
        1000000,
        "USD",
    )

    value_american = call_option.value(
        value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
    )["v"]

    diff = value_american - value_european
    assert round(value_american, 4) == 0.0
    assert round(value_european, 4) == 0.0


########################################################################################


def test_short_expiry_call_without_foreign_rate():
    """With a zero foreign rate an American FX call is worth the European call.
    One month is below the 10 step minimum of the tree at 100 steps a year, and
    the trees must still have N and N+1 steps for the even-odd average to work."""

    short_expiry_dt = value_dt.add_days(30)
    zero_foreign_curve = FlatDiscountCurve(value_dt, 0.0)
    values = {}

    for opt_type in (OptionTypes.EUROPEAN_CALL, OptionTypes.AMERICAN_CALL):
        option = FXVanillaOption(
            short_expiry_dt, strike_fx_rate, currency_pair, opt_type, 1000000, "USD"
        )
        values[opt_type] = option.value(
            value_dt, strike_fx_rate, domestic_curve, zero_foreign_curve, model
        )["v"]

    european = values[OptionTypes.EUROPEAN_CALL]
    american = values[OptionTypes.AMERICAN_CALL]

    assert american == pytest.approx(european, rel=2.5e-3)


########################################################################################


def _greeks(opt_type, spot, r_d, r_f, vol=0.10):
    """Greeks of a one-year option struck at 1.25, and its premium paid on the
    spot date as a function of spot and volatility."""

    option = FXVanillaOption(expiry_dt, 1.25, "EURUSD", opt_type, 1000000, "USD")
    curves = FlatDiscountCurve(value_dt, r_d), FlatDiscountCurve(value_dt, r_f)
    spot_df = curves[0].df(fx_spot_date("EURUSD", value_dt))

    def premium(s=spot, v=vol):
        return option.value(value_dt, s, *curves, BlackScholes(v))["v"] / spot_df

    args = (value_dt, spot, *curves, BlackScholes(vol))
    greeks = option.delta(*args)
    greeks["gamma"] = option.gamma(*args)
    greeks["vega"] = option.vega(*args)
    greeks["theta"] = option.theta(*args)

    return greeks, premium


@pytest.mark.parametrize("spot", [1.15, 1.25, 1.35])
@pytest.mark.parametrize("american, european, r_d, r_f", [
    (OptionTypes.AMERICAN_CALL, OptionTypes.EUROPEAN_CALL, 0.05, 0.0),
    (OptionTypes.AMERICAN_PUT, OptionTypes.EUROPEAN_PUT, 0.0, 0.05),
])
def test_greeks_match_european_if_early_exercise_has_no_value(
    american, european, r_d, r_f, spot
):
    greeks, _ = _greeks(american, spot, r_d, r_f)
    expected, _ = _greeks(european, spot, r_d, r_f)

    for name in ("pips_spot_delta", "pips_fwd_delta", "pct_spot_delta_prem_adj",
                 "pct_fwd_delta_prem_adj", "theta"):
        assert greeks[name] == pytest.approx(expected[name], abs=2e-3)

    assert greeks["gamma"] == pytest.approx(expected["gamma"], rel=0.02)
    assert greeks["vega"] == pytest.approx(expected["vega"], rel=0.02)


@pytest.mark.parametrize("opt_type, spot, r_d, r_f, sign", [
    (OptionTypes.AMERICAN_CALL, 1.60, 0.01, 0.08, 1.0),
    (OptionTypes.AMERICAN_PUT, 1.00, 0.08, 0.01, -1.0),
])
def test_greeks_if_the_option_should_be_exercised_now(opt_type, spot, r_d, r_f, sign):
    greeks, premium = _greeks(opt_type, spot, r_d, r_f)

    intrinsic = sign * (spot - 1.25)

    assert premium() == pytest.approx(intrinsic)
    assert greeks["pips_spot_delta"] == pytest.approx(sign)
    assert greeks["pct_spot_delta_prem_adj"] == pytest.approx(sign - intrinsic / spot)

    for name in ("gamma", "vega", "theta"):
        assert greeks[name] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("opt_type, spot, r_d, r_f", [
    (OptionTypes.AMERICAN_CALL, 1.25, 0.01, 0.06),
    (OptionTypes.AMERICAN_PUT, 1.25, 0.06, 0.01),
])
def test_greeks_match_differences_if_early_exercise_has_value(opt_type, spot, r_d, r_f):
    greeks, premium = _greeks(opt_type, spot, r_d, r_f)

    # Wide bumps, because the value of a tree is not smooth in the spot
    h = 0.02
    v, v_up, v_dn = premium(), premium(s=spot + h), premium(s=spot - h)
    delta = (v_up - v_dn) / (2.0 * h)
    gamma = (v_up - 2.0 * v + v_dn) / h**2
    vega = (premium(v=0.11) - premium(v=0.09)) / 0.02

    # The Black-Scholes equation holds where the option is not exercised
    theta = r_d * v - (r_d - r_f) * spot * delta - 0.5 * (0.10 * spot) ** 2 * gamma

    assert greeks["pips_spot_delta"] == pytest.approx(delta, abs=5e-3)
    assert greeks["gamma"] == pytest.approx(gamma, rel=0.05)
    assert greeks["vega"] == pytest.approx(vega, rel=0.02)
    assert greeks["theta"] == pytest.approx(theta, abs=1e-3)


def test_implied_volatility_of_a_deep_in_the_money_option():
    """The vega of this option is zero at the first guess of the root search,
    where it should be exercised at once."""

    option = FXVanillaOption(
        expiry_dt, 1.25, "EURUSD", OptionTypes.AMERICAN_CALL, 1000000, "USD"
    )
    args = value_dt, 1.90, FlatDiscountCurve(value_dt, 0.03), FlatDiscountCurve(value_dt, 0.04)

    assert option.vega(*args, BlackScholes(0.20)) == pytest.approx(0.0, abs=1e-8)

    price = option.value(*args, BlackScholes(0.35))["v"]
    implied = option.implied_volatility(*args, model, price)

    assert implied == pytest.approx(0.35, abs=1e-4)


@pytest.mark.parametrize(
    "opt_type, spot, payoff, delta",
    [
        (OptionTypes.AMERICAN_CALL, 1.30, 0.05, 1.0),
        (OptionTypes.AMERICAN_CALL, 1.20, 0.00, 0.0),
        (OptionTypes.AMERICAN_PUT, 1.20, 0.05, -1.0),
        (OptionTypes.AMERICAN_PUT, 1.30, 0.00, 0.0),
    ],
)
def test_option_on_its_expiry_date(opt_type, spot, payoff, delta):
    """The value is the payoff, discounted from the spot date to the value date."""

    option = FXVanillaOption(value_dt, 1.25, "EURUSD", opt_type, 1000000, "EUR")
    args = value_dt, spot, domestic_curve, foreign_curve, model

    spot_df = domestic_curve.df(fx_spot_date("EURUSD", value_dt))

    assert option.value(*args)["v"] == pytest.approx(payoff * spot_df, abs=1e-12)
    assert option.delta(*args)["pips_spot_delta"] == delta
    assert option.gamma(*args) == 0.0
    assert option.vega(*args) == 0.0
    assert option.theta(*args) == 0.0
