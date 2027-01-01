# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.utils.global_types import OptionTypes
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.models.black_scholes import BlackScholes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.day_count import DayCountTypes
from financepy.utils.calendar import CalendarTypes
from financepy.products.rates.ibor_deposit import IborDeposit
from financepy.market.curves.ibor_single_curve import IborSingleCurve
from financepy.utils.date import Date
from financepy.utils.fx_conventions import fx_spot_date

########################################################################################


def test_fin_fx_vanilla_option_wystup_example1():

    # Example from Book extract by Uwe Wystup with results in Table 1.2
    # https://mathfinance.com/wp-content/uploads/2017/06/FXOptionsStructuredProducts2e-Extract.pdf

    # Not exactly T=1.0 but close so don't exact exact agreement
    # (in fact I do not get exact agreement even if I do set T=1.0)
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
    spot_fx_rate = 1.20
    strike_fx_rate = 1.250
    volatility = 0.10

    notional = 1000000.0

    domestic_curve = FlatDiscountCurve(value_dt, ccy2_cc_rate)
    foreign_curve = FlatDiscountCurve(value_dt, ccy1_cc_rate)

    model = BlackScholes(volatility)

    # Two examples to show that changing the notional currency and notional
    # keeps the value unchanged
    notional = 1000000.0
    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_CALL,
        notional,
        "EUR",
    )

    value = call_option.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    notional = 1250000.0
    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_CALL,
        notional,
        "USD",
    )

    value = call_option.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(value["v"], 4) == 0.0251
    assert round(value["cash_dom"], 4) == 25121.7356
    assert round(value["cash_for"], 4) == 20934.7797
    assert round(value["pips_dom"], 4) == 0.0251
    assert round(value["pips_for"], 4) == 0.0167
    assert round(value["pct_dom"], 4) == 0.0201
    assert round(value["pct_for"], 4) == 0.0209
    assert round(value["not_dom"], 4) == 1250000.0
    assert round(value["not_for"], 4) == 1000000.0
    assert value["ccy_dom"] == "USD"
    assert value["ccy_for"] == "EUR"

    delta = call_option.delta(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(delta["pips_spot_delta"], 4) == 0.3315
    assert round(delta["pips_fwd_delta"], 4) == 0.3416
    assert round(delta["pct_spot_delta_prem_adj"], 4) == 0.3105
    assert round(delta["pct_fwd_delta_prem_adj"], 4) == 0.32


########################################################################################


def test_fin_fx_vanilla_option_wystup_example2():

    # Example Bloomberg Pricing at
    # https://stackoverflow.com/questions/48778712/fx-vanilla-call-price-in-quantlib-doesnt-match-bloomberg

    value_dt = Date(13, 2, 2018)
    expiry_dt = Date(13, 2, 2019)

    # In BS the FX rate is the price in domestic of one unit of foreign
    # In case of EURUSD = 1.3 the domestic currency is USD and foreign is EUR
    # DOM = USD , FOR = EUR
    ccy1 = "EUR"
    ccy2 = "USD"
    ccy1_cc_rate = 0.0396  # EUR
    ccy2_cc_rate = 0.0357  # USD

    currency_pair = ccy1 + ccy2  # Always ccy1ccy2
    spot_fx_rate = 0.9090
    strike_fx_rate = 0.9090
    volatility = 0.12

    notional = 1000000.0

    domestic_curve = FlatDiscountCurve(value_dt, ccy2_cc_rate)
    foreign_curve = FlatDiscountCurve(value_dt, ccy1_cc_rate)

    model = BlackScholes(volatility)

    # Two examples to show that changing the notional currency and notional
    # keeps the value unchanged
    notional = 1000000.0
    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_PUT,
        notional,
        "EUR",
    )

    value = call_option.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(value["v"], 4) == 0.0436
    assert round(value["cash_dom"], 4) == 43604.3464
    assert round(value["cash_for"], 4) == 47969.578
    assert round(value["pips_dom"], 4) == 0.0436
    assert round(value["pips_for"], 4) == 0.0528
    assert round(value["pct_dom"], 4) == 0.0480
    assert round(value["pct_for"], 4) == 0.0480
    assert round(value["not_dom"], 4) == 909000.0
    assert round(value["not_for"], 4) == 1000000.0
    assert value["ccy_dom"] == "USD"
    assert value["ccy_for"] == "EUR"

    delta = call_option.delta(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(delta["pips_spot_delta"], 4) == -0.47
    assert round(delta["pips_fwd_delta"], 4) == -0.489
    assert round(delta["pct_spot_delta_prem_adj"], 4) == -0.5180
    assert round(delta["pct_fwd_delta_prem_adj"], 4) == -0.5389


########################################################################################


def test_fin_fx_vanilla_option_bloomberg_example():

    # Example Bloomberg Pricing at
    # https://stackoverflow.com/questions/48778712/fx-vanilla-call-price-in-quantlib-doesnt-match-bloomberg

    value_dt = Date(13, 2, 2018)
    expiry_dt = Date(15, 2, 2019)

    # In BS the FX rate is the price in domestic of one unit of foreign
    # In case of EURUSD = 1.3 the domestic currency is USD and foreign is EUR
    # DOM = USD , FOR = EUR
    for_name = "EUR"
    dom_name = "USD"
    for_depo_rate = 0.05  # EUR
    dom_depo_rate = 0.02  # USD

    currency_pair = for_name + dom_name  # Always FORDOM
    spot_fx_rate = 1.30
    strike_fx_rate = 1.3650
    volatility = 0.20

    spot_days = 0
    settle_dt = value_dt.add_weekdays(spot_days)
    maturity_dt = settle_dt.add_months(12)
    notional = 1000000.0
    notional_currency = "EUR"
    calendar_type = CalendarTypes.TARGET

    depos = []
    fras = []
    swaps = []
    depo = IborDeposit(
        settle_dt,
        maturity_dt,
        dom_depo_rate,
        DayCountTypes.ACT_360,
        notional,
        calendar_type,
    )
    depos.append(depo)
    domestic_curve = IborSingleCurve(value_dt, depos, fras, swaps)

    depos = []
    fras = []
    swaps = []
    depo = IborDeposit(
        settle_dt,
        maturity_dt,
        for_depo_rate,
        DayCountTypes.ACT_360,
        notional,
        calendar_type,
    )
    depos.append(depo)
    foreign_curve = IborSingleCurve(value_dt, depos, fras, swaps)

    model = BlackScholes(volatility)

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        currency_pair,
        OptionTypes.EUROPEAN_CALL,
        notional,
        notional_currency,
    )

    value = call_option.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(value["v"], 4) == 0.06
    assert round(value["cash_dom"], 4) == 60013.8642
    assert round(value["cash_for"], 4) == 46164.5109
    assert round(value["pips_dom"], 4) == 0.06
    assert round(value["pips_for"], 4) == 0.0338
    assert round(value["pct_dom"], 4) == 0.044
    assert round(value["pct_for"], 4) == 0.0462
    assert round(value["not_dom"], 4) == 1365000.0
    assert round(value["not_for"], 4) == 1000000.0
    assert value["ccy_dom"] == "USD"
    assert value["ccy_for"] == "EUR"

    delta = call_option.delta(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(delta["pips_spot_delta"], 4) == 0.3665
    assert round(delta["pips_fwd_delta"], 4) == 0.3853
    assert round(delta["pct_spot_delta_prem_adj"], 4) == 0.3203
    assert round(delta["pct_fwd_delta_prem_adj"], 4) == 0.3368


########################################################################################


def test_value_mc():

    #   Example from Hull 4th edition page 284
    value_dt = Date(1, 1, 2015)
    expiry_dt = value_dt.add_months(4)
    spot_fx_rate = 1.60
    volatility = 0.1411
    dom_interest_rate = 0.08
    for_interest_rate = 0.11
    model = BlackScholes(volatility)
    domestic_curve = FlatDiscountCurve(value_dt, dom_interest_rate)
    foreign_curve = FlatDiscountCurve(value_dt, for_interest_rate)
    num_paths = 100000

    strike_fx_rate = 1.6

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.EUROPEAN_CALL,
        1000000,
        "USD",
    )

    value_mc = call_option.value_mc(value_dt, spot_fx_rate,
                                    domestic_curve, foreign_curve, model, num_paths)

    assert round(value_mc, 4) == 0.0429

    put_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.EUROPEAN_PUT,
        1000000,
        "USD",
    )

    value_mc = put_option.value_mc(value_dt, spot_fx_rate,
                                   domestic_curve, foreign_curve, model, num_paths)

    assert round(value_mc, 4) == 0.0581


########################################################################################


def test_vega_theta():

    #   Example from Hull 4th edition page 284
    value_dt = Date(1, 1, 2015)
    expiry_dt = value_dt.add_months(4)
    spot_fx_rate = 1.60
    volatility = 0.1411
    dom_interest_rate = 0.08
    for_interest_rate = 0.11
    model = BlackScholes(volatility)
    domestic_curve = FlatDiscountCurve(value_dt, dom_interest_rate)
    foreign_curve = FlatDiscountCurve(value_dt, for_interest_rate)
    currency_pair = "EURUSD"

    strike_fx_rate = 1.6

    call_option = FXVanillaOption(
        expiry_dt,
        strike_fx_rate,
        "EURUSD",
        OptionTypes.EUROPEAN_CALL,
        1000000,
        "USD",
    )

    vega = call_option.vega(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(vega, 4) == 0.3518

    theta = call_option.theta(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)

    assert round(theta, 4) == -0.0504


@pytest.mark.parametrize("opt_type", [OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT])
@pytest.mark.parametrize("greek", ["gamma", "vega", "theta"])
def test_greeks_of_an_array_of_spots(greek, opt_type):

    value_dt = Date(10, 4, 2024)
    curves = FlatDiscountCurve(value_dt, 0.04), FlatDiscountCurve(value_dt, 0.02)
    model = BlackScholes(0.12)
    spots = np.array([1.00, 1.08, 1.16])

    option = FXVanillaOption(Date(10, 4, 2025), 1.08, "EURUSD", opt_type, 1.0, "USD")
    calculate = getattr(option, greek)

    values = calculate(value_dt, spots, *curves, model)

    assert values == pytest.approx([calculate(value_dt, s, *curves, model) for s in spots])


def test_greeks_match_value_with_spot_lag():

    # value() grows the forward from the spot date to the delivery date. The
    # greeks must use the same rates to be the spot derivatives of the
    # premium, which is paid on the spot date.

    value_dt = Date(10, 4, 2024)
    expiry_dt = Date(10, 4, 2025)
    spot_fx_rate = 1.08
    domestic_curve = FlatDiscountCurve(value_dt, 0.10)
    foreign_curve = FlatDiscountCurve(value_dt, 0.0)
    model = BlackScholes(0.12)
    spot_df = domestic_curve.df(fx_spot_date("EURUSD", value_dt))

    for opt_type in (OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT):
        option = FXVanillaOption(expiry_dt, 1.08, "EURUSD", opt_type, 1.0, "USD")

        def v(s, m=model):
            return option.value(value_dt, s, domestic_curve, foreign_curve, m)["v"] / spot_df

        h = 1e-4
        s = spot_fx_rate
        fd_delta = (v(s + h) - v(s - h)) / (2.0 * h)
        fd_gamma = (v(s + h) - 2.0 * v(s) + v(s - h)) / h**2
        fd_vega = (v(s, BlackScholes(0.12 + h)) - v(s, BlackScholes(0.12 - h))) / (2.0 * h)

        delta = option.delta(value_dt, s, domestic_curve, foreign_curve, model)
        gamma = option.gamma(value_dt, s, domestic_curve, foreign_curve, model)
        vega = option.vega(value_dt, s, domestic_curve, foreign_curve, model)

        assert abs(delta["pips_spot_delta"] / fd_delta - 1.0) < 1e-4
        assert abs(delta["pct_spot_delta_prem_adj"] / (fd_delta - v(s) / s) - 1.0) < 1e-4
        assert abs(gamma / fd_gamma - 1.0) < 1e-4
        assert abs(vega / fd_vega - 1.0) < 1e-4


@pytest.mark.parametrize(
    "opt_type, spot_fx_rate, expected_delta",
    [
        (OptionTypes.EUROPEAN_CALL, 1.30, 1.0),
        (OptionTypes.EUROPEAN_CALL, 1.20, 0.0),
        (OptionTypes.EUROPEAN_PUT, 1.30, 0.0),
        (OptionTypes.EUROPEAN_PUT, 1.20, -1.0),
    ],
)
def test_greeks_on_the_expiry_date(opt_type, spot_fx_rate, expected_delta):

    # Away from the strike the value is the payoff paid on the spot date, a
    # straight line in the spot rate that does not move with time or volatility

    value_dt = Date(10, 4, 2024)
    curves = FlatDiscountCurve(value_dt, 0.04), FlatDiscountCurve(value_dt, 0.02)
    args = value_dt, spot_fx_rate, *curves, BlackScholes(0.12)

    option = FXVanillaOption(value_dt, 1.25, "EURUSD", opt_type, 1.0, "USD")

    delta = option.delta(*args)
    spot_df = curves[0].df(fx_spot_date("EURUSD", value_dt))
    payoff = option.value(*args)["v"] / spot_df

    assert payoff == pytest.approx(max(expected_delta * (spot_fx_rate - 1.25), 0.0))
    assert delta["pips_spot_delta"] == pytest.approx(expected_delta)
    assert delta["pips_fwd_delta"] == pytest.approx(expected_delta)
    assert delta["pct_spot_delta_prem_adj"] == pytest.approx(
        expected_delta - payoff / spot_fx_rate
    )
    assert option.gamma(*args) == pytest.approx(0.0, abs=1e-12)
    assert option.vega(*args) == pytest.approx(0.0, abs=1e-12)
    assert option.theta(*args) == pytest.approx(0.0, abs=1e-12)


########################################################################################


# def test_negative_volatility_raises():

#     # gamma/vega/theta each used to skip their negative-volatility guard
#     # because "if np.any(vol) < 0.0:" checks the truth value of np.any(vol)
#     # against 0.0 (always False) instead of checking "np.any(vol < 0.0)".
#     # A negative volatility should be rejected, not silently priced.

#     value_dt = Date(1, 1, 2015)
#     expiry_dt = value_dt.add_months(4)
#     spot_fx_rate = 1.60
#     dom_interest_rate = 0.08
#     for_interest_rate = 0.11
#     domestic_curve = FlatDiscountCurve(value_dt, dom_interest_rate)
#     foreign_curve = FlatDiscountCurve(value_dt, for_interest_rate)
#     currency_pair = "EURUSD"

#     model = BlackScholes(-0.1411)

#     call_option = FXVanillaOption(
#         expiry_dt,
#         1.6,
#         "EURUSD",
#         OptionTypes.EUROPEAN_CALL,
#         1000000,
#         "USD",
#     )

#     for greek in ("gamma", "vega", "theta"):
#         try:
#             getattr(call_option, greek)(
#                 value_dt, spot_fx_rate, currency_pair, domestic_curve, foreign_curve, model
#             )
#             assert False, f"{greek} should have raised for negative volatility"
#         except Exception as e:
#             assert "Volatility should not be negative" in str(e)
