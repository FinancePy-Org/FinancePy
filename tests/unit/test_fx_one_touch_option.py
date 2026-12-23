# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
from scipy.integrate import quad

from financepy.utils.date import Date
from financepy.models.black_scholes import BlackScholes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.global_types import TouchOptionTypes
from financepy.products.equity.equity_one_touch_option import EquityOneTouchOption
from financepy.products.fx.fx_one_touch_option import FXOneTouchOption

value_dt = Date(1, 1, 2016)
expiry_dt = Date(2, 7, 2016)
domestic_curve = FlatDiscountCurve(value_dt, 0.10)
foreign_curve = FlatDiscountCurve(value_dt, 0.03)
model = BlackScholes(0.20)
barrier_rate = 1.0
payment_size = 1.5


########################################################################################


def test_matches_equity_one_touch():

    # An FX rate under Black-Scholes is a stock paying the foreign rate as its dividend yield
    for opt_type in TouchOptionTypes:
        spot_fx_rate = 1.05 if "DOWN" in opt_type.name else 0.95
        fx_option = FXOneTouchOption(expiry_dt, opt_type, barrier_rate, payment_size)
        equity_option = EquityOneTouchOption(expiry_dt, opt_type, barrier_rate, payment_size)
        v_fx = fx_option.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)
        v_equity = equity_option.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model)
        assert np.isclose(v_fx, v_equity, rtol=1e-6), (opt_type, v_fx, v_equity)


########################################################################################


def test_low_volatility():

    up_curves = (FlatDiscountCurve(value_dt, 0.05), FlatDiscountCurve(value_dt, 0.02))
    down_curves = (FlatDiscountCurve(value_dt, 0.02), FlatDiscountCurve(value_dt, 0.05))

    # Expected values are Haug's formulas evaluated in 50-digit arithmetic
    cases = [
        (TouchOptionTypes.UP_AND_IN_CASH_AT_HIT, 1.01, up_curves, 1.4753293742197326),
        (TouchOptionTypes.UP_AND_IN_CASH_AT_EXPIRY, 1.01, up_curves, 1.4628646684008793),
        (TouchOptionTypes.UP_AND_OUT_CASH_OR_NOTHING, 1.01, up_curves, 0.0),
        (TouchOptionTypes.UP_AND_IN_ASSET_AT_HIT, 1.01, up_curves, 0.9933884453079533),
        (TouchOptionTypes.UP_AND_IN_ASSET_AT_EXPIRY, 1.01, up_curves, 0.9900227094677558),
        (TouchOptionTypes.UP_AND_OUT_ASSET_OR_NOTHING, 1.01, up_curves, 0.0),
        (TouchOptionTypes.DOWN_AND_IN_CASH_AT_HIT, 0.99, down_curves, 1.4899833281515131),
        (TouchOptionTypes.DOWN_AND_IN_CASH_AT_EXPIRY, 0.99, down_curves, 1.4850340642016338),
        (TouchOptionTypes.DOWN_AND_OUT_CASH_OR_NOTHING, 0.99, down_curves, 0.0),
        (TouchOptionTypes.DOWN_AND_IN_ASSET_AT_HIT, 0.99, down_curves, 0.9833889965799987),
        (TouchOptionTypes.DOWN_AND_IN_ASSET_AT_EXPIRY, 0.99, down_curves, 0.9752431122672528),
        (TouchOptionTypes.DOWN_AND_OUT_ASSET_OR_NOTHING, 0.99, down_curves, 0.0),
    ]

    for opt_type, barrier, curves, expected in cases:
        option = FXOneTouchOption(expiry_dt, opt_type, barrier, payment_size)
        v = option.value(value_dt, 1.0, curves[0], curves[1], BlackScholes(0.0005))
        assert np.isclose(v, expected, rtol=1e-10, atol=1e-10), (opt_type, v, expected)


########################################################################################


def test_mc_asset_in_plus_out_is_discounted_forward():

    # On the same paths, knock-in plus knock-out asset-at-expiry pays S(T) on every path
    for in_type, out_type, spot_fx_rate in [
        (
            TouchOptionTypes.DOWN_AND_IN_ASSET_AT_EXPIRY,
            TouchOptionTypes.DOWN_AND_OUT_ASSET_OR_NOTHING,
            1.05,
        ),
        (
            TouchOptionTypes.UP_AND_IN_ASSET_AT_EXPIRY,
            TouchOptionTypes.UP_AND_OUT_ASSET_OR_NOTHING,
            0.95,
        ),
    ]:
        v_in = FXOneTouchOption(expiry_dt, in_type, barrier_rate, payment_size).value_mc(
            value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
        )
        v_out = FXOneTouchOption(expiry_dt, out_type, barrier_rate, payment_size).value_mc(
            value_dt, spot_fx_rate, domestic_curve, foreign_curve, model
        )
        expected = spot_fx_rate * foreign_curve.df(expiry_dt)
        assert np.isclose(v_in + v_out, expected, rtol=5e-3), (in_type, v_in + v_out, expected)


########################################################################################


def test_pay_at_hit_when_both_rates_are_negative():

    spot = 1.08
    t_exp = (expiry_dt - value_dt) / 365.0

    for r, q in [(-0.005, -0.005), (-0.0075, -0.005), (-0.005, -0.0075)]:
        for vol in [0.05, 0.10]:
            for barrier in [1.05, 1.12]:

                # Integrate the discount factor over the density of the first hitting time
                sign = np.sign(barrier - spot)
                dist = abs(np.log(barrier / spot))
                drift = sign * (r - q - 0.5 * vol**2)

                def discounted_density(t):
                    z = (dist - drift * t) / (vol * np.sqrt(t))
                    density = dist * np.exp(-0.5 * z * z) / (vol * np.sqrt(2.0 * np.pi * t**3))
                    return np.exp(-r * t) * density

                expected = quad(discounted_density, 0.0, t_exp, epsabs=1e-12, limit=200)[0]
                direction = "UP" if barrier > spot else "DOWN"
                curves = (FlatDiscountCurve(value_dt, r), FlatDiscountCurve(value_dt, q))

                for payoff, size in [("CASH", payment_size), ("ASSET", barrier)]:
                    opt_type = TouchOptionTypes[f"{direction}_AND_IN_{payoff}_AT_HIT"]
                    option = FXOneTouchOption(expiry_dt, opt_type, barrier, payment_size)
                    v = option.value(value_dt, spot, *curves, BlackScholes(vol))
                    assert np.isclose(v, size * expected, rtol=1e-8), (opt_type, r, q, vol, v)
