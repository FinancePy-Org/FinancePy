# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import math

import numpy as np
import pytest

from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.models.black_scholes import BlackScholes
from financepy.models.bs_american_analytic import (
    BlackScholesAlgorithmTypes,
    american_value,
)
from financepy.models.equity_crr_tree import leisen_reimer_tree
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.global_types import OptionTypes
from financepy.products.equity.equity_american_option import (
    EquityAmericanOption,
)


value_dt = Date(1, 1, 2016)
expiry_dt = Date(1, 1, 2017)
stock_price = 50.0
interest_rate = 0.06
dividend_yield = 0.04
volatility = 0.40
strike_price = 50.0
num_steps = 100

discount_curve = FlatDiscountCurve(value_dt, interest_rate)
dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

model = BlackScholes(volatility)


@pytest.mark.parametrize("spot", [50, 50.0, np.int64(50), np.float64(50), np.array(50.0)])
def test_scalar_spot_representations_return_one_price(spot):
    """Python/NumPy scalar representations have the same contract value."""
    option = EquityAmericanOption(expiry_dt, strike_price, OptionTypes.AMERICAN_PUT, 3.0)
    value = option.value(value_dt, spot, discount_curve, dividend_curve, model)
    assert np.ndim(value) == 0
    assert round(value / 3.0, 3) == 7.255


########################################################################################


def test_european_put():

    put_option = EquityAmericanOption(
        expiry_dt, strike_price, OptionTypes.EUROPEAN_PUT
    )

    value = put_option.value(
        value_dt, stock_price, discount_curve, dividend_curve, model
    )

    assert round(value, 3) == 7.081


########################################################################################


def test_american_put():

    put_option = EquityAmericanOption(
        expiry_dt, strike_price, OptionTypes.AMERICAN_PUT
    )

    value = put_option.value(
        value_dt, stock_price, discount_curve, dividend_curve, model
    )

    assert round(value, 3) == 7.255


########################################################################################


def test_european_call():

    call_option = EquityAmericanOption(
        expiry_dt, strike_price, OptionTypes.EUROPEAN_CALL
    )

    value = call_option.value(
        value_dt, stock_price, discount_curve, dividend_curve, model
    )

    assert round(value, 3) == 8.035


########################################################################################


def test_american_call():

    call_option = EquityAmericanOption(
        expiry_dt, strike_price, OptionTypes.AMERICAN_CALL
    )

    value = call_option.value(
        value_dt, stock_price, discount_curve, dividend_curve, model
    )

    assert round(value, 3) == 8.056


########################################################################################


@pytest.mark.parametrize(
    "opt_type, expected",
    [
        (OptionTypes.AMERICAN_CALL, 8.056),
        (OptionTypes.AMERICAN_PUT, 7.254),
    ],
)
def test_american_leisen_reimer(opt_type, expected):
    """The Leisen-Reimer tree can be selected for American exercise."""

    option = EquityAmericanOption(expiry_dt, strike_price, opt_type)

    value = option.value(
        value_dt,
        stock_price,
        discount_curve,
        dividend_curve,
        model,
        algo_type=BlackScholesAlgorithmTypes.LEISEN_REIMER,
    )

    assert round(value, 3) == expected


########################################################################################


def bs_european(s, t, k, r, q, vol, is_call):
    """Closed-form Black-Scholes price, written here so the test does not use the
    library's own European pricer."""

    def n_cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)

    if is_call:
        return s * math.exp(-q * t) * n_cdf(d1) - k * math.exp(-r * t) * n_cdf(d2)

    return k * math.exp(-r * t) * n_cdf(-d2) - s * math.exp(-q * t) * n_cdf(-d1)


LR_CASE = (130.0, 3.0, 100.0, -0.03, 0.03, 0.4)


def lr_value(opt_type, **params):
    s, t, k, r, q, vol = LR_CASE
    return american_value(
        s, t, k, r, q, vol, opt_type, BlackScholesAlgorithmTypes.LEISEN_REIMER, **params
    )


def lr_tree(opt_type, num_steps):
    s, t, k, r, q, vol = LR_CASE
    return leisen_reimer_tree(s, r, q, vol, num_steps, t, opt_type.value, k)["value"]


########################################################################################


@pytest.mark.parametrize(
    "opt_type", [OptionTypes.AMERICAN_CALL, OptionTypes.EUROPEAN_CALL]
)
@pytest.mark.parametrize("num_steps", [51, 50, 4, 2001])
def test_leisen_reimer_uses_num_steps(opt_type, num_steps):
    """num_steps is the number of steps in the Leisen-Reimer tree. The tree makes
    an even count odd and raises a small one to 11, so 50 runs 51 steps and 4
    runs 11."""

    assert lr_value(opt_type, num_steps=num_steps) == lr_tree(opt_type, num_steps)


def test_leisen_reimer_step_count_changes_the_value():
    """An even count runs the next odd count, and a different odd count gives a
    different value."""

    call = OptionTypes.AMERICAN_CALL

    assert lr_value(call, num_steps=50) == lr_value(call, num_steps=51)
    assert lr_value(call, num_steps=51) != lr_value(call, num_steps=53)
    assert lr_value(call, num_steps=4) == lr_value(call, num_steps=11)


def test_leisen_reimer_default_steps_unchanged():
    """Without num_steps the wrapper keeps its existing behaviour: 200 steps (run
    as 201), or num_steps_per_year used as the total step count."""

    call = OptionTypes.AMERICAN_CALL

    assert lr_value(call) == lr_tree(call, 200)
    assert lr_value(call, num_steps_per_year=2000) == lr_tree(call, 2000)


def test_leisen_reimer_num_steps_wins_over_num_steps_per_year():
    """If both are given, num_steps is used."""

    call = OptionTypes.AMERICAN_CALL

    assert lr_value(call, num_steps=51, num_steps_per_year=2000) == lr_tree(call, 51)


def test_leisen_reimer_european_converges_with_num_steps():
    """The European Leisen-Reimer error falls as 1 / n^2. Here it is about
    3.5e-5 at the default 201 steps and 3.5e-7 at 2001 steps."""

    s, t, k, r, q, vol = LR_CASE
    exact = bs_european(s, t, k, r, q, vol, True)

    value = lr_value(OptionTypes.EUROPEAN_CALL, num_steps=2001)

    assert value == pytest.approx(exact, abs=2e-6)


@pytest.mark.parametrize(
    "opt_type, reference",
    [
        (OptionTypes.AMERICAN_CALL, 39.8933),
        (OptionTypes.AMERICAN_PUT, 18.8011),
    ],
)
def test_leisen_reimer_american_converges_with_num_steps(opt_type, reference):
    """The reference is a CRR tree with odd/even averaging at 20,000 and 40,000
    steps, which agree to 1e-4. The Leisen-Reimer error for these American options
    falls as about 1 / n: 0.015 and 0.011 at the default 201 steps, and 0.0015 and
    0.0012 at 2001 steps. The put uses S = 90, r = 5%, q = 0 and vol = 30%, with
    the same strike and expiry as the call."""

    s, t, k, r, q, vol = LR_CASE

    if opt_type is OptionTypes.AMERICAN_PUT:
        s, r, q, vol = 90.0, 0.05, 0.0, 0.3

    value = american_value(
        s,
        t,
        k,
        r,
        q,
        vol,
        opt_type,
        BlackScholesAlgorithmTypes.LEISEN_REIMER,
        num_steps=2001,
    )

    assert value == pytest.approx(reference, abs=5e-3)


########################################################################################


@pytest.mark.parametrize(
    "algo_type",
    [BlackScholesAlgorithmTypes.DEFAULT, BlackScholesAlgorithmTypes.FINITE_DIFFERENCE],
)
def test_negative_dividend_yield_is_rejected(algo_type):
    """A stock's dividend yield cannot be negative. The pricers accept a negative
    q because it is the foreign rate for FX options, so the equity product checks it."""

    option = EquityAmericanOption(expiry_dt, strike_price, OptionTypes.AMERICAN_PUT)

    with pytest.raises(FinError, match="Dividend yield"):
        option.value(
            value_dt,
            stock_price,
            discount_curve,
            FlatDiscountCurve(value_dt, -0.01),
            model,
            algo_type=algo_type,
        )


########################################################################################


def test_negative_interest_rate_is_allowed():
    """Interest rates can be negative for equity options too."""

    option = EquityAmericanOption(expiry_dt, strike_price, OptionTypes.AMERICAN_PUT)

    value = option.value(
        value_dt,
        stock_price,
        FlatDiscountCurve(value_dt, -0.01),
        dividend_curve,
        model,
        algo_type=BlackScholesAlgorithmTypes.FINITE_DIFFERENCE,
    )

    assert value > 0.0


########################################################################################


@pytest.mark.parametrize(
    "algo_type",
    [BlackScholesAlgorithmTypes.CRR_TREE, BlackScholesAlgorithmTypes.CRR_RICHARDSON],
)
def test_short_expiry_american_call_without_dividends(algo_type):
    """Without dividends an American call is worth the European call. A two week
    expiry is below the 10 step minimum of the tree at 200 steps a year, and the
    trees must still have N and N+1 steps for the even-odd average to work."""

    short_expiry_dt = value_dt.add_days(14)
    no_dividend_curve = FlatDiscountCurve(value_dt, 0.0)

    european = EquityAmericanOption(
        short_expiry_dt, strike_price, OptionTypes.EUROPEAN_CALL
    ).value(value_dt, stock_price, discount_curve, no_dividend_curve, model)

    american = EquityAmericanOption(
        short_expiry_dt, strike_price, OptionTypes.AMERICAN_CALL
    ).value(
        value_dt,
        stock_price,
        discount_curve,
        no_dividend_curve,
        model,
        algo_type=algo_type,
    )

    assert american == pytest.approx(european, rel=2.5e-3)


########################################################################################


# References are a CRR tree written separately from the library, averaged over 5,000
# and 5,001 steps. Barone-Adesi-Whaley is an approximation, so it is compared to 0.03.
BAW_PUT = (30 / 365, 130.0, 0.04, 0.013, 0.20, OptionTypes.AMERICAN_PUT)
BAW_CALL = (30 / 365, 100.0, 0.01, 0.05, 0.20, OptionTypes.AMERICAN_CALL)


@pytest.mark.parametrize(
    "contract, spot, reference",
    [
        # Deep in the money: exercised now
        (BAW_PUT, 80.0, 50.0),
        (BAW_PUT, 100.0, 30.0),
        (BAW_CALL, 130.0, 30.0),
        (BAW_CALL, 150.0, 50.0),
        # The same contracts nearer the money
        (BAW_PUT, 120.0, 10.119),
        (BAW_PUT, 130.0, 2.8443),
        (BAW_PUT, 140.0, 0.33),
        (BAW_CALL, 95.0, 0.5123),
        (BAW_CALL, 100.0, 2.1447),
        (BAW_CALL, 105.0, 5.4521),
    ],
)
def test_barone_adesi_whaley_far_from_the_exercise_boundary(contract, spot, reference):
    """The exercise boundary does not depend on the spot price, so a spot far from
    it must not stop the search for it from converging."""

    t, k, r, q, vol, opt_type = contract

    value = american_value(
        spot,
        t,
        k,
        r,
        q,
        vol,
        opt_type,
        BlackScholesAlgorithmTypes.BARONE_ADESI_WHALEY,
    )

    assert value == pytest.approx(reference, abs=0.03)


########################################################################################


def test_barone_adesi_whaley_call_with_small_dividend_yield():
    """With a small dividend yield the exercise boundary is hundreds of times the
    strike. Rounding then keeps the search steps above a fixed tolerance of 1e-7."""

    value = american_value(
        110.0,
        30 / 365,
        100.0,
        0.05,
        0.0001,
        0.30,
        OptionTypes.AMERICAN_CALL,
        BlackScholesAlgorithmTypes.BARONE_ADESI_WHALEY,
    )

    # Same CRR tree as above
    assert value == pytest.approx(10.9614, abs=1e-3)


########################################################################################


def test_barone_adesi_whaley_in_the_money_put_product():
    """A one month put with spot 100 and strike 130 is worth its exercise value."""

    start_dt = Date(22, 12, 2026)
    option = EquityAmericanOption(
        Date(22, 1, 2027), 130.0, OptionTypes.AMERICAN_PUT
    )

    value = option.value(
        start_dt,
        100.0,
        FlatDiscountCurve(start_dt, 0.04),
        FlatDiscountCurve(start_dt, 0.013),
        BlackScholes(0.20),
        algo_type=BlackScholesAlgorithmTypes.BARONE_ADESI_WHALEY,
    )

    assert value == pytest.approx(30.0, abs=1e-6)


########################################################################################


@pytest.mark.parametrize("spot", [60.0, 100.0, 150.0])
@pytest.mark.parametrize(
    "r, q", [(-0.03, 0.0), (-0.03, 0.02), (-0.03, -0.01), (-0.02, -0.02)]
)
def test_barone_adesi_whaley_put_at_negative_rates_is_european(spot, r, q):
    """With r <= 0 and q >= r the put is never exercised early, so it is worth the
    same as the European put."""

    args = (spot, 3.0, 100.0, r, q, 0.10)

    value = american_value(
        *args,
        OptionTypes.AMERICAN_PUT,
        BlackScholesAlgorithmTypes.BARONE_ADESI_WHALEY,
    )

    assert value == pytest.approx(
        american_value(*args, OptionTypes.EUROPEAN_PUT), abs=1e-10
    )


########################################################################################


# References are a CRR tree written separately from the library, averaged over 3,000
# and 3,001 steps. QuantLib's finite difference engine agrees to 0.003.
@pytest.mark.parametrize(
    "spot, reference",
    [
        (90.0, 1.2991),
        (100.0, 4.2757),
        (150.0, 50.0),
    ],
)
def test_barone_adesi_whaley_call_at_negative_rates(spot, reference):
    """With r < 0 and no dividends a call can be worth exercising early. At a spot
    of 150 the European price is 40.88, below the exercise value of 50."""

    value = american_value(
        spot,
        3.0,
        100.0,
        -0.03,
        0.0,
        0.10,
        OptionTypes.AMERICAN_CALL,
        BlackScholesAlgorithmTypes.BARONE_ADESI_WHALEY,
    )

    assert value == pytest.approx(reference, abs=0.05)


########################################################################################


# References are a CRR tree written separately from the library, averaged over 3,000
# and 3,001 steps. The library's finite difference pricer agrees to 0.002.
@pytest.mark.parametrize(
    "algo_type",
    [
        BlackScholesAlgorithmTypes.BJERKSUND_STENSLAND_1993,
        BlackScholesAlgorithmTypes.BJERKSUND_STENSLAND_2002,
    ],
)
@pytest.mark.parametrize(
    "spot, t, high_rate, low_rate, vol, reference",
    [
        (100.0, 10.0, 0.10, 0.00, 0.16, 4.4126),
        (100.0, 10.0, 0.10, 0.00, 0.15, 3.9089),
        (100.0, 5.0, 0.08, 0.01, 0.08, 1.6246),
    ],
)
def test_bjerksund_stensland_long_maturity_with_negative_carry(
    algo_type, spot, t, high_rate, low_rate, vol, reference
):
    """A put with r well above q, or a call with q well above r, keeps its early
    exercise value at long maturities. The exercise trigger used to fall towards the
    strike and then below it, giving 1.01 in the first case and nan in the second."""

    put = american_value(
        spot, t, 100.0, high_rate, low_rate, vol, OptionTypes.AMERICAN_PUT, algo_type
    )
    call = american_value(
        spot, t, 100.0, low_rate, high_rate, vol, OptionTypes.AMERICAN_CALL, algo_type
    )

    assert put == pytest.approx(reference, abs=0.04)
    assert call == pytest.approx(reference, abs=0.04)


########################################################################################


@pytest.mark.parametrize(
    "algo_type",
    [
        BlackScholesAlgorithmTypes.BJERKSUND_STENSLAND_1993,
        BlackScholesAlgorithmTypes.BJERKSUND_STENSLAND_2002,
    ],
)
def test_bjerksund_stensland_put_does_not_lose_value_with_maturity(algo_type):
    """A longer American option can always be exercised when a shorter one can."""

    values = [
        american_value(
            100.0, t, 100.0, 0.08, 0.01, 0.12, OptionTypes.AMERICAN_PUT, algo_type
        )
        for t in np.linspace(0.25, 20.0, 80)
    ]

    assert np.all(np.diff(values) >= -1e-4)
