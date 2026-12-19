# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""Analytic Greeks of European vanilla, index and power options against central
differences of each product's own value(). The differences are computed here and
call no Greek method, so the two sides are independent.

Units are those of the analytic code: delta and gamma per unit of the underlying,
vega per unit of volatility (0.01 is one vol point), theta per year and negative
when the option loses value as time passes, rho per unit of rate.

The prices in value() use a polynomial normal CDF (Hull, absolute error below
7.5e-8), while the closed-form Greeks are derivatives of the exact price. A
difference of value() therefore converges to the derivative of the
approximation, not to the closed form. That residual does not shrink with the
bump size, and it sets the absolute floors below. It is largest for gamma close
to expiry, see test_near_expiry_gamma_residual_comes_from_the_price."""

import itertools
from math import erf, exp, log, pi, sqrt

import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black import Black
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_american_option import EquityAmericanOption
from financepy.products.equity.equity_index_option import EquityIndexOption
from financepy.products.equity.equity_power_option import EquityPowerOption
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.utils.date import Date
from financepy.utils.global_types import OptionTypes
from financepy.utils.global_vars import G_DAYS_IN_YEAR

CALL = OptionTypes.EUROPEAN_CALL
PUT = OptionTypes.EUROPEAN_PUT

VALUE_DT = Date(1, 1, 2025)
STRIKE = 100.0

# Strikes are 100, so 50 and 200 are deep in or out of the money. Theta moves the
# valuation date by up to two days, so the shortest expiry is a week.
DAYS = (7, 91, 365, 1826)
SPOTS = (50.0, 80.0, 100.0, 125.0, 200.0)
VOLS = (0.10, 0.40)
RATES = (-0.01, 0.05)
DIVIDENDS = (0.0, 0.03)
OPT_TYPES = (CALL, PUT)

# Spot bumps are a fraction of one standard deviation of the stock, S vol sqrt(t).
# A fixed fraction of S would be several standard deviations wide a week before
# expiry. Delta uses 0.01: from 0.001 to 0.03 the result only moves within the
# residual above. Gamma uses 0.05. The polynomial CDF has a second derivative
# that jumps at 0, and a narrow bump near the money sees that jump: at 0.01 the
# index gamma a week before expiry is 2% off. At 0.05 the worst case is 0.4%, and
# the truncation error, h^2 / 12 times the fourth derivative, is still smaller.
DELTA_BUMP = 0.01
GAMMA_BUMP = 0.05
VOL_BUMP = 1e-4
RATE_BUMP = 1e-4

# Accepted error |analytic - numeric| <= rtol |numeric| + atol, about twice the
# largest error seen on the grid. Largest errors: delta 5.2e-5 (of 0.50), gamma
# 0.43% (index, a week before expiry, at the money), vega 5.4e-4 (of 10.5) and
# 3.4e-4 (of 1.08), theta 5.5e-3 (of 55, a week before expiry), rho 6.5e-3 (of
# 265) and 7.6e-4 (of 11.8), power delta 7.5e-3 (of 104) and 3.8e-5 (of 0.04).
TOLERANCE = {
    "delta": (0.0, 1.5e-4),
    "gamma": (8e-3, 1e-5),
    "vega": (1e-4, 4e-4),
    "theta": (2e-4, 1e-3),
    "rho": (1e-4, 3e-4),
    "power_delta": (2e-4, 1e-4),
}

########################################################################################


def norm_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_pdf(x):
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def closed_form_price(spot, t, r, q, vol, is_call):
    """Black-Scholes price with the exact normal CDF, written out here."""
    sd = vol * sqrt(t)
    d1 = (log(spot / STRIKE) + (r - q) * t) / sd + 0.5 * sd
    d2 = d1 - sd
    if is_call:
        return spot * exp(-q * t) * norm_cdf(d1) - STRIKE * exp(-r * t) * norm_cdf(d2)
    return STRIKE * exp(-r * t) * norm_cdf(-d2) - spot * exp(-q * t) * norm_cdf(-d1)


def within_tolerance(greek, analytic, numeric):
    rtol, atol = TOLERANCE[greek]
    return abs(analytic - numeric) <= rtol * abs(numeric) + atol


def catches_one_percent(greek, numeric):
    rtol, atol = TOLERANCE[greek]
    return rtol * abs(numeric) + atol < 0.01 * abs(numeric)


def richardson_theta(value_on):
    """Theta per year from the price on valuation dates moved by -2, -1, +1 and
    +2 days. Moving the valuation date forward shortens the option, so this is
    dV/d(valuation date). The one and two day central differences have errors in
    dt^2 and 4 dt^2, so (4 D1 - D2) / 3 removes the dt^2 term. A week before
    expiry the one day central difference alone is up to 0.3% off, and a one
    day forward difference up to 4.6%."""
    dt = 1.0 / G_DAYS_IN_YEAR
    d1 = (value_on(1) - value_on(-1)) / (2.0 * dt)
    d2 = (value_on(2) - value_on(-2)) / (4.0 * dt)
    return (4.0 * d1 - d2) / 3.0


########################################################################################


def vanilla_value(option, spot, r, q, vol, shift_days=0):
    value_dt = VALUE_DT.add_days(shift_days)
    discount_curve = FlatDiscountCurve(value_dt, r)
    dividend_curve = FlatDiscountCurve(value_dt, q)
    return float(
        option.value(value_dt, spot, discount_curve, dividend_curve, BlackScholes(vol))
    )


def spot_differences(value_at, spot, sd, delta_bump=DELTA_BUMP, gamma_bump=GAMMA_BUMP):
    """Central first and second differences in the spot or forward, with bumps
    given as fractions of the standard deviation sd = S vol sqrt(t)."""
    h = delta_bump * sd
    delta = (value_at(spot + h) - value_at(spot - h)) / (2.0 * h)
    h = gamma_bump * sd
    gamma = (value_at(spot + h) - 2.0 * value_at(spot) + value_at(spot - h)) / (h * h)
    return delta, gamma


def vanilla_numeric_greeks(option, spot, r, q, vol, t, **bumps):
    delta, gamma = spot_differences(
        lambda s: vanilla_value(option, s, r, q, vol),
        spot,
        spot * vol * sqrt(t),
        **bumps,
    )
    return {
        "delta": delta,
        "gamma": gamma,
        "vega": (
            vanilla_value(option, spot, r, q, vol + VOL_BUMP)
            - vanilla_value(option, spot, r, q, vol - VOL_BUMP)
        )
        / (2.0 * VOL_BUMP),
        "rho": (
            vanilla_value(option, spot, r + RATE_BUMP, q, vol)
            - vanilla_value(option, spot, r - RATE_BUMP, q, vol)
        )
        / (2.0 * RATE_BUMP),
        "theta": richardson_theta(
            lambda days: vanilla_value(option, spot, r, q, vol, days)
        ),
    }


def vanilla_analytic(option, greek, spot, r, q, vol):
    return float(
        getattr(option, greek)(
            VALUE_DT,
            spot,
            FlatDiscountCurve(VALUE_DT, r),
            FlatDiscountCurve(VALUE_DT, q),
            BlackScholes(vol),
        )
    )


def vanilla_cases():
    for days, spot, vol, r, q, opt_type in itertools.product(
        DAYS, SPOTS, VOLS, RATES, DIVIDENDS, OPT_TYPES
    ):
        option = EquityVanillaOption(VALUE_DT.add_days(days), STRIKE, opt_type)
        yield option, days / G_DAYS_IN_YEAR, spot, r, q, vol


def index_value(option, forward, r, vol, shift_days=0):
    value_dt = VALUE_DT.add_days(shift_days)
    return float(
        option.value(value_dt, forward, FlatDiscountCurve(value_dt, r), Black(vol))
    )


def index_numeric_greeks(option, forward, r, vol, t):
    delta, gamma = spot_differences(
        lambda f: index_value(option, f, r, vol), forward, forward * vol * sqrt(t)
    )
    return {
        "delta": delta,
        "gamma": gamma,
        "vega": (
            index_value(option, forward, r, vol + VOL_BUMP)
            - index_value(option, forward, r, vol - VOL_BUMP)
        )
        / (2.0 * VOL_BUMP),
        "theta": richardson_theta(
            lambda days: index_value(option, forward, r, vol, days)
        ),
    }


########################################################################################


@pytest.mark.parametrize("greek", ["delta", "gamma", "vega", "theta", "rho"])
def test_vanilla_greeks_match_central_differences(greek):
    failures = []
    for option, t, spot, r, q, vol in vanilla_cases():
        numeric = vanilla_numeric_greeks(option, spot, r, q, vol, t)[greek]
        analytic = vanilla_analytic(option, greek, spot, r, q, vol)
        if not within_tolerance(greek, analytic, numeric):
            failures.append(
                (option.opt_type.name, t, spot, vol, r, q, analytic, numeric)
            )
    assert not failures, failures


@pytest.mark.parametrize("greek", ["delta", "gamma", "vega", "theta"])
def test_index_greeks_match_central_differences(greek):
    failures = []
    for days, forward, vol, r, opt_type in itertools.product(
        DAYS, SPOTS, VOLS, RATES, OPT_TYPES
    ):
        option = EquityIndexOption(VALUE_DT.add_days(days), STRIKE, opt_type)
        t = days / G_DAYS_IN_YEAR
        numeric = index_numeric_greeks(option, forward, r, vol, t)[greek]
        analytic = float(
            getattr(option, greek)(
                VALUE_DT, forward, FlatDiscountCurve(VALUE_DT, r), Black(vol)
            )
        )
        if not within_tolerance(greek, analytic, numeric):
            failures.append((opt_type.name, t, forward, vol, r, analytic, numeric))
    assert not failures, failures


@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
def test_power_delta_matches_central_difference(power):
    """Only delta is analytic for EquityPowerOption. Its other Greeks are the
    bumps inherited from EquityOption, so they are not checked here."""
    failures = []
    for days, spot, vol, r, q, opt_type in itertools.product(
        DAYS, SPOTS, VOLS, RATES, DIVIDENDS, OPT_TYPES
    ):
        option = EquityPowerOption(
            VALUE_DT.add_days(days), STRIKE**power, opt_type, power
        )
        h = DELTA_BUMP * spot * vol * sqrt(days / G_DAYS_IN_YEAR)
        numeric = (
            vanilla_value(option, spot + h, r, q, vol)
            - vanilla_value(option, spot - h, r, q, vol)
        ) / (2.0 * h)
        analytic = vanilla_analytic(option, "delta", spot, r, q, vol)
        if not within_tolerance("power_delta", analytic, numeric):
            failures.append((opt_type.name, days, spot, vol, r, q, analytic, numeric))
    assert not failures, failures


@pytest.mark.parametrize("greek", ["delta", "gamma", "vega", "theta", "rho"])
def test_tolerances_can_catch_a_one_percent_error(greek):
    """A 1% error is caught wherever the Greek is above atol / (0.01 - rtol):
    0.015 for delta, 0.005 for gamma, 0.04 for vega, 0.1 for theta and 0.03 for
    rho. Below that the Greek is so close to zero that the absolute floor decides,
    which is the case deep in or out of the money (see the limits test). At least
    a third of the grid must be above it, so the check is not mostly vacuous."""
    numerics = [
        vanilla_numeric_greeks(option, spot, r, q, vol, t)[greek]
        for option, t, spot, r, q, vol in vanilla_cases()
    ]
    caught = sum(catches_one_percent(greek, x) for x in numerics)
    assert caught >= len(numerics) / 3, (caught, len(numerics))


@pytest.mark.parametrize(
    "greek, bumps",
    [
        ("delta", {"delta_bump": 0.03}),
        ("delta", {"delta_bump": 0.001}),
        ("gamma", {"gamma_bump": 0.1}),
        ("gamma", {"gamma_bump": 0.03}),
    ],
)
def test_spot_greeks_do_not_depend_on_the_bump_size(greek, bumps):
    failures = []
    for option, t, spot, r, q, vol in vanilla_cases():
        numeric = vanilla_numeric_greeks(option, spot, r, q, vol, t, **bumps)[greek]
        analytic = vanilla_analytic(option, greek, spot, r, q, vol)
        if not within_tolerance(greek, analytic, numeric):
            failures.append((option.opt_type.name, t, spot, vol, r, q))
    assert not failures, failures


########################################################################################


def test_deep_in_and_out_of_the_money_limits():
    """A week before expiry at 200 and 50 against a strike of 100, the option is
    almost surely exercised or not: delta is e^(-q t) or 0, gamma and vega 0."""
    r, q, vol = 0.05, 0.03, 0.40
    t = 7 / G_DAYS_IN_YEAR
    call = EquityVanillaOption(VALUE_DT.add_days(7), STRIKE, CALL)
    put = EquityVanillaOption(VALUE_DT.add_days(7), STRIKE, PUT)

    assert vanilla_analytic(call, "delta", 200.0, r, q, vol) == pytest.approx(
        exp(-q * t), abs=1e-9
    )
    assert vanilla_analytic(put, "delta", 50.0, r, q, vol) == pytest.approx(
        -exp(-q * t), abs=1e-9
    )
    assert vanilla_analytic(call, "delta", 50.0, r, q, vol) == pytest.approx(
        0, abs=1e-9
    )
    assert vanilla_analytic(put, "delta", 200.0, r, q, vol) == pytest.approx(
        0, abs=1e-9
    )
    for option, spot in ((call, 200.0), (call, 50.0), (put, 200.0), (put, 50.0)):
        assert vanilla_analytic(option, "gamma", spot, r, q, vol) == pytest.approx(
            0, abs=1e-9
        )
        assert vanilla_analytic(option, "vega", spot, r, q, vol) == pytest.approx(
            0, abs=1e-9
        )


@pytest.mark.parametrize("gamma_bump", [0.01, 0.001])
def test_near_expiry_gamma_residual_comes_from_the_price(gamma_bump):
    """One day before expiry, at the money, the difference of value() misses the
    analytic gamma by about 1.2% at both bumps, so making the bump smaller does
    not help. The same difference of the closed-form price written here falls
    from 8e-6 to 9e-8 as it should. The residual is in the polynomial CDF of
    value(), not in gamma(), and is why the grid starts a week before expiry."""
    r, q, vol = 0.05, 0.02, 0.40
    t = 1 / G_DAYS_IN_YEAR
    option = EquityVanillaOption(VALUE_DT.add_days(1), STRIKE, CALL)
    analytic = vanilla_analytic(option, "gamma", STRIKE, r, q, vol)
    sd = STRIKE * vol * sqrt(t)

    _, exact_fd = spot_differences(
        lambda s: closed_form_price(s, t, r, q, vol, True),
        STRIKE,
        sd,
        gamma_bump=gamma_bump,
    )
    _, product_fd = spot_differences(
        lambda s: vanilla_value(option, s, r, q, vol), STRIKE, sd, gamma_bump=gamma_bump
    )

    assert exact_fd == pytest.approx(analytic, rel=1e-5)
    assert 0.005 < abs(product_fd / analytic - 1.0) < 0.02


########################################################################################


def test_comparison_rejects_wrong_greeks():
    """Must-fail controls: a 1% error, the wrong sign, vega per vol point, spot
    bumps taken the wrong way, valuation dates moved the wrong way and a one day
    forward difference for theta (3.7% off here) must all be rejected."""
    r, q, vol, days = 0.05, 0.02, 0.20, 7
    t = days / G_DAYS_IN_YEAR
    option = EquityVanillaOption(VALUE_DT.add_days(days), STRIKE, CALL)
    numeric = vanilla_numeric_greeks(option, STRIKE, r, q, vol, t)

    for greek, value in numeric.items():
        analytic = vanilla_analytic(option, greek, STRIKE, r, q, vol)
        assert within_tolerance(greek, analytic, value), greek
        assert not within_tolerance(greek, 1.01 * analytic, value), greek
        assert not within_tolerance(greek, -analytic, value), greek

    vega = vanilla_analytic(option, "vega", STRIKE, r, q, vol)
    assert not within_tolerance("vega", vega / 100.0, numeric["vega"])

    h = DELTA_BUMP * STRIKE * vol * sqrt(t)
    swapped_delta = (
        vanilla_value(option, STRIKE - h, r, q, vol)
        - vanilla_value(option, STRIKE + h, r, q, vol)
    ) / (2.0 * h)
    delta = vanilla_analytic(option, "delta", STRIKE, r, q, vol)
    assert not within_tolerance("delta", delta, swapped_delta)

    theta = vanilla_analytic(option, "theta", STRIKE, r, q, vol)
    one_day_forward = (
        vanilla_value(option, STRIKE, r, q, vol, 1)
        - vanilla_value(option, STRIKE, r, q, vol)
    ) * G_DAYS_IN_YEAR
    assert not within_tolerance("theta", theta, one_day_forward)
    backwards = richardson_theta(
        lambda days: vanilla_value(option, STRIKE, r, q, vol, -days)
    )
    assert not within_tolerance("theta", theta, backwards)


########################################################################################


def test_vega_units_are_not_the_same_in_every_product():
    """Records current behaviour, it does not choose a convention.

    For one European call (S = K = 100, t = 1, r = 5%, q = 2%, vol = 20%) the
    closed form is S e^(-q t) n(d1) sqrt(t) with d1 = 0.25, which is
    100 x 0.980199 x 0.386668 = 37.9012 per unit of volatility.

    EquityVanillaOption.vega and EquityIndexOption.vega return that number.
    EquityOption.vega, inherited by EquityAmericanOption, EquityPowerOption and
    the other bumped products, returns V(vol + 0.01) - V(vol): the change for one
    vol point, about 100 times smaller. As a forward difference it also includes
    half the second derivative, 0.5 vomma 0.01^2 with vomma = vega d1 d2 / vol,
    0.000118, so it is about 0.37913 rather than 0.379012 (the code gives
    0.379119; the rest is the third derivative). Rho and theta are per unit of
    rate and per year in both."""
    r, q, vol = 0.05, 0.02, 0.20
    expiry_dt = VALUE_DT.add_days(365)
    t = 1.0
    d1 = (r - q + 0.5 * vol * vol) * t / (vol * sqrt(t))
    d2 = d1 - vol * sqrt(t)
    vega_hand = STRIKE * exp(-q * t) * norm_pdf(d1) * sqrt(t)
    vomma_hand = vega_hand * d1 * d2 / vol
    assert vega_hand == pytest.approx(37.9012, abs=1e-4)

    vanilla = EquityVanillaOption(expiry_dt, STRIKE, CALL)
    assert vanilla_analytic(vanilla, "vega", STRIKE, r, q, vol) == pytest.approx(
        vega_hand, rel=1e-6
    )

    index = EquityIndexOption(expiry_dt, STRIKE, CALL)
    forward = STRIKE * exp((r - q) * t)
    index_vega = index.vega(
        VALUE_DT, forward, FlatDiscountCurve(VALUE_DT, r), Black(vol)
    )
    assert index_vega == pytest.approx(vega_hand, rel=1e-6)

    one_point = vega_hand * 0.01 + 0.5 * vomma_hand * 0.01**2
    assert one_point == pytest.approx(0.379131, abs=1e-6)
    for bumped in (
        EquityAmericanOption(expiry_dt, STRIKE, CALL),
        EquityPowerOption(expiry_dt, STRIKE, CALL, 1.0),
    ):
        assert vanilla_analytic(bumped, "vega", STRIKE, r, q, vol) == pytest.approx(
            one_point, rel=1e-4
        )
