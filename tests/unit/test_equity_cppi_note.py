from math import erf, exp, log, sqrt

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.models.cppi_mc import cppi_mc, cppi_value_no_limit
from financepy.products.equity.equity_cppi_note import EquityCPPINote
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_vars import G_DAYS_IN_YEAR
from financepy.utils.schedule import Schedule

START_DT = Date(1, 2, 2021)
MATURITY_DT = Date(1, 2, 2024)
QUARTERLY_DTS = Schedule(START_DT, MATURITY_DT, FrequencyTypes.QUARTERLY).generate()
DISCOUNT_CURVE = FlatDiscountCurve(START_DT, 0.04)
MODEL = BlackScholes(0.30)

# Uneven rebalancing times and discount factors that are not flat
TIMES = np.array([0.1, 0.35, 0.6, 1.0, 1.2, 1.7, 2.0])
DFS = np.exp(-0.03 * TIMES - 0.01 * TIMES**2)

########################################################################################


def normal_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def put_value(stock, strike, vol, t):
    """Black-Scholes put for a strike that is given as its present value."""
    d1 = log(stock / strike) / (vol * sqrt(t)) + 0.5 * vol * sqrt(t)
    return strike * normal_cdf(vol * sqrt(t) - d1) - stock * normal_cdf(-d1)


def shortfall_probability(multiplier, vol, times):
    """Balder, Brandl and Mahayni (2009), without a limit on the exposure. In each
    period the portfolio falls below the floor if the stock loses more than
    1 / multiplier against the bond."""

    prob_no_shortfall = 1.0

    for t in np.diff(times, prepend=0.0):
        d2 = log(multiplier / (multiplier - 1.0)) / (vol * sqrt(t)) - 0.5 * vol * sqrt(t)
        prob_no_shortfall *= normal_cdf(d2)

    return 1.0 - prob_no_shortfall


def simulate(multiplier, guarantee=1.0, max_exposure=None, vol=0.30, stock_value=None):
    return cppi_mc(TIMES, DFS, 1.0, stock_value, guarantee, multiplier, max_exposure, vol, 100_000, 4242)


def assert_mean(samples, expected):
    """The average is within four standard errors, and these are not zero."""
    error = np.std(samples) / sqrt(len(samples))
    assert 0.0 < abs(np.mean(samples) - expected) < 4.0 * error


def note(multiplier=5.0, **kwargs):
    return EquityCPPINote(QUARTERLY_DTS, multiplier, **kwargs)


########################################################################################


@pytest.mark.parametrize("multiplier, vol", [(3.0, 0.40), (5.0, 0.25), (8.0, 0.20)])
def test_simulation_matches_closed_forms(multiplier, vol):
    portfolio, shortfall = simulate(multiplier, vol=vol)
    assert_mean(portfolio < 1.0, shortfall_probability(multiplier, vol, TIMES))
    assert_mean(1.0 + shortfall, cppi_value_no_limit(TIMES, DFS, 1.0, None, 1.0, multiplier, vol))


@pytest.mark.parametrize(
    "freq_type, multiplier", [(FrequencyTypes.QUARTERLY, 3.0), (FrequencyTypes.MONTHLY, 4.0)]
)
def test_exact_value_matches_simulation(freq_type, multiplier):
    # The shortfall with monthly dates is less than 0.01 for a notional of 1000
    dts = Schedule(START_DT, MATURITY_DT, freq_type).generate()
    product = EquityCPPINote(dts, multiplier, max_exposure=None, notional=1000.0)
    exact = product.value(START_DT, 1000.0, DISCOUNT_CURVE, BlackScholes(0.25))
    result = product.value_mc(START_DT, 1000.0, DISCOUNT_CURVE, BlackScholes(0.25))
    assert 0.0 < result.std_err < 0.02 * (exact - 1000.0)
    assert result.value == pytest.approx(exact, abs=4.0 * result.std_err)


@pytest.mark.parametrize("portfolio_value, stock_value", [(1.05, 0.40), (0.90, 0.50)])
def test_exact_value_between_rebalancing_dates(portfolio_value, stock_value):
    # In the second case the portfolio is below the floor but still has stock
    product = note(4.0, max_exposure=None)
    inputs = (QUARTERLY_DTS[3].add_days(20), portfolio_value, DISCOUNT_CURVE, MODEL, stock_value)
    result = product.value_mc(*inputs)
    assert 0.0 < result.std_err < 0.001
    assert result.value == pytest.approx(product.value(*inputs), abs=4.0 * result.std_err)


@pytest.mark.parametrize("stock_value", [None, 0.9])
@pytest.mark.parametrize("max_exposure", [0.8, 1.5, None])
def test_shortfall_matches_the_portfolio_at_maturity(max_exposure, stock_value):
    portfolio, shortfall = simulate(5.0, 0.98, max_exposure, stock_value=stock_value)
    assert_mean(shortfall - DFS[-1] * np.maximum(0.98 - portfolio, 0.0), 0.0)


@pytest.mark.parametrize("max_exposure", [0.7, 1.0, 1.5, None])
@pytest.mark.parametrize("guarantee", [0.0, 0.9])
def test_portfolio_is_a_martingale(guarantee, max_exposure):
    assert_mean(DFS[-1] * simulate(2.0, guarantee, max_exposure)[0], 1.0)


@pytest.mark.parametrize("max_exposure", [0.6, 1.0, 1.4, None])
def test_value_matches_quadrature(max_exposure):
    # Two periods: integrate over the first and value the second as a put
    t1, t2, vol, guarantee = 0.5, 1.25, 0.35, 0.95
    df1, df2 = 0.98, 0.94
    floor = guarantee * df2
    limit = np.inf if max_exposure is None else max_exposure

    def next_shortfall(v):
        stock = min(4.0 * (v - floor), limit * v)
        strike = stock - (v - floor)
        return put_value(stock, strike, vol, t2 - t1) if strike > 0.0 else 0.0

    stock = min(4.0 * (1.0 - floor), limit)
    z = np.linspace(-8.0, 8.0, 4001)
    weights = np.exp(-0.5 * z**2) / sqrt(2.0 * np.pi) * (z[1] - z[0])
    v1 = 1.0 + stock * (np.exp(vol * sqrt(t1) * z - 0.5 * vol**2 * t1) - 1.0)
    expected = sum(w * (floor - v if v <= floor else next_shortfall(v)) for v, w in zip(v1, weights))

    times, dfs = np.array([t1, t2]), np.array([df1, df2])
    shortfall = cppi_mc(times, dfs, 1.0, None, guarantee, 4.0, max_exposure, vol, 100_000, 4242)[1]
    assert_mean(shortfall, expected)

    if max_exposure is None:
        exact = cppi_value_no_limit(times, dfs, 1.0, None, guarantee, 4.0, vol)
        assert exact == pytest.approx(1.0 + expected, abs=1e-6)


def test_exact_value_is_a_product_over_the_periods():
    times = np.array([0.5, 1.0, 1.5, 2.0])
    floor = exp(-0.10)
    growth = 1.0 + put_value(5.0, 4.0, 0.40, 0.5)
    exact = cppi_value_no_limit(times, np.exp(-0.05 * times), 1.0, None, 1.0, 5.0, 0.40)
    assert exact == pytest.approx(floor + (1.0 - floor) * growth**4, abs=1e-10)


@pytest.mark.parametrize(
    "days, portfolio_value, stock_value", [(0, 1.0, None), (0, 0.8, None), (20, 1.0, 0.6), (20, 0.8, 0.6)]
)
def test_limit_that_is_never_reached(days, portfolio_value, stock_value):
    # On and between two dates, above and below the floor
    inputs = (START_DT.add_days(days), portfolio_value, DISCOUNT_CURVE, MODEL, stock_value)
    exact = note(5.0, max_exposure=None).value(*inputs)
    assert note(5.0, max_exposure=5.0).value(*inputs) == exact

    product = note(5.0, max_exposure=4.9)
    assert product.value(*inputs) == product.value_mc(*inputs).value


def test_multiplier_zero_is_the_bond():
    np.testing.assert_allclose(simulate(0.0)[0], 1.0 / DFS[-1], rtol=1e-12)
    result = note(0.0).value_mc(START_DT, 1.0, DISCOUNT_CURVE, MODEL)
    assert result.value == pytest.approx(1.0, abs=1e-10)
    assert result.std_err == pytest.approx(0.0, abs=1e-10)


def test_multiplier_one_is_the_floor_plus_a_stock_position():
    # The cushion is invested in the stock and never traded
    stock = (simulate(1.0)[0] - 1.0) * DFS[-1] / (1.0 - DFS[-1])
    assert_mean(np.log(stock), -0.5 * 0.30**2 * TIMES[-1])
    assert np.std(np.log(stock)) == pytest.approx(0.30 * sqrt(TIMES[-1]), rel=0.01)
    product = note(1.0, max_exposure=None)
    result = product.value_mc(START_DT, 1.0, DISCOUNT_CURVE, MODEL)
    assert (result.value, result.std_err) == (1.0, 0.0)
    assert product.value(START_DT, 1.0, DISCOUNT_CURVE, MODEL) == pytest.approx(1.0, abs=1e-12)


def test_frequent_rebalancing_matches_continuous_time():
    # Without a limit the cushion is lognormal with volatility multiplier x vol
    times = np.linspace(0.0, 1.0, 2001)[1:]
    portfolio = cppi_mc(times, np.exp(-0.05 * times), 1.0, None, 1.0, 4.0, None, 0.20, 10_000, 4242)[0]
    cushion = (portfolio - 1.0) * exp(-0.05) / (1.0 - exp(-0.05))
    assert np.min(cushion) > 0.0
    assert np.mean(np.log(cushion)) == pytest.approx(-0.5 * 0.80**2, abs=4.0 * 0.80 / sqrt(10_000))
    assert np.std(np.log(cushion)) == pytest.approx(0.80, rel=0.03)


@pytest.mark.parametrize("max_exposure", [1.0, None])
def test_zero_volatility(max_exposure):
    # All assets earn the riskless rate, so the guarantee matters only if it
    # costs more than the portfolio
    df = DISCOUNT_CURVE.df(QUARTERLY_DTS[-1])
    for portfolio_value, expected in [(1.0, 1.0), (0.8, df)]:
        with np.errstate(divide="raise", invalid="raise"):
            product = note(max_exposure=max_exposure)
            value = product.value(START_DT, portfolio_value, DISCOUNT_CURVE, BlackScholes(0.0))
        assert value == pytest.approx(expected, abs=1e-10)


def test_below_the_floor_the_note_is_a_bond():
    # Nothing is invested in the stock again. With borrowing the portfolio can
    # even be negative.
    portfolio = cppi_mc(TIMES, DFS, -0.1, None, 1.0, 5.0, 2.0, 0.30, 10, 4242)[0]
    np.testing.assert_allclose(portfolio, -0.1 / DFS[-1], rtol=1e-12)

    df = DISCOUNT_CURVE.df(QUARTERLY_DTS[-1])
    for portfolio_value in [0.99 * df, 0.0, -0.1]:
        with np.errstate(divide="raise", invalid="raise"):
            result = note(max_exposure=2.0).value_mc(START_DT, portfolio_value, DISCOUNT_CURVE, MODEL)
        assert result.value == pytest.approx(df, abs=1e-10)
        assert result.std_err == pytest.approx(0.0, abs=1e-10)
        exact = note(max_exposure=None).value(START_DT, portfolio_value, DISCOUNT_CURVE, MODEL)
        assert exact == pytest.approx(df, abs=1e-10)


def test_no_cushion():
    # With a rate of zero the floor is the portfolio, whatever the growth is
    curve = FlatDiscountCurve(START_DT, 0.0)
    dts = Schedule(START_DT, MATURITY_DT, FrequencyTypes.MONTHLY).generate()
    product = EquityCPPINote(dts, 10.0, max_exposure=None)
    with np.errstate(divide="raise"):
        value = product.value(START_DT, 1.0, curve, BlackScholes(1.0))
    assert value == pytest.approx(1.0, abs=1e-10)


########################################################################################


def test_value_on_a_rebalancing_date():
    # The same as a new note on the dates that are left. The curve may start
    # before the valuation date, and stock_value is not used.
    value_dt = QUARTERLY_DTS[5]
    new_note = EquityCPPINote(QUARTERLY_DTS[5:], 5.0)
    expected = new_note.value(value_dt, 0.97, FlatDiscountCurve(value_dt, 0.04), MODEL)
    assert expected > 0.971
    for stock_value in [None, 0.2]:
        value = note().value(value_dt, 0.97, DISCOUNT_CURVE, MODEL, stock_value)
        assert value == pytest.approx(expected, abs=1e-12)


def test_value_between_rebalancing_dates():
    # In the last period the note is the portfolio plus one put, also if the
    # stock has fallen so far that the portfolio is below the floor
    value_dt = QUARTERLY_DTS[-2].add_days(30)
    maturity_dt = QUARTERLY_DTS[-1]
    floor = DISCOUNT_CURVE.df(maturity_dt) / DISCOUNT_CURVE.df(value_dt)

    t = (maturity_dt - value_dt) / G_DAYS_IN_YEAR

    for bond_value in [0.45, 0.35]:
        put = put_value(0.60, floor - bond_value, 0.30, t)
        value = note().value(value_dt, 0.60 + bond_value, DISCOUNT_CURVE, MODEL, stock_value=0.60)
        assert value == pytest.approx(0.60 + bond_value + put, abs=1e-10)


@pytest.mark.parametrize("max_exposure", [1.0, None])
def test_value_at_maturity_is_the_payoff(max_exposure):
    product = note(guarantee=0.9, max_exposure=max_exposure, notional=100.0)
    for portfolio_value, payoff in [(85.0, 90.0), (120.0, 120.0)]:
        value = product.value(QUARTERLY_DTS[-1], portfolio_value, DISCOUNT_CURVE, MODEL)
        assert value == pytest.approx(payoff, abs=1e-10)


@pytest.mark.parametrize("max_exposure", [1.0, None])
def test_only_the_last_discount_factor_matters(max_exposure):
    # It sets the floor. The stock and the bond both grow with the curve.
    curve = DiscountCurve(START_DT, QUARTERLY_DTS[4::4], np.array([0.99, 0.95, 0.88]))
    other_curve = DiscountCurve(START_DT, QUARTERLY_DTS[-1:], np.array([0.88]))
    product = note(max_exposure=max_exposure)
    value = product.value(START_DT, 1.0, curve, MODEL)
    assert value > 1.001
    assert value == pytest.approx(product.value(START_DT, 1.0, other_curve, MODEL), abs=1e-12)


def test_seed_and_number_of_paths():
    np.random.seed(1)
    expected = np.random.random()
    np.random.seed(1)
    value = note().value(START_DT, 1.0, DISCOUNT_CURVE, MODEL)
    assert np.random.random() == expected
    assert note().value(START_DT, 1.0, DISCOUNT_CURVE, MODEL) == value
    assert note().value(START_DT, 1.0, DISCOUNT_CURVE, MODEL, seed=1) != value

    # Without a limit there is no simulation
    product = note(max_exposure=None)
    exact = product.value(START_DT, 1.0, DISCOUNT_CURVE, MODEL)
    assert product.value(START_DT, 1.0, DISCOUNT_CURVE, MODEL, seed=1) == exact

    std_err = note().value_mc(START_DT, 1.0, DISCOUNT_CURVE, MODEL).std_err
    more_paths = note().value_mc(START_DT, 1.0, DISCOUNT_CURVE, MODEL, num_paths=200_000)
    assert more_paths.std_err == pytest.approx(0.5 * std_err, rel=0.05)


########################################################################################


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"rebalancing_dts": [START_DT]}, "start date and a maturity date"),
        ({"rebalancing_dts": [START_DT, START_DT]}, "increasing order"),
        ({"multiplier": "4"}, "multiplier"),
        ({"multiplier": -1.0}, "Multiplier"),
        ({"multiplier": np.inf}, "Multiplier"),
        ({"guarantee": -0.1}, "Guarantee"),
        ({"guarantee": np.nan}, "Guarantee"),
        ({"guarantee": np.inf}, "Guarantee"),
        ({"max_exposure": -0.1}, "Maximum exposure"),
        ({"max_exposure": np.inf}, "Maximum exposure"),
        ({"notional": 0.0}, "Notional"),
        ({"notional": np.inf}, "Notional"),
    ],
)
def test_invalid_contract(kwargs, message):
    inputs = {"rebalancing_dts": QUARTERLY_DTS, "multiplier": 4.0, **kwargs}
    with pytest.raises(FinError, match=message):
        EquityCPPINote(**inputs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"value_dt": "1 Feb 2021"}, "not a Date"),
        ({"value_dt": START_DT.add_days(-1)}, "before start date"),
        ({"value_dt": QUARTERLY_DTS[-1].add_days(1)}, "after maturity date"),
        ({"portfolio_value": np.ones(2)}, "scalars"),
        ({"portfolio_value": np.nan}, "Portfolio value"),
        ({"discount_curve": FlatDiscountCurve(START_DT.add_days(1), 0.04)}, "anchor date"),
        ({"model": None}, "Model"),
        ({"model": BlackScholes(np.array([0.1, 0.2]))}, "scalars"),
        ({"model": BlackScholes(-0.1)}, "Volatility"),
        ({"model": BlackScholes(np.inf)}, "Volatility"),
        ({"value_dt": START_DT.add_days(1)}, "stock_value"),
        ({"value_dt": START_DT.add_days(1), "stock_value": -0.1}, "stock_value"),
        ({"value_dt": START_DT.add_days(1), "stock_value": np.inf}, "stock_value"),
        ({"num_paths": 1}, "Number of paths"),
    ],
)
def test_invalid_valuation(kwargs, message):
    inputs = {
        "value_dt": START_DT,
        "portfolio_value": 1.0,
        "discount_curve": DISCOUNT_CURVE,
        "model": MODEL,
        **kwargs,
    }
    with pytest.raises(FinError, match=message):
        note().value(**inputs)


def test_repr():
    text = repr(note(4.0, guarantee=0.9))
    assert "OBJECT TYPE: EquityCPPINote" in text
    assert "MULTIPLIER: 4.0" in text
    assert "GUARANTEE: 0.9" in text
    assert "MAX EXPOSURE: 1.0" in text
