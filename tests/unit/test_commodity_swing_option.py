import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.models.equity_crr_tree import crr_tree_val_avg
from financepy.models.swing_lsmc import swing_lsmc
from financepy.products.commodity.commodity_swing_option import CommoditySwingOption
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes
from financepy.utils.global_vars import G_DAYS_IN_YEAR

CALL = OptionTypes.EUROPEAN_CALL
PUT = OptionTypes.EUROPEAN_PUT

VALUE_DT = Date(1, 1, 2026)
MONTHLY_DTS = [Date(1, m, 2026) for m in range(2, 13)] + [Date(1, 1, 2027)]

SPOT = 100.0
STRIKE = 98.0
RATE = 0.05
YIELD = 0.02

DISCOUNT_CURVE = FlatDiscountCurve(VALUE_DT, RATE)
YIELD_CURVE = FlatDiscountCurve(VALUE_DT, YIELD)
MARKET = (VALUE_DT, SPOT, DISCOUNT_CURVE, YIELD_CURVE)

########################################################################################


def grid_value(opt_type, min_ex, max_ex, vol, kappa):
    """Independent benchmark: dynamic programming on a grid of the log price
    factor, with Gauss-Hermite integration from each date to the next."""

    times = np.array([(dt - VALUE_DT) / G_DAYS_IN_YEAR for dt in MONTHLY_DTS])
    sign = 1 if opt_type == CALL else -1
    z, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()

    def var(t):
        if kappa == 0.0:
            return vol**2 * t
        return vol**2 * (1.0 - np.exp(-2.0 * kappa * t)) / (2.0 * kappa)

    next_x, next_v = None, None

    for i in range(len(times) - 1, -1, -1):
        x = np.linspace(-7.0, 7.0, 2001) * np.sqrt(var(times[i]))
        cont = np.zeros((max_ex + 1, len(x)))

        if next_v is not None:
            dt = times[i + 1] - times[i]
            to_x = x[:, None] * np.exp(-kappa * dt) + np.sqrt(var(dt)) * z
            cont = np.array([np.interp(to_x, next_x, v) @ w for v in next_v])

        forward = SPOT * np.exp((RATE - YIELD) * times[i])
        s = forward * np.exp(x - 0.5 * var(times[i]))
        payoff = np.exp(-RATE * times[i]) * sign * (s - STRIKE)

        v = cont.copy()
        for k in range(max_ex):
            v[k] = payoff + cont[k + 1]
            if k + len(times) - 1 - i >= min_ex:
                v[k] = np.maximum(v[k], cont[k])

        next_x, next_v = x, v

    return np.interp(np.sqrt(var(times[0])) * z, next_x, next_v[0]) @ w


########################################################################################


@pytest.mark.parametrize("opt_type", [CALL, PUT])
@pytest.mark.parametrize("vol, kappa", [(0.3, 0.0), (0.8, 3.0)])
@pytest.mark.parametrize("min_ex, max_ex", [(0, 1), (0, 4), (6, 8), (5, 5)])
def test_matches_grid(opt_type, vol, kappa, min_ex, max_ex):
    option = CommoditySwingOption(MONTHLY_DTS, STRIKE, opt_type, max_ex, min_ex)
    value = option.value(*MARKET, BlackScholes(vol), kappa, num_paths=50000)
    # The standard error is below 0.5% of the value, or below 0.1 when the
    # obligation brings the value close to zero
    benchmark = grid_value(opt_type, min_ex, max_ex, vol, kappa)
    assert value == pytest.approx(benchmark, rel=0.01, abs=0.2)


########################################################################################


def test_longstaff_schwartz_example():
    """First line of table 1 of Longstaff and Schwartz (2001), a put with 50
    exercise dates. Their finite difference value is 4.478."""

    times = np.arange(1, 51) / 50
    dfs = np.exp(-0.06 * times)
    value = swing_lsmc(
        times, 36.0 / dfs, dfs, 40.0, -1, 0, 1, 0.2, 0.0, 100000, 5, 1
    )
    assert value == pytest.approx(4.478, abs=0.02)


########################################################################################


def test_one_right_is_an_american_option():
    dts = [VALUE_DT.add_days(7 * i) for i in range(1, 53)]
    option = CommoditySwingOption(dts, STRIKE, PUT, 1)
    value = option.value(*MARKET, BlackScholes(0.3))

    tree = crr_tree_val_avg(
        SPOT, RATE, YIELD, 0.3, 500, (dts[-1] - VALUE_DT) / G_DAYS_IN_YEAR,
        OptionTypes.AMERICAN_PUT.value, STRIKE, True,
    )
    assert value == pytest.approx(tree["value"], rel=0.015)


########################################################################################


@pytest.mark.parametrize("opt_type", [CALL, PUT])
def test_a_right_for_every_date_is_a_strip_of_vanilla_options(opt_type):
    model = BlackScholes(0.3)
    num_dts = len(MONTHLY_DTS)
    option = CommoditySwingOption(MONTHLY_DTS, STRIKE, opt_type, num_dts)
    strip = sum(
        EquityVanillaOption(dt, STRIKE, opt_type).value(*MARKET, model)
        for dt in MONTHLY_DTS
    )
    value = option.value(*MARKET, model, num_paths=50000)
    assert value == pytest.approx(strip, rel=0.01)


########################################################################################


@pytest.mark.parametrize("kappa", [0.0, 2.0])
@pytest.mark.parametrize("opt_type, sign", [(CALL, 1), (PUT, -1)])
def test_an_obligation_on_every_date_is_a_strip_of_forwards(opt_type, sign, kappa):
    num_dts = len(MONTHLY_DTS)
    option = CommoditySwingOption(
        MONTHLY_DTS, STRIKE, opt_type, num_dts, num_dts, volume=10.0
    )
    strip = sum(
        SPOT * YIELD_CURVE.df(dt) - STRIKE * DISCOUNT_CURVE.df(dt)
        for dt in MONTHLY_DTS
    )
    value = option.value(*MARKET, BlackScholes(0.5), kappa, num_paths=1000)
    assert value == pytest.approx(10.0 * sign * strip, abs=1e-8)


########################################################################################


def test_no_volatility_uses_the_best_dates():
    option = CommoditySwingOption(MONTHLY_DTS, STRIKE, CALL, 3)
    payoffs = [
        SPOT * YIELD_CURVE.df(dt) - STRIKE * DISCOUNT_CURVE.df(dt)
        for dt in MONTHLY_DTS
    ]
    value = option.value(*MARKET, BlackScholes(0.0), num_paths=100)
    assert value == pytest.approx(sum(sorted(payoffs)[-3:]), abs=1e-8)


########################################################################################


def test_value_part_way_through_the_contract():
    model = BlackScholes(0.3)
    value_dt = MONTHLY_DTS[4]
    market = (
        value_dt,
        SPOT,
        FlatDiscountCurve(value_dt, RATE),
        FlatDiscountCurve(value_dt, YIELD),
    )
    option = CommoditySwingOption(MONTHLY_DTS, STRIKE, CALL, 6, 5)
    remaining = CommoditySwingOption(MONTHLY_DTS[4:], STRIKE, CALL, 4, 3)

    value = option.value(*market, model, num_exercised=2)
    assert value == remaining.value(*market, model)

    # Curves anchored before the valuation date give the same forwards
    value = option.value(
        value_dt, SPOT, DISCOUNT_CURVE, YIELD_CURVE, model, num_exercised=2
    )
    assert value == pytest.approx(remaining.value(*market, model), rel=1e-9)

    # All rights used
    used = CommoditySwingOption(MONTHLY_DTS, STRIKE, CALL, 2)
    assert used.value(*market, model, num_exercised=2) == 0.0

    # Four dates have passed
    with pytest.raises(FinError):
        option.value(*market, model, num_exercised=5)

    # Eight dates are left for twelve exercises
    late = CommoditySwingOption(MONTHLY_DTS, STRIKE, CALL, 12, 12)
    with pytest.raises(FinError):
        late.value(*market, model, num_exercised=0)


########################################################################################


@pytest.mark.parametrize(
    "dts, opt_type, max_ex, min_ex",
    [
        ([], CALL, 1, 0),
        (MONTHLY_DTS[::-1], CALL, 1, 0),
        (MONTHLY_DTS, OptionTypes.AMERICAN_CALL, 1, 0),
        (MONTHLY_DTS, CALL, 0, 0),
        (MONTHLY_DTS, CALL, 13, 0),
        (MONTHLY_DTS, CALL, 3, 4),
        (MONTHLY_DTS, CALL, 3, -1),
    ],
)
def test_bad_contracts(dts, opt_type, max_ex, min_ex):
    with pytest.raises(FinError):
        CommoditySwingOption(dts, STRIKE, opt_type, max_ex, min_ex)
