"""An equity option value depends on the forward rates from the valuation date
onwards, not on the date on which the curves start."""

import numpy as np
import pytest
from scipy.stats import norm

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_american_option import EquityAmericanOption
from financepy.products.equity.equity_asian_option import EquityAsianOption
from financepy.products.equity.equity_autocallable import EquityAutocallable
from financepy.products.equity.equity_barrier_option import EquityBarrierOption
from financepy.products.equity.equity_basket_option import EquityBasketOption
from financepy.products.equity.equity_binomial_tree import (
    EquityBinomialTree,
    EquityTreeExerciseTypes,
    EquityTreePayoffTypes,
)
from financepy.products.equity.equity_chooser_option import EquityChooserOption
from financepy.products.equity.equity_compound_option import EquityCompoundOption
from financepy.products.equity.equity_digital_option import (
    DigitalOptionTypes,
    EquityDigitalOption,
)
from financepy.products.equity.equity_fixed_lookback_option import (
    EquityFixedLookbackOption,
)
from financepy.products.equity.equity_float_lookback_option import (
    EquityFloatLookbackOption,
)
from financepy.products.equity.equity_forward_start_option import (
    EquityForwardStartOption,
)
from financepy.products.equity.equity_gap_option import EquityGapOption
from financepy.products.equity.equity_one_touch_option import EquityOneTouchOption
from financepy.products.equity.equity_power_option import EquityPowerOption
from financepy.products.equity.equity_quanto_vanilla_option import (
    EquityQuantoVanillaOption,
)
from financepy.products.equity.equity_rainbow_option import (
    EquityRainbowOption,
    EquityRainbowOptionTypes,
)
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.products.equity.equity_variance_swap import EquityVarianceSwap
from financepy.products.equity.equity_volatility_swap import EquityVolatilitySwap
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import (
    BarrierTypes,
    OptionTypes,
    TouchOptionTypes,
)

CURVE_DT = Date(15, 7, 2025)
VALUE_DT = Date(15, 1, 2026)
CHOOSE_DT = Date(15, 7, 2026)
EXPIRY_DT = Date(15, 1, 2027)
CURVE_DTS = [VALUE_DT.add_days(30 * i) for i in range(1, 15)]

CALL = OptionTypes.EUROPEAN_CALL
MODEL = BlackScholes(0.25)
STOCKS = np.array([100.0, 95.0])
VOLS = np.array([0.2, 0.3])
CORR = np.array([[1.0, 0.3], [0.3, 1.0]])


def curve(start_dt, short_rate, slope):
    """The same upward sloping forward rates, seen from start_dt."""

    def df(dt):
        t = (dt - CURVE_DT) / 365.0
        return np.exp(-short_rate * t - slope * t * t)

    dts = [dt for dt in [CURVE_DT, VALUE_DT, *CURVE_DTS] if dt >= start_dt]
    return DiscountCurve(start_dt, dts, np.array([df(dt) / df(start_dt) for dt in dts]))


def curves(start_dt):
    return curve(start_dt, 0.01, 0.03), curve(start_dt, 0.005, 0.012)


OPTIONS = {
    "american": (EquityAmericanOption(EXPIRY_DT, 100.0, OptionTypes.AMERICAN_PUT), ()),
    "asian": (EquityAsianOption(VALUE_DT, EXPIRY_DT, 100.0, CALL), ()),
    "autocallable": (
        EquityAutocallable(VALUE_DT, EXPIRY_DT, FrequencyTypes.QUARTERLY, 0.08),
        (),
    ),
    "barrier": (
        EquityBarrierOption(EXPIRY_DT, 100.0, BarrierTypes.DOWN_AND_OUT_CALL, 80.0),
        (),
    ),
    "chooser": (
        EquityChooserOption(CHOOSE_DT, EXPIRY_DT, EXPIRY_DT, 100.0, 100.0),
        (),
    ),
    "compound": (
        EquityCompoundOption(CHOOSE_DT, CALL, 5.0, EXPIRY_DT, CALL, 100.0),
        (),
    ),
    "digital": (
        EquityDigitalOption(EXPIRY_DT, 100.0, CALL, DigitalOptionTypes.CASH_OR_NOTHING),
        (),
    ),
    "fixed lookback": (EquityFixedLookbackOption(EXPIRY_DT, CALL, 100.0), (105.0,)),
    "float lookback": (EquityFloatLookbackOption(EXPIRY_DT, CALL), (95.0,)),
    "forward start": (EquityForwardStartOption(CHOOSE_DT, EXPIRY_DT, CALL), ()),
    "gap": (EquityGapOption(EXPIRY_DT, 100.0, 95.0, CALL), ()),
    "one touch": (
        EquityOneTouchOption(
            EXPIRY_DT, TouchOptionTypes.DOWN_AND_IN_CASH_AT_EXPIRY, 85.0
        ),
        (),
    ),
    "power": (EquityPowerOption(EXPIRY_DT, 100.0, CALL, 1.2), ()),
    "vanilla": (EquityVanillaOption(EXPIRY_DT, 100.0, CALL), ()),
}


def assert_same_from_both_curves(value):
    """value(discount_curve, dividend_curve) must not depend on the curve start."""

    expected = value(*curves(VALUE_DT))
    assert value(*curves(CURVE_DT)) == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("name", OPTIONS)
def test_option_value(name):
    option, args = OPTIONS[name]
    assert_same_from_both_curves(
        lambda r, q: float(option.value(VALUE_DT, 100.0, r, q, MODEL, *args))
    )


@pytest.mark.parametrize(
    "name",
    [
        "barrier",
        "chooser",
        "digital",
        "fixed lookback",
        "float lookback",
        "gap",
        "one touch",
        "vanilla",
    ],
)
def test_option_value_mc(name):
    option, args = OPTIONS[name]

    def value(r, q):
        v = option.value_mc(VALUE_DT, 100.0, r, q, MODEL, *args, num_paths=200)
        return float(getattr(v, "value", v))

    assert_same_from_both_curves(value)


@pytest.mark.parametrize("greek", ["delta", "gamma", "vega", "theta", "rho"])
@pytest.mark.parametrize("name", ["vanilla", "barrier"])
def test_option_greeks(name, greek):
    option, _ = OPTIONS[name]
    assert_same_from_both_curves(
        lambda r, q: float(getattr(option, greek)(VALUE_DT, 100.0, r, q, MODEL))
    )


def test_multi_asset_options():
    basket = EquityBasketOption(EXPIRY_DT, 100.0, CALL, 2)
    rainbow = EquityRainbowOption(
        EXPIRY_DT, EquityRainbowOptionTypes.CALL_ON_MAXIMUM, [100.0], 2
    )
    for option in (basket, rainbow):
        assert_same_from_both_curves(
            lambda r, q: float(
                option.value(VALUE_DT, STOCKS, r, [q, q], VOLS, CORR)
            )
        )


def test_quanto_option():
    option = EquityQuantoVanillaOption(EXPIRY_DT, 100.0, CALL)
    assert_same_from_both_curves(
        lambda r, q: float(option.value(VALUE_DT, 100.0, r, r, q, MODEL, 0.1, 0.2))
    )


def test_binomial_tree():
    tree = EquityBinomialTree()
    assert_same_from_both_curves(
        lambda r, q: tree.value(
            100.0,
            r,
            q,
            0.25,
            100,
            VALUE_DT,
            EquityTreePayoffTypes.VANILLA_OPTION,
            EXPIRY_DT,
            EquityTreePayoffTypes.VANILLA_OPTION,
            EquityTreeExerciseTypes.AMERICAN,
            np.array([-1, 100.0]),
        )[0]
    )


def test_variance_and_volatility_swaps():
    variance = EquityVarianceSwap(VALUE_DT, EXPIRY_DT, 0.04)
    volatility = EquityVolatilitySwap(VALUE_DT, EXPIRY_DT, 0.2)
    assert_same_from_both_curves(lambda r, _: variance.value(VALUE_DT, 0.05, 0.05, r))
    assert_same_from_both_curves(lambda r, _: volatility.value(VALUE_DT, 0.22, 0.22, r))


def test_vanilla_option_against_black_scholes_by_hand():
    df_r, df_q = (c.df(EXPIRY_DT) / c.df(VALUE_DT) for c in curves(CURVE_DT))
    d1 = (np.log(df_q / df_r) + 0.5 * 0.25**2) / 0.25
    expected = 100.0 * (df_q * norm.cdf(d1) - df_r * norm.cdf(d1 - 0.25))
    option, _ = OPTIONS["vanilla"]
    assert option.value(VALUE_DT, 100.0, *curves(CURVE_DT), MODEL) == pytest.approx(
        expected, abs=1e-4
    )


def test_option_valued_on_its_expiry_date():
    option, _ = OPTIONS["vanilla"]
    value = option.value(EXPIRY_DT, 110.0, *curves(CURVE_DT), MODEL)
    assert value == pytest.approx(10.0, abs=1e-6)
