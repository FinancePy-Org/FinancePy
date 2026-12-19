import random

import numpy as np

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.models.black_scholes_mc import value_mc_nonumba_nonumpy
from financepy.models.black_scholes_mc_tests import value_mc1, value_mc2
from financepy.models.equity_lsmc import BoundaryFitTypes, equity_lsmc
from financepy.products.equity.equity_basket_option import EquityBasketOption
from financepy.products.equity.equity_digital_option import (
    DigitalOptionTypes,
    EquityDigitalOption,
)
from financepy.products.fx.fx_double_one_touch_option import (
    DoubleBarrierTypes,
    FXDoubleOneTouchOption,
)
from financepy.products.fx.fx_rainbow_option import (
    FXRainbowOptionTypes,
    value_mc_fast,
)
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.utils.date import Date
from financepy.utils.global_types import OptionTypes


def _assert_global_rng_unchanged(fn, fn_alt_seed=None) -> None:
    """Assert that calling fn preserves global numpy/stdlib RNG state and is reproducible."""
    np.random.seed(98765)
    random.seed(98765)
    expected_np = np.random.random(5)
    expected_py = [random.random() for _ in range(5)]

    np.random.seed(98765)
    random.seed(98765)
    res1 = fn()
    actual_np = np.random.random(5)
    actual_py = [random.random() for _ in range(5)]

    np.testing.assert_array_equal(actual_np, expected_np)
    assert actual_py == expected_py

    # Verify reproducibility for the same seed and independence from interleaved calls.
    if fn_alt_seed is not None:
        res_alt = fn_alt_seed()
        assert res_alt != res1

    res2 = fn()
    assert res1 == res2


def test_black_scholes_mc_pure_python_does_not_mutate_global_rng():
    _assert_global_rng_unchanged(
        lambda: value_mc_nonumba_nonumpy(
            100.0, 1.0, 100.0, 0.05, 0.01, 0.2, OptionTypes.EUROPEAN_CALL.value, 200, 42, 0
        ),
        lambda: value_mc_nonumba_nonumpy(
            100.0, 1.0, 100.0, 0.05, 0.01, 0.2, OptionTypes.EUROPEAN_CALL.value, 200, 99, 0
        ),
    )
    _assert_global_rng_unchanged(
        lambda: value_mc1(100.0, 1.0, 100.0, 0.05, 0.01, 0.2, 200, 42),
        lambda: value_mc1(100.0, 1.0, 100.0, 0.05, 0.01, 0.2, 200, 99),
    )
    _assert_global_rng_unchanged(
        lambda: value_mc2(100.0, 1.0, 100.0, 0.05, 0.01, 0.2, 200, 42),
        lambda: value_mc2(100.0, 1.0, 100.0, 0.05, 0.01, 0.2, 200, 99),
    )


def test_equity_lsmc_does_not_mutate_global_rng():
    _assert_global_rng_unchanged(
        lambda: equity_lsmc(
            100.0,
            0.05,
            0.0,
            0.2,
            200,
            10,
            1.0,
            OptionTypes.AMERICAN_PUT.value,
            100.0,
            2,
            BoundaryFitTypes.POLYNOMIAL.value,
            False,
            42,
        ),
        lambda: equity_lsmc(
            100.0,
            0.05,
            0.0,
            0.2,
            200,
            10,
            1.0,
            OptionTypes.AMERICAN_PUT.value,
            100.0,
            2,
            BoundaryFitTypes.POLYNOMIAL.value,
            False,
            99,
        ),
    )


def test_equity_mc_products_do_not_mutate_global_rng():
    value_dt = Date(1, 1, 2025)
    expiry_dt = Date(1, 1, 2026)
    dc = FlatDiscountCurve(value_dt, 0.05)
    div = FlatDiscountCurve(value_dt, 0.01)

    digital = EquityDigitalOption(
        expiry_dt,
        100.0,
        OptionTypes.EUROPEAN_CALL,
        DigitalOptionTypes.CASH_OR_NOTHING,
    )
    _assert_global_rng_unchanged(
        lambda: digital.value_mc(value_dt, 100.0, dc, div, BlackScholes(0.2), 500, 42),
        lambda: digital.value_mc(value_dt, 100.0, dc, div, BlackScholes(0.2), 500, 99),
    )

    basket = EquityBasketOption(expiry_dt, 100.0, OptionTypes.EUROPEAN_CALL, 2)
    _assert_global_rng_unchanged(
        lambda: basket.value_mc(
            value_dt,
            np.array([100.0, 100.0]),
            dc,
            [div, div],
            np.array([0.2, 0.2]),
            np.array([[1.0, 0.5], [0.5, 1.0]]),
            200,
            42,
        ),
        lambda: basket.value_mc(
            value_dt,
            np.array([100.0, 100.0]),
            dc,
            [div, div],
            np.array([0.2, 0.2]),
            np.array([[1.0, 0.5], [0.5, 1.0]]),
            200,
            99,
        ),
    )


def test_fx_mc_products_do_not_mutate_global_rng():
    value_dt = Date(1, 1, 2025)
    expiry_dt = Date(1, 1, 2026)
    dom = FlatDiscountCurve(value_dt, 0.05)
    for_c = FlatDiscountCurve(value_dt, 0.02)
    model = BlackScholes(0.15)

    vanilla = FXVanillaOption(
        expiry_dt, 1.10, "EURUSD", OptionTypes.EUROPEAN_CALL, 1.0, "USD"
    )
    _assert_global_rng_unchanged(
        lambda: vanilla.value_mc(value_dt, 1.10, dom, for_c, model, 500, 42),
        lambda: vanilla.value_mc(value_dt, 1.10, dom, for_c, model, 500, 99),
    )

    dot = FXDoubleOneTouchOption(
        expiry_dt,
        DoubleBarrierTypes.KNOCK_IN,
        0.95,
        1.25,
        1.0,
    )
    _assert_global_rng_unchanged(
        lambda: dot.value_mc_bb_slow(value_dt, 1.10, dom, for_c, model, 12, 200, 42),
        lambda: dot.value_mc_bb_slow(value_dt, 1.10, dom, for_c, model, 12, 200, 99),
    )

    _assert_global_rng_unchanged(
        lambda: value_mc_fast(
            1.0,
            np.array([100.0, 100.0]),
            0.05,
            np.array([0.01, 0.01]),
            np.array([0.2, 0.2]),
            np.array([0.5, 0.5]),
            2,
            FXRainbowOptionTypes.CALL_ON_MAXIMUM,
            np.array([100.0]),
            200,
            42,
        ),
        lambda: value_mc_fast(
            1.0,
            np.array([100.0, 100.0]),
            0.05,
            np.array([0.01, 0.01]),
            np.array([0.2, 0.2]),
            np.array([0.5, 0.5]),
            2,
            FXRainbowOptionTypes.CALL_ON_MAXIMUM,
            np.array([100.0]),
            200,
            99,
        ),
    )
