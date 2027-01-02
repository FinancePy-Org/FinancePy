import random
import subprocess
import sys

import numba
import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models import cir_montecarlo
from financepy.models import vasicek_mc
from financepy.models.black_scholes import BlackScholes
from financepy.models.black_scholes_mc import value_mc_nonumba_nonumpy
from financepy.models.black_scholes_mc_tests import value_mc1, value_mc2
from financepy.models.cev import CEV
from financepy.models.equity_lsmc import BoundaryFitTypes, equity_lsmc
from financepy.models.gbm_process_simulator import get_assets_paths_times
from financepy.models.heston import Heston
from financepy.models.lmm_mc import lmm_simulate_fwds_1f
from financepy.models.lmm_mc import lmm_simulate_fwds_mf
from financepy.models.lmm_mc import lmm_simulate_fwds_nf
from financepy.models.parallel_rng import PARALLEL_BLOCK_SIZE
from financepy.models.process_simulator import CIRNumericalSchemeTypes
from financepy.models.process_simulator import HestonNumericalSchemeTypes
from financepy.models.process_simulator import ProcessSimulator, ProcessTypes
from financepy.models.process_simulator import VasicekNumericalSchemeTypes
from financepy.products.commodity.commodity_swing_option import CommoditySwingOption
from financepy.products.equity.equity_asian_option import EquityAsianOption
from financepy.products.equity.equity_autocallable import EquityAutocallable
from financepy.products.equity.equity_barrier_option import EquityBarrierOption
from financepy.products.equity.equity_basket_option import EquityBasketOption
from financepy.products.equity.equity_chooser_option import EquityChooserOption
from financepy.products.equity.equity_cliquet_option import EquityCliquetOption
from financepy.products.equity.equity_digital_option import (
    DigitalOptionTypes,
    EquityDigitalOption,
)
from financepy.products.equity.equity_gap_option import EquityGapOption
from financepy.products.equity.equity_one_touch_option import EquityOneTouchOption
from financepy.products.equity.equity_power_option import EquityPowerOption
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.products.fx.fx_digital_option import FXDigitalOption
from financepy.products.fx.fx_double_one_touch_option import (
    DoubleBarrierTypes,
    FXDoubleOneTouchOption,
)
from financepy.products.fx.fx_power_option import FXPowerOption
from financepy.products.fx.fx_rainbow_option import (
    FXRainbowOptionTypes,
    value_mc_fast,
)
from financepy.products.fx.fx_vanilla_option import FXVanillaOption
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import BarrierTypes, OptionTypes, TouchOptionTypes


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


########################################################################################

VALUE_DT = Date(1, 1, 2025)
MID_DT = Date(1, 7, 2025)
EXPIRY_DT = Date(1, 1, 2026)

CALL = OptionTypes.EUROPEAN_CALL
MARKET = (
    VALUE_DT,
    100.0,
    FlatDiscountCurve(VALUE_DT, 0.05),
    FlatDiscountCurve(VALUE_DT, 0.01),
    BlackScholes(0.2),
)

VANILLA = EquityVanillaOption(EXPIRY_DT, 100.0, CALL)
ASIAN = EquityAsianOption(MID_DT, EXPIRY_DT, 100.0, CALL, 12)
BARRIER = EquityBarrierOption(EXPIRY_DT, 100.0, BarrierTypes.DOWN_AND_OUT_CALL, 90.0)
ONE_TOUCH = EquityOneTouchOption(EXPIRY_DT, TouchOptionTypes.DOWN_AND_IN_CASH_AT_HIT, 90.0)
DOUBLE_ONE_TOUCH = FXDoubleOneTouchOption(EXPIRY_DT, DoubleBarrierTypes.KNOCK_IN, 80.0, 120.0)

HESTON = Heston(0.04, 2.0, 0.05, 0.3, -0.7)
HESTON_PARAMS = (100.0, 0.04, 0.04, 2.0, 0.05, 0.3, -0.7, HestonNumericalSchemeTypes.QUADEXP)
VASICEK_PARAMS = (0.05, 0.5, 0.05, 0.01, VasicekNumericalSchemeTypes.NORMAL)
CIR_PARAMS = (0.05, 0.5, 0.05, 0.1, CIRNumericalSchemeTypes.EULER)
CIR_EXACT = CIRNumericalSchemeTypes.EXACT.value

FWDS = np.full(5, 0.05)
VOLS = np.array([0.0, 0.2, 0.2, 0.2, 0.2])
TAUS = np.ones(5)
CORR = np.array([[1.0, 0.5], [0.5, 1.0]])
ONES = np.ones(2)


def _process_paths(process_type, params, seed):
    return ProcessSimulator().get_process(process_type, 1.0, params, 12, 100, seed)


# These draw their random numbers in compiled code, from Numba's own random state.
COMPILED_PRICERS = {
    "vanilla": lambda seed: VANILLA.value_mc(*MARKET, 200, seed),
    "vanilla_numpy_only": lambda seed: VANILLA.value_mc_numpy_only(*MARKET, 200, seed),
    "vanilla_numpy_numba": lambda seed: VANILLA.value_mc_numpy_numba(*MARKET, 200, seed),
    "vanilla_numba_parallel": lambda seed: VANILLA.value_mc_numba_parallel(*MARKET, 200, seed),
    "asian": lambda seed: ASIAN.value_mc(*MARKET, 200, seed),
    "asian_fast": lambda seed: ASIAN.value_mc_fast(*MARKET, 200, seed),
    "asian_fast_cv": lambda seed: ASIAN.value_mc_fast_cv(*MARKET, 200, seed),
    "barrier": lambda seed: BARRIER.value_mc(*MARKET, 12, 200, seed),
    "one_touch": lambda seed: ONE_TOUCH.value_mc(*MARKET, 200, 12, seed),
    "double_one_touch": lambda seed: DOUBLE_ONE_TOUCH.value_mc(*MARKET, 12, 5000, seed),
    "gbm_assets": lambda seed: get_assets_paths_times(
        2, 100, 12, 1.0, 0.03 * ONES, 100.0 * ONES, 0.2 * ONES, CORR, seed)[1].sum(),
    "heston": lambda seed: HESTON.value_mc(
        100.0, 1.0, 100.0, CALL.value, 0.05, 0.01, 200, 12, seed),
    "heston_process": lambda seed: _process_paths(
        ProcessTypes.HESTON_PROCESS, HESTON_PARAMS, seed).sum(),
    "vasicek_process": lambda seed: _process_paths(
        ProcessTypes.VASICEK_PROCESS, VASICEK_PARAMS, seed).sum(),
    "cir_process": lambda seed: _process_paths(
        ProcessTypes.CIR_PROCESS, CIR_PARAMS, seed).sum(),
    "vasicek_path": lambda seed: vasicek_mc.rate_path_mc(
        0.05, 0.1, 0.05, 0.05, 1.0, 0.1, seed).sum(),
    "vasicek_zero": lambda seed: vasicek_mc.zero_price_mc(
        0.05, 0.1, 0.05, 0.05, 1.0, 0.1, 100, seed),
    "cir_path": lambda seed: cir_montecarlo.rate_path_mc(
        0.03, 0.5, 0.04, 0.1, 1.0, 0.1, seed, CIR_EXACT).sum(),
    "cir_zero": lambda seed: cir_montecarlo.zero_price_mc(
        0.03, 0.5, 0.04, 0.1, 1.0, 0.1, 100, seed, CIR_EXACT),
    # The LMM functions never write the entries of forwards that have fixed, so leave them out.
    "lmm_1f": lambda seed: lmm_simulate_fwds_1f(
        5, 100, 0, FWDS, VOLS, TAUS, 0, seed)[:, 1, 1:].sum(),
    "lmm_mf": lambda seed: lmm_simulate_fwds_mf(
        5, 1, 100, 0, FWDS, VOLS.reshape(1, 5), TAUS, 0, seed)[:, 1, 1:].sum(),
    "lmm_nf": lambda seed: lmm_simulate_fwds_nf(
        5, 100, FWDS, VOLS, np.eye(5), TAUS, seed)[:, 1, 1:].sum(),
}

AUTOCALLABLE = EquityAutocallable(VALUE_DT, EXPIRY_DT, FrequencyTypes.QUARTERLY, 0.08)
CHOOSER = EquityChooserOption(MID_DT, EXPIRY_DT, EXPIRY_DT, 100.0, 100.0)
CLIQUET = EquityCliquetOption(VALUE_DT, EXPIRY_DT, CALL, FrequencyTypes.QUARTERLY)
GAP = EquityGapOption(EXPIRY_DT, 100.0, 95.0, CALL)
POWER = EquityPowerOption(EXPIRY_DT, 100.0, CALL, 1.1)
FX_POWER = FXPowerOption(EXPIRY_DT, 100.0, CALL, 1.1)
FX_DIGITAL = FXDigitalOption(EXPIRY_DT, 100.0, "EURUSD", OptionTypes.DIGITAL_CALL, 1.0, "USD")
SWING = CommoditySwingOption([MID_DT, EXPIRY_DT], 100.0, CALL, 1)

# These draw their random numbers in ordinary Python, from a local generator.
PYTHON_PRICERS = {
    "asian_sobol": lambda seed: ASIAN.value_mc_sobol(*MARKET, 256, seed),
    "autocallable": lambda seed: AUTOCALLABLE.value_mc(*MARKET, 200, seed),
    "cev": lambda seed: CEV(2.0, 0.5).value_mc(
        100.0, 1.0, 100.0, CALL.value, 0.05, 0.01, 200, 12, seed),
    "chooser": lambda seed: CHOOSER.value_mc(*MARKET, 200, seed),
    "cliquet": lambda seed: CLIQUET.value_mc(*MARKET, 200, seed),
    "gap": lambda seed: GAP.value_mc(*MARKET, 200, seed),
    "power": lambda seed: POWER.value_mc(*MARKET, 200, seed),
    "fx_power": lambda seed: FX_POWER.value_mc(*MARKET, 200, seed),
    "fx_digital": lambda seed: FX_DIGITAL.value_mc(*MARKET, 200, seed),
    "swing": lambda seed: SWING.value(*MARKET, num_paths=200, seed=seed),
}

PRICERS = {**COMPILED_PRICERS, **PYTHON_PRICERS}


@pytest.mark.parametrize("name", PRICERS)
def test_mc_pricer_does_not_mutate_global_rng(name):
    price = PRICERS[name]
    _assert_global_rng_unchanged(lambda: price(42), lambda: price(99))


def test_order_of_mc_pricers_does_not_change_their_values():
    names = list(PRICERS)

    forward = {}
    for name in names:
        forward[name] = PRICERS[name](42)

    backward = {}
    for name in reversed(names):
        backward[name] = PRICERS[name](42)

    assert backward == forward


def test_importing_financepy_does_not_mutate_global_rng():
    # A new process, because the modules are already imported in this one.
    script = """
import importlib
import pkgutil
import random

import numpy as np

np.random.seed(98765)
random.seed(98765)

import financepy

for module in pkgutil.walk_packages(financepy.__path__, "financepy."):
    try:
        importlib.import_module(module.name)
    except ImportError:
        pass  # bond_fitted_yield_curve and solver_cg cannot be imported

expected_np = np.random.RandomState(98765).random_sample(5)
np.testing.assert_array_equal(np.random.random_sample(5), expected_np)
assert random.random() == random.Random(98765).random()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_value_mc_numba_parallel_reproducible_across_calls_and_threads():
    orig_threads = numba.get_num_threads()
    thread_counts = sorted({1, min(2, orig_threads), orig_threads})
    num_paths = 2 * PARALLEL_BLOCK_SIZE + 123
    try:
        results = []
        for n_threads in thread_counts:
            numba.set_num_threads(n_threads)
            res1 = VANILLA.value_mc_numba_parallel(*MARKET, num_paths, 42)
            res2 = VANILLA.value_mc_numba_parallel(*MARKET, num_paths, 42)
            assert res1.value == res2.value
            assert res1.std_err == res2.std_err
            results.append(res1)

        alt = VANILLA.value_mc_numba_parallel(*MARKET, num_paths, 99)
    finally:
        numba.set_num_threads(orig_threads)

    assert alt.value != results[0].value
    for res in results[1:]:
        assert res.value == pytest.approx(results[0].value, rel=1e-12, abs=0.0)
        assert res.std_err == pytest.approx(results[0].std_err, rel=1e-12, abs=0.0)
