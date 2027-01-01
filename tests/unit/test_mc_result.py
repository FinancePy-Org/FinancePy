"""Unit tests for MCResult and Monte Carlo uncertainty reporting."""

import math
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.models.black_scholes_mc import value_mc_numba_noanti
from financepy.products.equity.equity_power_option import EquityPowerOption
from financepy.products.fx.fx_power_option import FXPowerOption
from financepy.utils import MCResult
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes


def test_mc_result_normalizes_types_and_validates_std_err():
    res = MCResult(np.float64(10.5), np.float64(0.25))
    assert type(res.value) is float
    assert type(res.std_err) is float
    assert res.value == 10.5
    assert res.std_err == 0.25
    assert str(res) == "10.500000 +/- 0.250000"

    with pytest.raises(FinError):
        MCResult(10.0, -1e-6)

    with pytest.raises(FinError):
        MCResult(10.0, float("nan"))


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_mc_result_confidence_interval(confidence):
    res = MCResult(12.0, 0.5)
    lo, hi = res.confidence_interval(confidence)
    z = norm.ppf(0.5 * (1.0 + confidence))
    assert lo == pytest.approx(12.0 - z * 0.5, rel=1e-7)
    assert hi == pytest.approx(12.0 + z * 0.5, rel=1e-7)
    assert 0.5 * (lo + hi) == pytest.approx(res.value)


@pytest.mark.parametrize("bad_conf", [0.0, -0.5, 1.0, 1.2])
def test_mc_result_confidence_interval_rejects_invalid_level(bad_conf):
    res = MCResult(10.0, 0.1)
    with pytest.raises(FinError):
        res.confidence_interval(bad_conf)


def test_mc_result_from_samples_and_antithetic():
    samples = np.array([1.0, 2.0, 3.0, 4.0])
    res = MCResult.from_samples(samples)
    assert res.value == pytest.approx(2.5)
    assert res.std_err == pytest.approx(np.std(samples, ddof=1) / math.sqrt(4))

    single = MCResult.from_samples([7.25])
    assert single == MCResult(7.25, 0.0)

    with pytest.raises(FinError):
        MCResult.from_samples([])

    p1 = np.array([10.0, 12.0, 8.0, 14.0])
    p2 = np.array([10.0, 8.0, 12.0, 6.0])
    anti = MCResult.from_antithetic_samples(p1, p2)
    assert anti.value == pytest.approx(10.0)
    assert anti.std_err == pytest.approx(0.0)

    with pytest.raises(FinError):
        MCResult.from_antithetic_samples([1.0, 2.0], [1.0])

    with pytest.raises(FinError):
        MCResult.from_antithetic_samples([], [])


@pytest.mark.parametrize(
    "opt_type",
    [OptionTypes.EUROPEAN_CALL.value, OptionTypes.EUROPEAN_PUT.value],
)
def test_value_mc_numba_noanti_reports_empirical_std_err(opt_type):
    results = [
        value_mc_numba_noanti(
            100.0, 1.0, 100.0, 0.05, 0.01, 0.20, opt_type, 2000, 1000 + i, 0
        )
        for i in range(150)
    ]
    values = np.array([v for v, _ in results])
    reported_se = np.mean([e for _, e in results])
    empirical_se = float(np.std(values, ddof=1))

    assert reported_se > 0.0
    assert reported_se == pytest.approx(empirical_se, rel=0.20)

    v_exp, e_exp = value_mc_numba_noanti(
        105.0, 0.0, 100.0, 0.05, 0.01, 0.20, opt_type, 100, 42, 0
    )
    assert e_exp == 0.0
    expected_intrinsic = 5.0 if opt_type == OptionTypes.EUROPEAN_CALL.value else 0.0
    assert v_exp == pytest.approx(expected_intrinsic)


def test_equity_power_option_mc_antithetic_std_err_and_edge_paths():
    value_dt = Date(1, 1, 2026)
    expiry_dt = Date(1, 1, 2027)
    dc = FlatDiscountCurve(value_dt, 0.05)
    div = FlatDiscountCurve(value_dt, 0.02)
    model = BlackScholes(0.20)
    opt = EquityPowerOption(expiry_dt, 100.0, OptionTypes.EUROPEAN_CALL, power=1.0)

    runs = [
        opt.value_mc(value_dt, 100.0, dc, div, model, num_paths=2000, seed=500 + i)
        for i in range(150)
    ]
    empirical_se = float(np.std([r.value for r in runs], ddof=1))
    reported_se = float(np.mean([r.std_err for r in runs]))
    assert reported_se == pytest.approx(empirical_se, rel=0.20)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r1 = opt.value_mc(value_dt, 100.0, dc, div, model, num_paths=1, seed=42)
        r3 = opt.value_mc(value_dt, 100.0, dc, div, model, num_paths=3, seed=42)
        r51 = opt.value_mc(value_dt, 100.0, dc, div, model, num_paths=51, seed=42)

    assert type(r1.value) is float and r1.std_err == 0.0
    assert math.isfinite(r3.std_err) and r3.std_err >= 0.0
    assert math.isfinite(r51.std_err) and r51.std_err >= 0.0

    analytic = opt.value(value_dt, 100.0, dc, div, model)
    mc = opt.value_mc(value_dt, 100.0, dc, div, model, num_paths=50000, seed=4242)
    lo, hi = mc.confidence_interval(0.99)
    assert lo <= analytic <= hi


def test_fx_power_option_mc_antithetic_std_err_and_edge_paths():
    value_dt = Date(1, 1, 2026)
    expiry_dt = Date(1, 1, 2027)
    dom = FlatDiscountCurve(value_dt, 0.04)
    for_c = FlatDiscountCurve(value_dt, 0.02)
    model = BlackScholes(0.15)
    opt = FXPowerOption(expiry_dt, 1.20, OptionTypes.EUROPEAN_CALL, power=1.0)

    runs = [
        opt.value_mc(value_dt, 1.20, dom, for_c, model, num_paths=2000, seed=700 + i)
        for i in range(150)
    ]
    empirical_se = float(np.std([r.value for r in runs], ddof=1))
    reported_se = float(np.mean([r.std_err for r in runs]))
    assert reported_se == pytest.approx(empirical_se, rel=0.20)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r1 = opt.value_mc(value_dt, 1.20, dom, for_c, model, num_paths=1, seed=42)
        r51 = opt.value_mc(value_dt, 1.20, dom, for_c, model, num_paths=51, seed=42)

    assert type(r1.value) is float and r1.std_err == 0.0
    assert math.isfinite(r51.std_err) and r51.std_err >= 0.0
