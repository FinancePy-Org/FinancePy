"""Calibration of built-in Black–Karasinski swaption prices."""

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.rates_model_calibration import RatesModelCalibration
from financepy.models.bk_tree import BKTree
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes

VALUE_DT = Date(2, 2, 2021)
CURVE = FlatDiscountCurve(VALUE_DT, 0.03, curve_dc_type=DayCountTypes.ACT_365F)


def instruments(strike):
    return [
        IborSwaption(
            VALUE_DT,
            VALUE_DT.add_years(expiry),
            VALUE_DT.add_years(maturity),
            leg,
            strike,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_365F,
        )
        for expiry, maturity in [(1, 3), (2, 7), (5, 10)]
        for leg in [SwapTypes.PAY, SwapTypes.RECEIVE]
    ]


@pytest.mark.parametrize("a,sigma", [(0.08, 0.22), (0.001, 0.25)])
def test_bk_swaption_price_calibration(a, sigma):
    options = instruments(0.03)
    kwargs = dict(num_time_steps=40)
    model = BKTree(sigma, a, **kwargs)
    quotes = [inst.value(VALUE_DT, CURVE, model) for inst in options]
    fit = RatesModelCalibration(VALUE_DT, CURVE, options, quotes, BKTree, model_kwargs=kwargs)
    np.testing.assert_allclose([fit.params["a"], fit.params["sigma"]], [a, sigma], rtol=1e-7)
    assert fit.model.num_time_steps == 40
    assert fit.check_calibration(verbose=False) < 1e-10


def test_bk_fixed_zero_speed_with_shift():
    options = instruments(0.03)
    kwargs = dict(num_time_steps=40, shift=0.02)
    quotes = [inst.value(VALUE_DT, CURVE, BKTree(0.18, 0.0, **kwargs)) for inst in options]
    fit = RatesModelCalibration(
        VALUE_DT, CURVE, options, quotes, BKTree,
        fixed_params={"a": 0.0}, model_kwargs=kwargs,
    )
    assert fit.model.a == 0.0 and fit.model.shift == 0.02
    assert fit.params["sigma"] == pytest.approx(0.18, rel=1e-8)
    assert fit.check_calibration(verbose=False) < 1e-10


@pytest.mark.parametrize("a,rate,shift,sigma", [
    (0.0, -0.005, 0.03, 0.25),
    (1e-10, 0.04, 0.0, 0.35),
    (0.12, 0.025, 0.0, 0.35),
    (0.03, 1e-9, 0.0, 0.15),
])
def test_bk_tree_reproduces_input_discounts(a, rate, shift, sigma):
    ts = np.arange(0.0, 12.0)
    model = BKTree(sigma, a, num_time_steps=64, shift=shift)
    model.build_tree(6.0, ts, np.exp(-rate*ts))
    expected = np.exp(-rate*model.tree_times)
    np.testing.assert_allclose(model.qq.sum(axis=1), expected, atol=1e-13, rtol=1e-13)
    if a == 0.0 or a < 1e-9:
        assert model.qq.shape[1] == 2*(model.num_time_steps+1)+1


def test_zero_mean_reversion_bond_tree_pricers_use_allocated_grid():
    ts = np.arange(0.0, 8.0)
    model = BKTree(0.2, 0.0, num_time_steps=24)
    model.build_tree(6.0, ts, np.exp(-0.04*ts))
    cpn_times = np.arange(0.0, 7.0)
    cpn_flows = np.zeros_like(cpn_times)
    call, put = model.bond_option(
        2.0, 0.85, 1.0, cpn_times, cpn_flows, ExerciseTypes.EUROPEAN
    )
    assert call > 0.0 and put > 0.0
    assert call-put == pytest.approx(np.exp(-0.04*6)-0.85*np.exp(-0.04*2), abs=1e-13)
    empty = np.array([], dtype=float)
    embedded, straight = model.callable_puttable_bond_tree(
        cpn_times, cpn_flows, empty, empty, empty, empty, 1.0
    )
    np.testing.assert_allclose([embedded, straight], np.exp(-0.04*6), atol=1e-13, rtol=1e-13)
