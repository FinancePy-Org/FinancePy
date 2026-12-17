from functools import partial

import pytest
from scipy import optimize

from financepy.market.curves import ibor_single_curve_smoothing_calibrator as market_smoother
from financepy.market.curves.ibor_single_curve import IborSingleCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.products.rates import ibor_single_curve_smoothing_calibrator as rates_smoother
from financepy.products.rates.ibor_swap import IborSwap
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes


def _curve(interp_type, do_build=True):

    value_dt = Date(6, 6, 2018)
    swaps = [
        IborSwap(value_dt, tenor, SwapTypes.PAY, rate, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360)
        for tenor, rate in [("1Y", 0.025), ("2Y", 0.03), ("5Y", 0.02), ("10Y", 0.05)]
    ]
    return IborSingleCurve(value_dt, [], [], swaps, interp_type, do_build=do_build)


@pytest.fixture
def one_evaluation(monkeypatch):
    """Stop the optimiser before it can converge."""
    monkeypatch.setattr(optimize, "least_squares", partial(optimize.least_squares, max_nfev=1))


def test_global_ibor_fit_rejects_unconverged_result(one_evaluation):

    with pytest.raises(FinError, match="Global Ibor curve fit failed"):
        _curve(InterpTypes.PCHIP_LOG_DISCOUNT)


@pytest.mark.parametrize("module", [market_smoother, rates_smoother])
def test_smoothing_calibrator_rejects_unconverged_result(module, one_evaluation):

    calibrator = module.IborSingleCurveSmoothingCalibrator(_curve(InterpTypes.FLAT_FWD_RATES, do_build=False))

    with pytest.raises(FinError, match="Smoothing calibration failed"):
        calibrator.fit(smoothness=1.0)
