import numpy as np
import pytest

from financepy.market.curves.pwf_discount_curve import PWFDiscountCurve
from financepy.market.curves.pwl_discount_curve import PWLDiscountCurve
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.helpers import times_from_dates


@pytest.mark.parametrize("curve_cls", [PWLDiscountCurve, PWFDiscountCurve])
def test_simple_interest_zero_rates(curve_cls):
    value_dt = Date(1, 1, 2024)
    dts = [value_dt.add_years(1), value_dt.add_years(2), value_dt.add_years(5)]
    rates = [0.03, 0.035, 0.04]
    dc_type = DayCountTypes.ACT_365F
    freq_type = FrequencyTypes.SIMPLE_INTEREST

    curve = curve_cls(value_dt, dts, rates, freq_type, dc_type)

    times = np.array(times_from_dates(value_dt, dts, dc_type))
    expected = 1.0 / (1.0 + np.array(rates) * times)
    dfs = np.array([curve.df(dt) for dt in dts])
    assert dfs == pytest.approx(expected, rel=1e-12)

    zero_rates = [curve.zero_rate(dt, freq_type) for dt in dts]
    assert zero_rates == pytest.approx(rates, rel=1e-10)
