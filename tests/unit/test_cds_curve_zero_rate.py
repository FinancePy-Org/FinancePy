import numpy as np

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes

########################################################################################


def _curve():
    value_dt = Date(20, 12, 2018)
    libor_curve = FlatDiscountCurve(value_dt, 0.05)
    cds_contracts = [CDS(value_dt, value_dt.add_years(i), 0.02) for i in (1, 3, 5)]
    return CDSCurve(value_dt, cds_contracts, libor_curve, 0.40)


########################################################################################


def test_cds_curve_zero_rate_continuous():
    curve = _curve()
    t = 3.0
    dfq = curve.df(t) * curve.survival_prob(t)

    expected = -np.log(dfq) / t
    assert abs(curve.zero_rate(t) - expected) < 1e-12
    assert abs(curve.zero_rate(t, FrequencyTypes.CONTINUOUS) - expected) < 1e-12


########################################################################################


def test_cds_curve_zero_rate_discrete_and_simple():
    curve = _curve()
    t = 3.0
    dfq = curve.df(t) * curve.survival_prob(t)

    annual = dfq ** (-1.0 / t) - 1.0
    assert abs(curve.zero_rate(t, FrequencyTypes.ANNUAL) - annual) < 1e-12

    simple = (1.0 / dfq - 1.0) / t
    assert abs(curve.zero_rate(t, FrequencyTypes.SIMPLE_INTEREST) - simple) < 1e-12
