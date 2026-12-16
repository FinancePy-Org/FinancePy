"""The strike legs of the CDS index option pricers use the option's conventions."""

from math import log, sqrt

import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_index_option import CDSIndexOption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_vars import CLEAN, ONE_MILLION
from financepy.utils.helpers import times_from_dates
from financepy.utils.math import normcdf

value_dt = Date(2, 1, 2026)
expiry_dt = Date(20, 12, 2026)
maturity_dt = Date(20, 12, 2030)
index_cpn = 0.01
strike_cpn = 0.016
recovery = 0.4
sigma = 0.3
libor_curve = FlatDiscountCurve(value_dt, 0.03)

CONVENTIONS = [
    (FrequencyTypes.SEMI_ANNUAL, DayCountTypes.ACT_365F),
    (FrequencyTypes.QUARTERLY, DayCountTypes.ACT_365F),
    (FrequencyTypes.ANNUAL, DayCountTypes.THIRTY_360_BOND),
]


def _cds(step_in_dt, cpn, freq_type, dc_type):
    return CDS(step_in_dt, maturity_dt, cpn, 1.0, True, freq_type, dc_type)


@pytest.mark.parametrize("freq_type, dc_type", CONVENTIONS)
def test_anderson_strike_value_uses_option_conventions(freq_type, dc_type):

    option = CDSIndexOption(
        expiry_dt, maturity_dt, index_cpn, strike_cpn, ONE_MILLION, True, freq_type, dc_type
    )
    issuer_curve = CDSCurve(
        value_dt, [_cds(value_dt, 0.012, freq_type, dc_type)], libor_curve, recovery
    )
    strike_value = option.value_anderson(value_dt, [issuer_curve] * 5, recovery, sigma)[2]

    # The strike leg is the index contract at the strike spread on its own flat curve
    strike_cds = _cds(expiry_dt, strike_cpn, freq_type, dc_type)
    strike_curve = CDSCurve(value_dt, [strike_cds], libor_curve, recovery)
    t_exp = times_from_dates(value_dt, expiry_dt, libor_curve.curve_dc_type)
    expected = (strike_cpn - index_cpn) * strike_cds.rpv01(value_dt, strike_curve)[CLEAN]
    expected /= issuer_curve.df(t_exp) * strike_curve.survival_prob(t_exp)

    assert strike_value == pytest.approx(expected * 10000.0, rel=1e-10)


@pytest.mark.parametrize("freq_type, dc_type", CONVENTIONS)
def test_adjusted_black_strike_rpv01_uses_option_conventions(freq_type, dc_type):

    option = CDSIndexOption(
        expiry_dt, maturity_dt, index_cpn, strike_cpn, ONE_MILLION, True, freq_type, dc_type
    )

    # When the index trades flat at the strike, the strike and index RPV01s agree
    # and the adjusted strike is c + (k - c) / Q(expiry)
    index_curve = CDSCurve(
        value_dt, [_cds(value_dt, strike_cpn, freq_type, dc_type)], libor_curve, recovery
    )
    v_pay, v_rec = option.value_adjusted_black(
        value_dt, index_curve, recovery, libor_curve, sigma
    )

    t_exp = times_from_dates(value_dt, expiry_dt, libor_curve.curve_dc_type)
    q = index_curve.survival_prob(t_exp)
    rpv01 = option.cds_contract.rpv01(value_dt, index_curve)[CLEAN]
    s = option.cds_contract.par_spread(value_dt, index_curve, recovery)
    fwd = s + libor_curve.df(expiry_dt) * (1.0 - q) * (1.0 - recovery) / rpv01
    strike = index_cpn + (strike_cpn - index_cpn) / q
    d1 = (log(fwd / strike) + 0.5 * sigma * sigma * t_exp) / (sigma * sqrt(t_exp))
    d2 = d1 - sigma * sqrt(t_exp)

    assert v_pay == pytest.approx(
        (fwd * normcdf(d1) - strike * normcdf(d2)) * rpv01 * ONE_MILLION, rel=1e-10
    )
    assert v_rec == pytest.approx(
        (strike * normcdf(-d2) - fwd * normcdf(-d1)) * rpv01 * ONE_MILLION, rel=1e-10
    )
