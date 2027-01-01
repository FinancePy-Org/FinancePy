"""Payer minus receiver must equal the value of the index forward."""

import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_index_option import CDSIndexOption
from financepy.utils.date import Date
from financepy.utils.global_vars import CLEAN, ONE_MILLION
from financepy.utils.helpers import times_from_dates

value_dt = Date(2, 1, 2026)
expiry_dt = Date(20, 12, 2027)
maturity_dt = Date(20, 12, 2032)
index_cpn = 0.01
recovery = 0.4
libor_curve = FlatDiscountCurve(value_dt, 0.03)


def _flat_spread_curve(spread):
    cds_contracts = [CDS(value_dt, value_dt.add_years(y), spread) for y in (1, 3, 5, 7, 10)]
    return CDSCurve(value_dt, cds_contracts, libor_curve, recovery)


index_curve = _flat_spread_curve(0.05)


def _forward_value(strike_cpn):
    # Defaults before expiry, plus the forward CDS on the surviving names,
    # less the strike payment (k - c) * RPV01 on a flat curve at the strike.
    df = libor_curve.df(expiry_dt)
    t_exp = times_from_dates(value_dt, expiry_dt, libor_curve.curve_dc_type)
    fwd_cds = CDS(expiry_dt, maturity_dt, index_cpn)
    fwd_spread = fwd_cds.par_spread(value_dt, index_curve, recovery)
    fwd_rpv01 = fwd_cds.rpv01(value_dt, index_curve)[CLEAN]

    strike_curve = CDSCurve(
        value_dt,
        [CDS(expiry_dt, maturity_dt, strike_cpn)],
        libor_curve,
        recovery,
    )
    strike_rpv01 = fwd_cds.rpv01(value_dt, strike_curve)[CLEAN]
    strike_rpv01 /= strike_curve.survival_prob(t_exp)

    value = df * (1.0 - recovery) * (1.0 - index_curve.survival_prob(t_exp))
    value += (fwd_spread - index_cpn) * fwd_rpv01
    value -= (strike_cpn - index_cpn) * strike_rpv01
    return value * ONE_MILLION


@pytest.mark.parametrize("strike_cpn", [0.02, 0.05, 0.10])
def test_put_call_parity(strike_cpn):
    option = CDSIndexOption(expiry_dt, maturity_dt, index_cpn, strike_cpn)
    forward = _forward_value(strike_cpn)

    # Black fits its strike curve to a CDS that starts on the value date, the forward
    # above uses a CDS that starts at expiry. This leaves a difference of up to 2.3,
    # which is 0.023bp of the notional.
    pay, rec = option.value_adjusted_black(value_dt, index_curve, recovery, libor_curve, 0.3)
    assert pay - rec == pytest.approx(forward, abs=5.0)

    # Anderson uses the same strike curve as the forward, so only rounding is left
    pay, rec, *_ = option.value_anderson(value_dt, [index_curve] * 10, recovery, 0.3)
    assert pay - rec == pytest.approx(forward, abs=1e-6)


def test_anderson_expected_value_does_not_depend_on_strike():
    # The expected portfolio value at expiry depends on the issuer curves only
    issuer_curves = [_flat_spread_curve(spread) for spread in (0.02, 0.05, 0.08)]
    exp_h = []
    for strike_cpn in (0.02, 0.05, 0.10):
        option = CDSIndexOption(expiry_dt, maturity_dt, index_cpn, strike_cpn)
        exp_h.append(option.value_anderson(value_dt, issuer_curves, recovery, 0.3)[4])

    assert exp_h == pytest.approx([exp_h[0]] * 3, rel=1e-12)
