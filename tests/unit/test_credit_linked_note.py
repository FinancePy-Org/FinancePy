##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.credit_linked_note import CORR_BUMP, CreditLinkedNote
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_vars import CLEAN, DIRTY

VALUE_DT = Date(18, 6, 2026)
MATURITY_DT = Date(18, 6, 2031)
RATE = 0.03
CPN = 0.05
NOTIONAL = 1_000_000.0

ISSUER_RECOVERY = 0.40
REF_RECOVERY = 0.25

ONE_BP = 1.0e-4
ONE_PCT = 0.01


def build_curve(spreads, recovery_rate, rate=RATE, value_dt=VALUE_DT):
    """Survival curve from the CDS spreads of the given tenors."""
    libor_curve = FlatDiscountCurve(value_dt, rate)
    contracts = [
        CDS(value_dt, value_dt.add_tenor(tenor), spread)
        for tenor, spread in spreads.items()
    ]
    return CDSCurve(value_dt, contracts, libor_curve, recovery_rate)


def flat_curve(spread, recovery_rate=0.40):
    """Survival curve with one flat hazard rate."""
    return build_curve({"5Y": spread}, recovery_rate)


def hazard_rate(curve):
    return -np.log(curve._qs[-1]) / curve._times[-1]


def make_note(cpn=CPN, **kwargs):
    return CreditLinkedNote(VALUE_DT, MATURITY_DT, cpn, NOTIONAL, **kwargs)


def flat_hazard_value(note, hazard, recovery_rate):
    """Value of the note when the first default has a flat hazard rate and
    pays one recovery rate, from the integrals of exp(-(r + h) t)."""

    x = RATE + hazard
    value = 0.0
    start = 0.0

    for payment_dt, accrual_factor in zip(note.payment_dts, note.accrual_factors):
        end = (payment_dt - VALUE_DT) / 365.0
        value += note.cpn * accrual_factor * np.exp(-x * end)

        if note.pay_accrued_on_default:
            period = end - start
            integral = (1.0 - np.exp(-x * period) * (1.0 + x * period)) / x**2
            value += note.cpn * accrual_factor / period * hazard * np.exp(-x * start) * integral

        start = end

    value += np.exp(-x * end)
    value += recovery_rate * hazard / x * (1.0 - np.exp(-x * end))

    return value * note.notional


ISSUER_CURVE = build_curve({"1Y": 0.0080, "3Y": 0.0100, "5Y": 0.0120}, 0.40)
REF_CURVE = build_curve({"1Y": 0.0150, "3Y": 0.0200, "5Y": 0.0260}, 0.30)
DEFAULT_FREE_CURVE = flat_curve(0.0)

MARKET = (VALUE_DT, ISSUER_CURVE, REF_CURVE, ISSUER_RECOVERY, REF_RECOVERY, 0.30)

########################################################################################


@pytest.mark.parametrize("pay_accrued_on_default", [True, False])
@pytest.mark.parametrize("corr", [-1.0, -0.5, 0.0, 0.7, 1.0])
def test_default_free_reference_is_risky_bond_of_issuer(corr, pay_accrued_on_default):
    note = make_note(pay_accrued_on_default=pay_accrued_on_default)
    issuer_curve = flat_curve(0.0150)

    v = note.value(
        VALUE_DT, issuer_curve, DEFAULT_FREE_CURVE, ISSUER_RECOVERY, REF_RECOVERY, corr
    )

    expected = flat_hazard_value(note, hazard_rate(issuer_curve), ISSUER_RECOVERY)
    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)


########################################################################################


def test_default_free_reference_agrees_with_cds():
    """The recovery payment is the protection leg of a CDS on the issuer, and
    the coupons and principal are paid with the issuer survival probability."""
    note = make_note(pay_accrued_on_default=False)
    issuer_curve = flat_curve(0.0150)
    libor_curve = issuer_curve.libor_curve

    v = note.value(
        VALUE_DT, issuer_curve, DEFAULT_FREE_CURVE, ISSUER_RECOVERY, REF_RECOVERY, 0.30
    )

    # With a recovery rate of zero the protection leg pays the notional at default
    cds = CDS(VALUE_DT, MATURITY_DT, 0.0, NOTIONAL)
    expected = ISSUER_RECOVERY * cds.prot_leg_pv(VALUE_DT, issuer_curve, 0.0)

    for payment_dt, flow in zip(note.payment_dts, note.flows):
        expected += flow * libor_curve.df(payment_dt) * issuer_curve.survival_prob(payment_dt)

    expected += NOTIONAL * libor_curve.df(MATURITY_DT) * issuer_curve.survival_prob(MATURITY_DT)

    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)


########################################################################################


@pytest.mark.parametrize("corr", [-1.0, -0.5, 0.0, 0.7, 1.0])
def test_default_free_issuer_is_risky_bond_on_reference(corr):
    note = make_note()
    ref_curve = flat_curve(0.0250)

    v = note.value(
        VALUE_DT, DEFAULT_FREE_CURVE, ref_curve, ISSUER_RECOVERY, REF_RECOVERY, corr
    )

    expected = flat_hazard_value(note, hazard_rate(ref_curve), REF_RECOVERY)
    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)


########################################################################################


def test_independent_defaults():
    """With zero correlation the first default has the sum of the hazard
    rates and each name is the first with a probability in proportion."""
    note = make_note()
    issuer_curve = flat_curve(0.0150)
    ref_curve = flat_curve(0.0250)

    v = note.value(VALUE_DT, issuer_curve, ref_curve, ISSUER_RECOVERY, REF_RECOVERY, 0.0)

    h_issuer = hazard_rate(issuer_curve)
    h_ref = hazard_rate(ref_curve)
    hazard = h_issuer + h_ref
    recovery_rate = (h_issuer * ISSUER_RECOVERY + h_ref * REF_RECOVERY) / hazard

    expected = flat_hazard_value(note, hazard, recovery_rate)
    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)


########################################################################################


def test_perfect_positive_correlation():
    """With a correlation of one the riskier name always defaults first."""
    note = make_note()
    issuer_curve = flat_curve(0.0150)
    ref_curve = flat_curve(0.0250)

    v = note.value(VALUE_DT, issuer_curve, ref_curve, ISSUER_RECOVERY, REF_RECOVERY, 1.0)

    expected = flat_hazard_value(note, hazard_rate(ref_curve), REF_RECOVERY)
    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)


########################################################################################


def test_perfect_negative_correlation():
    """With a correlation of minus one the two names never survive or default
    together, so their losses add up while q_issuer + q_ref is above one."""
    note = make_note()
    args = (ISSUER_RECOVERY, REF_RECOVERY, -1.0)

    v = note.value(VALUE_DT, ISSUER_CURVE, REF_CURVE, *args)

    v_issuer = note.value(VALUE_DT, ISSUER_CURVE, DEFAULT_FREE_CURVE, *args)
    v_ref = note.value(VALUE_DT, DEFAULT_FREE_CURVE, REF_CURVE, *args)
    v_risk_free = note.value(VALUE_DT, DEFAULT_FREE_CURVE, DEFAULT_FREE_CURVE, *args)

    expected = v_issuer[DIRTY] + v_ref[DIRTY] - v_risk_free[DIRTY]
    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)


########################################################################################


def test_value_increases_with_correlation():
    """With equal recovery rates the value depends only on the time of the
    first default, which a higher correlation delays."""
    note = make_note()
    corrs = np.linspace(-1.0, 1.0, 41)

    values = [
        note.value(VALUE_DT, ISSUER_CURVE, REF_CURVE, 0.40, 0.40, corr)[DIRTY]
        for corr in corrs
    ]

    assert np.all(np.diff(values) > 0.0)


########################################################################################


@pytest.mark.parametrize("corr", [-1.0, -0.5, 0.3, 0.9, 1.0])
def test_value_agrees_with_monte_carlo(corr):
    note = make_note()
    market = (VALUE_DT, ISSUER_CURVE, REF_CURVE, ISSUER_RECOVERY, REF_RECOVERY, corr)

    v = note.value(*market)
    mc = note.value_mc(*market, num_trials=100_000, seed=1967)

    assert mc.std_err < 1.0e-3 * NOTIONAL
    assert abs(mc.value - v[DIRTY]) < 3.0 * mc.std_err


########################################################################################


def test_monte_carlo_equal_curves_at_perfect_correlation():
    """Both names default at the same instant and the note pays the average
    recovery rate."""
    note = make_note()
    curve = flat_curve(0.0250)
    market = (VALUE_DT, curve, curve, ISSUER_RECOVERY, REF_RECOVERY, 1.0)

    v = note.value(*market)
    mc = note.value_mc(*market, num_trials=100_000, seed=1967)

    recovery_rate = 0.5 * (ISSUER_RECOVERY + REF_RECOVERY)
    expected = flat_hazard_value(note, hazard_rate(curve), recovery_rate)

    assert v[DIRTY] == pytest.approx(expected, rel=1e-10)
    assert abs(mc.value - v[DIRTY]) < 3.0 * mc.std_err


########################################################################################


def test_clean_and_dirty_values():
    # Quarterly coupons on the 18th of February, May, August and November
    note = CreditLinkedNote(Date(18, 11, 2025), Date(18, 8, 2031), CPN, NOTIONAL)

    v = note.value(*MARKET)

    # 31 days of coupon have accrued since 18 May 2026
    accrued = CPN * 31.0 / 360.0 * NOTIONAL
    assert note.accrued_interest(VALUE_DT) == pytest.approx(accrued)
    assert v[DIRTY] - v[CLEAN] == pytest.approx(accrued)

    assert note.dirty_price(*MARKET) == pytest.approx(100.0 * v[DIRTY] / NOTIONAL)
    assert note.clean_price(*MARKET) == pytest.approx(100.0 * v[CLEAN] / NOTIONAL)

    # On a coupon date the coupon paid that day is excluded and nothing has accrued
    note = CreditLinkedNote(Date(18, 3, 2026), MATURITY_DT, CPN, NOTIONAL)
    assert note.payment_dts[0] == VALUE_DT

    v = note.value(*MARKET)
    assert v[DIRTY] == v[CLEAN]
    assert v[DIRTY] == make_note().value(*MARKET)[DIRTY]


########################################################################################


@pytest.mark.parametrize("maturity_dt", [MATURITY_DT, Date(18, 8, 2031)])
@pytest.mark.parametrize("freq_type", [FrequencyTypes.ANNUAL, FrequencyTypes.QUARTERLY])
def test_par_coupon_reprices_to_par(maturity_dt, freq_type):
    """On a coupon date and with accrued interest, for two frequencies."""
    terms = (NOTIONAL, freq_type, DayCountTypes.THIRTY_E_360)
    note = CreditLinkedNote(Date(18, 11, 2025), maturity_dt, CPN, *terms)

    par_cpn = note.par_coupon(*MARKET)

    par_note = CreditLinkedNote(Date(18, 11, 2025), maturity_dt, par_cpn, *terms)
    assert par_note.clean_price(*MARKET) == pytest.approx(100.0, abs=1e-10)


########################################################################################


def test_credit_spread():
    note = make_note()

    spread = note.credit_spread(*MARKET)
    assert spread > 0.0

    # A note paying the credit spread over the risk-free par coupon is at par
    free_market = (VALUE_DT, DEFAULT_FREE_CURVE, DEFAULT_FREE_CURVE, 0.0, 0.0, 0.0)
    risk_free_par_cpn = note.par_coupon(*free_market)
    assert note.par_coupon(*MARKET) == pytest.approx(risk_free_par_cpn + spread, abs=1e-14)

    assert note.credit_spread(*free_market) == 0.0

    # With equal recovery rates either name alone gives a lower spread
    args = (0.40, 0.40, 0.30)
    spread = note.credit_spread(VALUE_DT, ISSUER_CURVE, REF_CURVE, *args)
    issuer_only = note.credit_spread(VALUE_DT, ISSUER_CURVE, DEFAULT_FREE_CURVE, *args)
    ref_only = note.credit_spread(VALUE_DT, DEFAULT_FREE_CURVE, REF_CURVE, *args)
    assert spread > max(issuer_only, ref_only)


########################################################################################


def check_bump_measure(note, measure, market_up, market_down, rel):
    """A bump measure is the change in value for the bumped market, which is
    built here from new curves. It differs from the central difference at
    second order in the bump."""
    v0 = note.value(*MARKET)[DIRTY]
    v_up = note.value(*market_up)[DIRTY]
    v_down = note.value(*market_down)[DIRTY]

    assert measure == pytest.approx(v_up - v0, rel=1e-10)
    assert measure == pytest.approx(0.5 * (v_up - v_down), rel=rel)


########################################################################################


def test_ir_dv01():
    note = make_note()

    def market(bump):
        issuer_curve = build_curve({"1Y": 0.0080, "3Y": 0.0100, "5Y": 0.0120}, 0.40, RATE + bump)
        ref_curve = build_curve({"1Y": 0.0150, "3Y": 0.0200, "5Y": 0.0260}, 0.30, RATE + bump)
        return (VALUE_DT, issuer_curve, ref_curve) + MARKET[3:]

    ir_dv01 = note.ir_dv01(*MARKET)

    check_bump_measure(note, ir_dv01, market(ONE_BP), market(-ONE_BP), rel=1e-3)
    assert ir_dv01 < 0.0


########################################################################################


def test_issuer_and_ref_cs01():
    note = make_note()

    def issuer_market(bump):
        spreads = {"1Y": 0.0080 + bump, "3Y": 0.0100 + bump, "5Y": 0.0120 + bump}
        return (VALUE_DT, build_curve(spreads, 0.40), REF_CURVE) + MARKET[3:]

    def ref_market(bump):
        spreads = {"1Y": 0.0150 + bump, "3Y": 0.0200 + bump, "5Y": 0.0260 + bump}
        return (VALUE_DT, ISSUER_CURVE, build_curve(spreads, 0.30)) + MARKET[3:]

    issuer_cs01 = note.issuer_cs01(*MARKET)
    ref_cs01 = note.ref_cs01(*MARKET)

    check_bump_measure(note, issuer_cs01, issuer_market(ONE_BP), issuer_market(-ONE_BP), rel=1e-3)
    check_bump_measure(note, ref_cs01, ref_market(ONE_BP), ref_market(-ONE_BP), rel=1e-3)
    assert issuer_cs01 < 0.0 and ref_cs01 < 0.0


########################################################################################


def test_issuer_and_ref_recovery_dv01():
    note = make_note()

    def issuer_market(bump):
        issuer_curve = build_curve({"1Y": 0.0080, "3Y": 0.0100, "5Y": 0.0120}, 0.40 + bump)
        return (VALUE_DT, issuer_curve, REF_CURVE, ISSUER_RECOVERY + bump, REF_RECOVERY, 0.30)

    def ref_market(bump):
        ref_curve = build_curve({"1Y": 0.0150, "3Y": 0.0200, "5Y": 0.0260}, 0.30 + bump)
        return (VALUE_DT, ISSUER_CURVE, ref_curve, ISSUER_RECOVERY, REF_RECOVERY + bump, 0.30)

    issuer_dv01 = note.issuer_recovery_dv01(*MARKET)
    ref_dv01 = note.ref_recovery_dv01(*MARKET)

    # The hazard rate goes as spread / (1 - recovery), so a bump of 1% is not small
    check_bump_measure(note, issuer_dv01, issuer_market(ONE_PCT), issuer_market(-ONE_PCT), rel=0.05)
    check_bump_measure(note, ref_dv01, ref_market(ONE_PCT), ref_market(-ONE_PCT), rel=0.05)


########################################################################################


def test_corr_sensitivity():
    note = make_note()

    def value(corr):
        return note.value(*MARKET[:5], corr)[DIRTY]

    for corr in [-0.5, 0.0, 0.3, 0.9]:
        expected = (value(corr + 1.0e-5) - value(corr - 1.0e-5)) / 2.0e-5
        sensitivity = note.corr_sensitivity(*MARKET[:5], corr)
        assert sensitivity == pytest.approx(expected, rel=1e-6)

    # At the ends of the range the difference is one-sided
    expected = (value(1.0) - value(1.0 - CORR_BUMP)) / CORR_BUMP
    assert note.corr_sensitivity(*MARKET[:5], 1.0) == pytest.approx(expected)

    expected = (value(-1.0 + CORR_BUMP) - value(-1.0)) / CORR_BUMP
    assert note.corr_sensitivity(*MARKET[:5], -1.0) == pytest.approx(expected)


########################################################################################


def test_invalid_note():
    with pytest.raises(FinError):
        CreditLinkedNote(MATURITY_DT, VALUE_DT, CPN)

    with pytest.raises(FinError):
        CreditLinkedNote(VALUE_DT, MATURITY_DT, CPN, notional=0.0)


########################################################################################


def test_invalid_valuation_inputs():
    note = make_note()

    for recovery_rates in [(-0.01, 0.3), (1.01, 0.3), (0.4, -0.01), (0.4, 1.01)]:
        with pytest.raises(FinError):
            note.value(VALUE_DT, ISSUER_CURVE, REF_CURVE, *recovery_rates, 0.3)

    for corr in [-1.01, 1.01, np.nan]:
        with pytest.raises(FinError):
            note.value(*MARKET[:5], corr)

    with pytest.raises(FinError):
        note.value_mc(*MARKET, num_trials=1, seed=1)

    # A recovery rate can not be bumped above one
    with pytest.raises(FinError):
        note.issuer_recovery_dv01(VALUE_DT, ISSUER_CURVE, REF_CURVE, 0.995, REF_RECOVERY, 0.3)

    with pytest.raises(FinError):
        note.ref_recovery_dv01(VALUE_DT, ISSUER_CURVE, REF_CURVE, ISSUER_RECOVERY, 0.995, 0.3)


########################################################################################


def test_invalid_valuation_date():
    # The curves must start on the valuation date
    later_dt = VALUE_DT.add_days(30)
    with pytest.raises(FinError):
        make_note().value(later_dt, *MARKET[1:])

    # The note has not been issued
    future_note = CreditLinkedNote(VALUE_DT.add_days(30), MATURITY_DT, CPN)
    with pytest.raises(FinError):
        future_note.value(*MARKET)

    # The note has matured
    old_note = CreditLinkedNote(Date(18, 6, 2021), VALUE_DT, CPN)
    with pytest.raises(FinError):
        old_note.value(*MARKET)
