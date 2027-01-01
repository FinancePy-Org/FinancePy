# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest
from scipy.integrate import quad

from financepy.models.cds_fast_model import cds_fast_value
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_fixed_recovery import CDSFixedRecovery
from financepy.utils.date import Date

CPN = 0.01
SPREAD = 0.012
RECOVERY = 0.40
NOTIONAL = 1_000_000.0
T_EFF = 0.0
T_MAT = 5.0

RATES = [0.02, 0.0001, 0.00005, 0.0, -0.00005, -0.0001, -0.0002, -0.005]

########################################################################################


def exact_ir_dv01(rate):
    """With flat hazard rate h and interest rate r the value depends on r through
    the annuity, the integral of exp(-(r + h) t), whose derivative is known."""

    kappa = 365.0 / 360.0
    hazard_rate = kappa * SPREAD / (1.0 - RECOVERY)

    integral = quad(lambda t: t * np.exp(-(rate + hazard_rate) * t), T_EFF, T_MAT)[0]

    return -0.0001 * NOTIONAL * kappa * (SPREAD - CPN) * integral


########################################################################################


@pytest.mark.parametrize("rate", RATES)
def test_ir_dv01_near_and_below_zero_rates(rate):
    ir_dv01 = cds_fast_value(
        CPN, SPREAD, T_EFF, T_MAT, 0.0, rate, RECOVERY, RECOVERY, NOTIONAL
    )[5]

    assert ir_dv01 == pytest.approx(exact_ir_dv01(rate), rel=1e-6)


def test_fast_approximation_of_a_cds_at_minus_one_basis_point():
    """An array of rates gives the same results as the rates one by one."""

    value_dt = Date(15, 6, 2024)
    cds = CDS(value_dt, Date(20, 6, 2029), CPN, NOTIONAL)

    by_rate = [cds.value_fast_approx(value_dt, rate, SPREAD) for rate in RATES]
    together = cds.value_fast_approx(value_dt, np.array(RATES), SPREAD)

    assert np.all(np.isfinite(by_rate))
    assert np.transpose(by_rate) == pytest.approx(np.array(together), rel=1e-12)


def central_rate_dv01(horizon, decay, cash_flow_rate, bump):
    """Difference two separately integrated cash-flow prices at the same width."""

    def cash_flow_pv(shift):
        annuity = quad(lambda t: np.exp(-(decay + shift) * t), 0.0, horizon)[0]
        return cash_flow_rate * annuity

    return 0.0001 * (cash_flow_pv(bump) - cash_flow_pv(-bump)) / (2 * bump)


def test_fixed_recovery_seller_mixed_rate_dv01():
    """A non-default bump works across signed rates for a fixed-recovery seller."""
    value_dt = Date(11, 2, 2026)
    maturity = Date(20, 6, 2034)
    fixed_recovery = 0.25
    notional = 2 * NOTIONAL
    cds = CDSFixedRecovery(
        value_dt.add_days(1), maturity, CPN, fixed_recovery, notional,
        long_protect=False,
    )
    bump = 0.0002
    rates = np.array([-0.02, -bump, 0.0, 0.02])
    horizon = (maturity - value_dt) / 365.0
    kappa = 365.0 / 360.0
    hazard_rate = kappa * SPREAD / (1.0 - RECOVERY)
    cash_flow_rate = notional * (kappa * CPN - hazard_rate * (1.0 - fixed_recovery))
    expected = [
        central_rate_dv01(horizon, rate + hazard_rate, cash_flow_rate, bump)
        for rate in rates
    ]

    actual = cds.value_fast_approx(
        value_dt, rates, SPREAD, curve_recovery=RECOVERY, bump_size=bump
    )[5]

    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=4e-7)


def test_ir_dv01_converges_at_zero_decay():
    """The central shock converges at zero decay and can land on either boundary."""
    kappa = 365.0 / 360.0
    hazard_rate = kappa * SPREAD / (1.0 - RECOVERY)
    cash_flow_rate = NOTIONAL * kappa * (SPREAD - CPN)
    derivative_limit = -0.0001 * cash_flow_rate * T_MAT**2 / 2.0
    errors = []
    for bump in (0.0004, 0.0002):
        for decay in (0.0, -bump, bump):
            actual = cds_fast_value(
                CPN, SPREAD, T_EFF, T_MAT, 0.0, decay - hazard_rate,
                RECOVERY, RECOVERY, NOTIONAL, bump_size=bump,
            )[5]
            expected = central_rate_dv01(T_MAT, decay, cash_flow_rate, bump)
            assert actual == pytest.approx(expected, rel=2e-10, abs=2e-7)
            if decay == 0.0:
                errors.append(abs(actual - derivative_limit))

    assert errors[1] < 0.3 * errors[0]
