# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest

from financepy.utils.date import Date
from financepy.models.gauss_copula_onefactor import gauss_approx_tranche_loss
from financepy.products.credit.cds_tranche import CDSTranche
from financepy.products.credit.cds_index_portfolio import CDSIndexPortfolio
from financepy.products.credit.cds_tranche import DefaultLossDbnAlgoTypes

from .helpers import (
    build_ibor_curve,
    load_hetero_spread_curves,
    load_homogeneous_cds_curves,
)

trade_dt = Date(1, 3, 2007)
step_in_dt = trade_dt.add_days(1)
value_dt = trade_dt.add_days(1)

libor_curve = build_ibor_curve(trade_dt)

tranche_maturity = Date(20, 12, 2011)
tranche1 = CDSTranche(value_dt, tranche_maturity, 0.00, 0.03)
tranche2 = CDSTranche(value_dt, tranche_maturity, 0.03, 0.06)
tranche3 = CDSTranche(value_dt, tranche_maturity, 0.06, 0.09)
tranche4 = CDSTranche(value_dt, tranche_maturity, 0.09, 0.12)
tranche5 = CDSTranche(value_dt, tranche_maturity, 0.12, 0.22)
tranche6 = CDSTranche(value_dt, tranche_maturity, 0.22, 0.60)
tranche7 = CDSTranche(value_dt, tranche_maturity, 0.00, 0.60)
tranches = [
    tranche1,
    tranche2,
    tranche3,
    tranche4,
    tranche5,
    tranche6,
    tranche7,
]

corr1 = 0.30
corr2 = 0.35
upfront = 0.0
spd = 0.0

cds_index = CDSIndexPortfolio()

########################################################################################


def test_homogeneous():

    num_credits = 125
    spd_3yr = 0.0012
    spd_5yr = 0.0025
    spd_7yr = 0.0034
    spd_10yr = 0.0046
    num_points = 40

    issuer_curves = load_homogeneous_cds_curves(value_dt, libor_curve, spd_3yr, spd_5yr, spd_7yr, spd_10yr, num_credits)

    intrinsic_spd = cds_index.intrinsic_spread(value_dt, step_in_dt, tranche_maturity, issuer_curves) * 10000.0

    assert round(intrinsic_spd, 3) == 23.978

    method = DefaultLossDbnAlgoTypes.RECURSION
    v = tranche1.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 3) == 582.7

    method = DefaultLossDbnAlgoTypes.ADJUSTED_BINOMIAL
    v = tranche3.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 3) == 29.935

    method = DefaultLossDbnAlgoTypes.GAUSSIAN
    v = tranche5.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 3) == 4.572

    method = DefaultLossDbnAlgoTypes.LHP
    v = tranche7.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 2) == 39.96


########################################################################################


def test_heterogeneous():

    num_points = 200

    issuer_curves = load_hetero_spread_curves(value_dt, libor_curve)

    intrinsic_spd = cds_index.intrinsic_spread(value_dt, step_in_dt, tranche_maturity, issuer_curves) * 10000.0

    assert round(intrinsic_spd, 4) == 34.3331

    method = DefaultLossDbnAlgoTypes.RECURSION
    v = tranche1.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 3) == 868.747

    method = DefaultLossDbnAlgoTypes.ADJUSTED_BINOMIAL
    v = tranche2.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 2) == 173.33

    method = DefaultLossDbnAlgoTypes.GAUSSIAN
    v = tranche4.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 4) == 16.1383

    method = DefaultLossDbnAlgoTypes.LHP
    v = tranche6.value_bc(value_dt, issuer_curves, upfront, spd, corr1, corr2, num_points, method)
    assert round(v[3] * 10000, 3) == 0.337


########################################################################################


def test_gaussian_fit_zero_variance_tranche_loss():

    # With no variance the conditional loss mu is certain, so the tranche
    # loses max(mu - k1, 0) - max(mu - k2, 0), the limit of the formula
    k1, k2, mu = 0.03, 0.07, 0.10
    assert gauss_approx_tranche_loss(k1, k2, mu, 0.0) == pytest.approx(k2 - k1)
    assert gauss_approx_tranche_loss(k1, k2, mu, 0.0) == pytest.approx(
        gauss_approx_tranche_loss(k1, k2, mu, 2e-6)
    )
    assert gauss_approx_tranche_loss(k1, k2, 0.05, 0.0) == pytest.approx(0.02)
    assert gauss_approx_tranche_loss(k1, k2, 0.01, 0.0) == 0.0


def test_gaussian_fit_senior_tranche_high_base_correlation():

    # At high correlation the conditional loss variance vanishes for low
    # factor values. The Gaussian fit of a senior tranche priced off a base
    # correlation skew must then stay close to the full recursion
    num_points = 100
    issuer_curves = load_homogeneous_cds_curves(value_dt, libor_curve, 0.0150, 0.0250, 0.0300, 0.0350, 125)

    method = DefaultLossDbnAlgoTypes.RECURSION
    v_exact = tranche5.value_bc(value_dt, issuer_curves, upfront, spd, 0.80, 0.90, num_points, method)

    method = DefaultLossDbnAlgoTypes.GAUSSIAN
    v_gauss = tranche5.value_bc(value_dt, issuer_curves, upfront, spd, 0.80, 0.90, num_points, method)

    assert v_gauss[3] == pytest.approx(v_exact[3], rel=0.01)


########################################################################################


@pytest.mark.parametrize("k1, k2, corr_k2", [(0.0, 0.03, 0.35), (0.03, 0.06, 0.35), (0.0, 1.0, None)])
@pytest.mark.parametrize("seasoned_dt", [Date(20, 3, 2007), Date(21, 3, 2007), Date(1, 7, 2010)])
def test_value_after_coupon_payment(k1, k2, corr_k2, seasoned_dt):

    libor = build_ibor_curve(seasoned_dt.add_days(-1))
    issuer_curves = load_homogeneous_cds_curves(seasoned_dt, libor, 0.0012, 0.0025, 0.0034, 0.0046, 20)

    # A tranche issued on the valuation date has the same coupons left to pay
    seasoned = CDSTranche(value_dt, tranche_maturity, k1, k2)
    new = CDSTranche(seasoned_dt, tranche_maturity, k1, k2)
    assert seasoned.cds_contract.payment_dts[0] <= seasoned_dt

    v = seasoned.value_bc(seasoned_dt, issuer_curves, 0.0, 0.01, corr1, corr_k2)
    v_new = new.value_bc(seasoned_dt, issuer_curves, 0.0, 0.01, corr1, corr_k2)

    assert v == pytest.approx(v_new, rel=1e-9)
