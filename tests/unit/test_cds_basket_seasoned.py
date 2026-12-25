"""CDS baskets valued after some of their coupons have been paid."""

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_basket import CDSBasket
from financepy.utils.date import Date
from financepy.utils.day_count import DayCount
from financepy.utils.global_vars import CLEAN, DIRTY

step_in_dt = Date(20, 12, 2024)
value_dt = Date(2, 1, 2026)  # Four quarterly coupons were paid in 2025
maturity_dt = Date(20, 12, 2029)
recovery = 0.4
libor_curve = FlatDiscountCurve(value_dt, 0.03)


def _issuer_curve(spread):
    return CDSCurve(value_dt, [CDS(value_dt, maturity_dt, spread)], libor_curve, recovery)


########################################################################################


def test_paid_coupons_are_not_in_the_premium_leg():

    basket = CDSBasket(step_in_dt, maturity_dt, 1, 1)
    contract = basket.cds_contract
    day_count = DayCount(basket.accrual_dc_type)

    # One path without a default and one that defaults in the current period
    tau = 0.02
    default_times = np.array([[100.0, tau]])
    pv01, protection = basket.value_legs_mc(value_dt, default_times, [_issuer_curve(0.01)])

    coupon_dts = [dt for dt in contract.payment_dts if dt > value_dt]
    previous_dt = max(dt for dt in contract.payment_dts if dt <= value_dt)
    assert len(coupon_dts) == len(contract.payment_dts) - 4

    no_default = sum(
        day_count.year_frac(start_dt, end_dt)[0] * libor_curve.df(end_dt)
        for start_dt, end_dt in zip([previous_dt] + coupon_dts[:-1], coupon_dts)
    )
    accrued = (value_dt - previous_dt + tau * 365.0) / 360.0
    default = accrued * libor_curve.df_t(tau)

    assert pv01 == pytest.approx(0.5 * (no_default + default))
    assert protection == pytest.approx(0.5 * (1.0 - recovery) * libor_curve.df_t(tau))


########################################################################################


@pytest.mark.parametrize("copula", ["gaussian", "student_t"])
@pytest.mark.parametrize("n_to_default", [1, 2])
def test_monte_carlo_matches_one_factor_value(copula, n_to_default):

    spreads = [0.008, 0.010, 0.012, 0.015, 0.020]
    num_credits = len(spreads)
    issuer_curves = [_issuer_curve(spread) for spread in spreads]
    rho = 0.3
    corr_matrix = np.full((num_credits, num_credits), rho)
    np.fill_diagonal(corr_matrix, 1.0)
    betas = np.full(num_credits, np.sqrt(rho))

    # The running coupon is in basis points
    basket = CDSBasket(step_in_dt, maturity_dt, num_credits, n_to_default, running_cpn=300.0)
    one_factor = basket.value_1f_gaussian_homo(value_dt, issuer_curves, betas, 50)

    if copula == "gaussian":
        mc = basket.value_gaussian_mc(value_dt, issuer_curves, corr_matrix, 50000, 42)
    else:
        # The Student-t copula is close to the Gaussian for many degrees of freedom
        mc = basket.value_student_t_mc(value_dt, issuer_curves, corr_matrix, 100, 50000, 42)

    # Half a percent of the notional, or a sixth of the coupons paid in 2025
    tolerance = 0.005 * basket.notional
    assert mc[DIRTY] == pytest.approx(one_factor[DIRTY], abs=tolerance)
    assert mc[CLEAN] == pytest.approx(one_factor[CLEAN], abs=tolerance)
    assert mc[2] == pytest.approx(one_factor[2], rel=0.01)  # Premium leg


########################################################################################


@pytest.mark.parametrize("pricer", ["value_gaussian_mc", "value_student_t_mc"])
def test_coupon_paid_on_the_valuation_date_leaves_no_accrued_premium(pricer):

    basket = CDSBasket(step_in_dt, maturity_dt, 2, 1, running_cpn=100.0)
    coupon_dt = basket.cds_contract.payment_dts[3]
    curve = FlatDiscountCurve(coupon_dt, 0.03)
    issuer_curves = [CDSCurve(coupon_dt, [CDS(coupon_dt, maturity_dt, 0.01)], curve, recovery)] * 2
    args = [coupon_dt, issuer_curves, np.eye(2)]
    args += [5] if pricer == "value_student_t_mc" else []

    output = getattr(basket, pricer)(*args, 1000, 42)
    assert output[DIRTY] == pytest.approx(output[CLEAN])
