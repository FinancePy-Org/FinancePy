"""Base correlation calibration using March 2007 market quotations."""

import numpy as np

import add_fp_to_path

from FinTestCases import FinTestCases, global_test_case_mode

from financepy.market.correlation.base_correlation_surface import (
    BaseCorrelationSurface,
)
from financepy.market.curves.cds_curve import CDSCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_tranche import CDSTranche
from financepy.products.credit.cds_index_portfolio import CDSIndexPortfolio
from financepy.utils.date import Date

from helpers import build_ibor_curve, load_hetero_spread_curves

test_cases = FinTestCases(__file__, global_test_case_mode)

##############################################################################

SHOW_PLOTS = False

VALUE_DT = Date(2, 3, 2007)

INDEX_DATES = [
    Date(20, 12, 2009),
    Date(20, 12, 2011),
    Date(20, 12, 2013),
    Date(20, 12, 2016),
]

TRANCHE_DT = Date(20, 12, 2011)

RECOVERY_RATE = 0.40
NUM_CREDITS = 125

##############################################################################


def cdx_market_data():
    """CDX NA Investment Grade Series 7 - March 2007."""

    index_spreads = np.array([20.0, 37.0, 50.0, 63.0]) / 10000.0

    strikes = [0.03, 0.07, 0.10, 0.15, 0.30]

    coupons = np.array([
        [500.0, 90.0, 18.25, 8.0, 3.50]
    ]) / 10000.0

    upfronts = np.array([
        [24.88, 0.0, 0.0, 0.0, 0.0]
    ]) / 100.0

    return index_spreads, strikes, coupons, upfronts


##############################################################################


def itraxx_market_data():
    """iTraxx Europe Series 6 - March 2007."""

    index_spreads = np.array([12.0, 25.0, 34.0, 46.0]) / 10000.0

    strikes = [0.03, 0.06, 0.09, 0.12, 0.22]

    coupons = np.array([
        [500.0, 55.0, 14.62, 6.50, 2.75]
    ]) / 10000.0

    upfronts = np.array([
        [12.12, 0.0, 0.0, 0.0, 0.0]
    ]) / 100.0

    return index_spreads, strikes, coupons, upfronts


##############################################################################


def build_homogeneous_curves(ibor_curve, index_spreads):
    """Construct homogeneous credit curves from index spreads."""

    contracts = []

    for maturity_dt, spread in zip(INDEX_DATES, index_spreads):

        cds = CDS(
            VALUE_DT,
            maturity_dt,
            float(spread),
        )

        contracts.append(cds)

    credit_curve = CDSCurve(
        VALUE_DT,
        contracts,
        ibor_curve,
        RECOVERY_RATE,
    )

    curves = [credit_curve] * NUM_CREDITS

    return curves


##############################################################################


def calculate_index_spreads(curves):
    """Calculate intrinsic index spreads from constituent credit curves."""

    index = CDSIndexPortfolio()

    spreads = []

    for maturity_dt in INDEX_DATES:

        spread = index.intrinsic_spread(
            VALUE_DT,
            VALUE_DT,
            maturity_dt,
            curves,
        )

        spreads.append(spread)

    return np.array(spreads)


##############################################################################


def build_adjusted_heterogeneous_curves(ibor_curve, index_spreads):
    """Adjust heterogeneous constituent spreads to index quotations."""

    curves = load_hetero_spread_curves(VALUE_DT, ibor_curve)

    index = CDSIndexPortfolio()

    index_coupons = index_spreads.tolist()
    index_upfronts = [0.0] * len(INDEX_DATES)

    # Calculate intrinsic spreads before adjustment

    intrinsic_spreads = calculate_index_spreads(curves)

    # Adjust constituent CDS spreads to match index quotations

    adjusted_curves = index.spread_adjust_intrinsic(
        VALUE_DT,
        curves,
        index_coupons,
        index_upfronts,
        INDEX_DATES,
    )

    # Calculate intrinsic spreads after adjustment

    adjusted_spreads = calculate_index_spreads(adjusted_curves)

    test_cases.header(
        "MATURITY",
        "INTRINSIC_BP",
        "MARKET_BP",
        "ADJUSTED_BP",
        "DIFF_BP",
    )

    for i, maturity_dt in enumerate(INDEX_DATES):

        diff = adjusted_spreads[i] - index_spreads[i]

        test_cases.print(
            maturity_dt,
            intrinsic_spreads[i] * 10000.0,
            index_spreads[i] * 10000.0,
            adjusted_spreads[i] * 10000.0,
            diff * 10000.0,
        )

    return adjusted_curves


##############################################################################


def report_credit_spreads(curves):
    """Report the distribution of constituent CDS spreads."""

    test_cases.header(
        "MATURITY",
        "MIN_BP",
        "MEAN_BP",
        "MAX_BP",
        "STD_BP",
    )

    for maturity_dt in INDEX_DATES:

        cds = CDS(VALUE_DT, maturity_dt, 0.0)

        spreads = []

        for curve in curves:

            spread = cds.par_spread(
                VALUE_DT,
                curve,
                RECOVERY_RATE,
            )

            spreads.append(spread)

        spreads = np.array(spreads) * 10000.0

        test_cases.print(
            maturity_dt,
            np.min(spreads),
            np.mean(spreads),
            np.max(spreads),
            np.std(spreads),
        )


##############################################################################


def calibrate_surface(
    label,
    curves,
    index_spreads,
    strikes,
    coupons,
    upfronts,
):
    """Calibrate and report the base correlation surface."""

    dates = [TRANCHE_DT]

    # Check index spread reproduction

    fitted_spreads = calculate_index_spreads(curves)

    test_cases.header(
        "INDEX",
        "MATURITY",
        "MARKET_BP",
        "MODEL_BP",
        "DIFF_BP",
    )

    for i, maturity_dt in enumerate(INDEX_DATES):

        diff = fitted_spreads[i] - index_spreads[i]

        test_cases.print(
            label,
            maturity_dt,
            index_spreads[i] * 10000.0,
            fitted_spreads[i] * 10000.0,
            diff * 10000.0,
        )

    # Display market tranche quotations

    test_cases.header(
        "INDEX",
        "MATURITY",
        "K1",
        "K2",
        "COUPON_BP",
        "UPFRONT_PCT",
    )

    for j, k2 in enumerate(strikes):

        k1 = strikes[j - 1] if j else 0.0

        test_cases.print(
            label,
            TRANCHE_DT,
            k1,
            k2,
            coupons[0, j] * 10000.0,
            upfronts[0, j] * 100.0,
        )

    # Construct and calibrate the base correlation surface

    surface = BaseCorrelationSurface(
        VALUE_DT,
        curves,
        dates,
        strikes,
        coupons,
        upfronts,
    )

    # Display calibrated base correlations

    test_cases.header(
        "INDEX",
        "MATURITY",
        "STRIKE",
        "CORRELATION",
    )

    for j, strike in enumerate(surface.strikes):

        rho = surface.correlations[0, j]

        test_cases.print(
            label,
            TRANCHE_DT,
            strike,
            rho,
        )

    # Check calibration residuals

    errors = surface.check_calibration(False)

    test_cases.header(
        "INDEX",
        "MATURITY",
        "STRIKE",
        "ERROR",
    )

    for j, strike in enumerate(strikes):

        test_cases.print(
            label,
            TRANCHE_DT,
            strike,
            errors[0, j],
        )

    if SHOW_PLOTS:
        surface.plot_correlation_curves()

    return surface


##############################################################################


def test_cdx_homogeneous():
    """CDX NA IG Series 7 with homogeneous credit spreads."""

    index_spreads, strikes, coupons, upfronts = cdx_market_data()

    ibor_curve = build_ibor_curve(VALUE_DT.add_days(-1))

    curves = build_homogeneous_curves(
        ibor_curve,
        index_spreads,
    )

    surface = calibrate_surface(
        "CDX HOMOGENEOUS",
        curves,
        index_spreads,
        strikes,
        coupons,
        upfronts,
    )

    return surface


##############################################################################


def test_itraxx_homogeneous():
    """iTraxx Europe Series 6 with homogeneous credit spreads."""

    index_spreads, strikes, coupons, upfronts = itraxx_market_data()

    ibor_curve = build_ibor_curve(VALUE_DT.add_days(-1))

    curves = build_homogeneous_curves(
        ibor_curve,
        index_spreads,
    )

    surface = calibrate_surface(
        "ITRAXX HOMOGENEOUS",
        curves,
        index_spreads,
        strikes,
        coupons,
        upfronts,
    )

    return surface


##############################################################################


def test_cdx_heterogeneous():
    """CDX NA IG Series 7 with index-adjusted heterogeneous spreads."""

    index_spreads, strikes, coupons, upfronts = cdx_market_data()

    ibor_curve = build_ibor_curve(VALUE_DT.add_days(-1))

    curves = build_adjusted_heterogeneous_curves(
        ibor_curve,
        index_spreads,
    )

    # Display adjusted constituent spread distributions

    report_credit_spreads(curves)

    surface = calibrate_surface(
        "CDX HETEROGENEOUS",
        curves,
        index_spreads,
        strikes,
        coupons,
        upfronts,
    )

    return surface


##############################################################################


def compare_cdx_surfaces(surface_hom, surface_het):
    """Compare homogeneous and heterogeneous base correlations."""

    strikes = surface_hom.strikes

    test_cases.header(
        "MATURITY",
        "STRIKE",
        "RHO_HOM",
        "RHO_HET",
        "DIFF",
    )

    for j, strike in enumerate(strikes):

        rho_hom = surface_hom.correlations[0, j]
        rho_het = surface_het.correlations[0, j]

        test_cases.print(
            TRANCHE_DT,
            strike,
            rho_hom,
            rho_het,
            rho_het - rho_hom,
        )


##############################################################################


def test_two_maturity_surface(curves):
    """Recover known nodes and check interpolation and signed seller PVs."""

    dates = INDEX_DATES[:2]
    strikes = [0.03, 0.07, 1.0]
    targets = [[0.20, 0.32], [0.25, 0.39]]
    coupons = np.full((2, 3), 0.01)
    upfronts = np.zeros_like(coupons)

    # Generate buyer-side quotes. The middle tranche trades at par.
    for i, dt in enumerate(dates):
        rho = [0.0, *targets[i], 0.0]
        for j, k2 in enumerate(strikes):
            k1 = strikes[j - 1] if j else 0.0
            trade = CDSTranche(VALUE_DT, dt, k1, k2, long_protect=True)
            pv = trade.value_bc(
                VALUE_DT, curves, 0.0, coupons[i, j], rho[j], rho[j + 1], 64
            )
            if j == 1:
                coupons[i, j] = pv[3]
            else:
                upfronts[i, j] = pv[0] / trade.notional

    # Only the check tranche should retain these signed offsets.
    upfronts[:, -1] += [0.001, -0.002]
    surface = BaseCorrelationSurface(
        VALUE_DT, curves, dates, strikes, coupons, upfronts
    )

    test_cases.header("MATURITY", "STRIKE", "TARGET", "FITTED", "DIFF", "PASS")
    for i, dt in enumerate(dates):
        for j, strike in enumerate(surface.strikes):
            fitted = surface.correlation_from_strike_dt(strike, dt)
            target = targets[i][j]
            test_cases.print(dt, strike, target, fitted, fitted - target,
                             int(abs(fitted - target) <= 1e-7))

    # The dates are 730 days apart. Sample both axes away from their midpoint.
    test_cases.header("MATURITY", "STRIKE", "EXPECTED", "INTERPOLATED", "DIFF", "PASS")
    for days, strike, expected in [
        (0, 0.04, 0.23),
        (146, 0.03, 0.21),
        (146, 0.04, 0.241),
        (365, 0.05, 0.29),
    ]:
        dt = dates[0].add_days(days)
        actual = surface.correlation_from_strike_dt(strike, dt)
        test_cases.print(dt, strike, expected, actual, actual - expected,
                         int(abs(actual - expected) <= 1e-7))

    errors = surface.check_calibration(False)
    test_cases.header("MATURITY", "DETACHMENT", "EXPECTED_BP", "SELLER_PV_BP", "PASS")
    for i, dt in enumerate(dates):
        for j, strike in enumerate(strikes):
            expected_bp = [10.0, -20.0][i] if strike == 1.0 else 0.0
            actual_bp = errors[i, j] * 10000.0
            test_cases.print(
                dt, strike, expected_bp, actual_bp,
                int(abs(actual_bp - expected_bp) <= surface.tol * 10000.0),
            )


##############################################################################


cdx_hom = test_cdx_homogeneous()

itraxx_hom = test_itraxx_homogeneous()

cdx_het = test_cdx_heterogeneous()

compare_cdx_surfaces(cdx_hom, cdx_het)

# Numeric flags keep signed or sub-threshold differences visible to FinTestCases.
test_cases.header("INDEX", "MAX_ABS_PV_BP", "PASS")
for label, surface in [
    ("CDX HOMOGENEOUS", cdx_hom),
    ("ITRAXX HOMOGENEOUS", itraxx_hom),
    ("CDX HETEROGENEOUS", cdx_het),
]:
    fitted_errors = surface.check_calibration()[:, :len(surface.strikes)]
    max_error = np.max(np.abs(fitted_errors))
    test_cases.print(label, max_error * 10000.0, int(max_error <= surface.tol))

test_two_maturity_surface(cdx_hom.issuer_curves)

test_cases.compare_test_cases()

