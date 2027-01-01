"""Compound correlation calibration using March 2007 market quotations."""


import numpy as np
import add_fp_to_path
from financepy.products.credit.cds_tranche import CDSTranche
from financepy.utils.error import FinError
from FinTestCases import FinTestCases, global_test_case_mode
from financepy.market.curves.cds_curve import CDSCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_index_portfolio import CDSIndexPortfolio
from financepy.utils.date import Date
from helpers import build_ibor_curve, load_hetero_spread_curves

from financepy.market.correlation.compound_correlation_surface import CompoundCorrelationSurface

test_cases = FinTestCases(__file__, global_test_case_mode)


##############################################################################

SHOW_PLOTS = False
ROOT_POLICY = "lowest"  # "lowest", "unique" or "highest" selects a branch explicitly.
GRID_SIZE = 51
NUM_POINTS = 64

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

    adjusted_curves = index.hazard_rate_adjust_intrinsic(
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


# FinTestCases compares unsigned numeric fields. Encode text and missing fits.
STATUS = {"solved": 1, "unique": 2, "multiple": 3, "flat PV": 4, "no root": 5}


def _reported(value):
    """Keep unresolved values explicit in FinTestCases output."""
    return float(value) if np.isfinite(value) else "N/A"


def plot_compound(surface, label):
    """Show one fitted correlation per tranche. Leave unresolved quotes blank."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    x = np.arange(len(surface.detachments))
    rho = np.asarray(surface.correlations[0])
    labels = []

    for j in x:
        k1 = surface.attachments[j]
        k2 = surface.detachments[j]
        labels.append(f"{100*k1:g}–{100*k2:g}%")

    fig, ax = plt.subplots(figsize=(9, 5))
    title = "CDX NA IG Series 7"
    if "ITRAXX" in label.upper():
        title = "iTraxx Europe Series 6"

    fig.text(0.11, 0.895, title + "   |   Compound correlation",
             fontsize=18, weight="bold", color="#163249")
    fig.text(0.11, 0.82, f"{label}    /    {VALUE_DT}    /    Matures {TRANCHE_DT}",
             color="#44596B", fontsize=10)

    ax.plot(x, rho, color="#087E82", linewidth=2.3, marker="o",
            markersize=9, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.45, len(x)-0.55)
    ax.set_ylim(0, max(0.1, np.nan_to_num(rho).max()*1.22))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.grid(axis="y", color="#DBE4E9")
    ax.tick_params(length=0, pad=8, colors="#334C5F")
    for spine in ax.spines.values():
        spine.set_visible(False)

    for j in x:
        if np.isfinite(rho[j]):
            ax.annotate(f"{rho[j]:.2%}", (j, rho[j]), xytext=(0, 12),
                        textcoords="offset points", ha="center", weight="bold")
        else:
            ax.text(j, 0.05, "No fit", transform=ax.get_xaxis_transform(),
                    ha="center", color="#994020")

    note = f"Root policy: {surface.root_policy}"
    fig.text(0.11, 0.055, note, fontsize=10, color="#44596B")



##############################################################################


def calibrate_surface(
    label,
    curves,
    index_spreads,
    strikes,
    coupons,
    upfronts,
):
    """Calibrate and report the compound correlation surface."""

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

    # Each tranche has its own correlation, shared by both endpoints.
    surface = CompoundCorrelationSurface(
        VALUE_DT, curves, dates, strikes, coupons, upfronts,
        num_points=NUM_POINTS, grid_size=GRID_SIZE,
        root_policy=ROOT_POLICY, strict=False,
    )
    errors = surface.check_calibration()
    test_cases.header(
        "INDEX", "MATURITY", "K1", "K2", "STATUS",
        "RHO", "SELLER_PV", "STATUS_ID", "ROOTS_FOUND", "FITTED", "PV_OK",
    )
    for j, k2 in enumerate(strikes):
        test_cases.print(
            label, TRANCHE_DT, surface.attachments[j], k2,
            surface.status[0, j],
            _reported(surface.correlations[0, j]),
            _reported(errors[0, j]),
            STATUS[surface.status[0, j]],
            len(surface.roots[0, j]),
            int(np.isfinite(surface.correlations[0, j])),
            int(abs(errors[0, j]) <= surface.tol),
        )

    if SHOW_PLOTS:
        plot_compound(surface, label)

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


def test_native_compound(curves):
    """Use one rho at both ends, including the final 100% detachment."""
    dates = INDEX_DATES[:2]
    strikes = [0.03, 1.0]
    coupons = np.full((2, 2), 0.01)
    upfronts = np.zeros_like(coupons)
    targets = [[0.20, 0.30], [0.40, 0.50]]
    for i, dt in enumerate(dates):
        for j, k2 in enumerate(strikes):
            k1 = strikes[j - 1] if j else 0.0
            trade = CDSTranche(VALUE_DT, dt, k1, k2, long_protect=True)
            rho = targets[i][j]
            pv = trade.value_bc(
                VALUE_DT, curves, 0.0, coupons[i, j], rho, rho, NUM_POINTS
            )
            upfronts[i, j] = pv[0] / trade.notional

    surface = CompoundCorrelationSurface(
        VALUE_DT, curves, dates, strikes, coupons, upfronts,
        grid_size=10, max_corr=0.9, num_points=NUM_POINTS, strict=True,
    )
    errors = surface.check_calibration()
    test_cases.header("MATURITY", "K2", "TARGET", "RHO", "RHO_OK", "PV_OK")
    for i, dt in enumerate(dates):
        for j, k2 in enumerate(strikes):
            fitted = surface.correlation_from_strike_dt(k2, dt)
            target = targets[i][j]
            test_cases.print(dt, k2, target, fitted, int(abs(fitted-target) < 1e-6),
                             int(abs(errors[i, j]) <= surface.tol))

    test_cases.header("K2", "EXPECTED", "TIME_INTERPOLATION", "PASS")
    for k2, expected in zip(strikes, [0.24, 0.34]):
        actual = surface.correlation_from_strike_dt(k2, dates[0].add_days(146))
        test_cases.print(k2, expected, actual, int(abs(actual-expected) < 1e-6))

    test_cases.header("QUERY", "REJECTED")
    for name, k, dt, reason in [
        ("UNKNOWN", 0.05, dates[0], "Unknown tranche"),
        ("EARLY", 0.03, dates[0].add_days(-1), "outside"),
        ("LATE", 1.0, dates[1].add_days(1), "outside"),
    ]:
        try:
            surface.correlation_from_strike_dt(k, dt)
        except FinError as exc:
            test_cases.print(name, int(reason in str(exc)))
        else:
            test_cases.print(name, 0)


def test_root_selection(curves):
    """Isolate policy decisions using known PV functions on a coarse grid."""
    class AnalyticSurface(CompoundCorrelationSurface):
        def _price(self, i, j, rho):
            return price(rho)

    pair = lambda x: (x - 0.41) * (x - 0.43)
    test_cases.header("CASE", "POLICY", "STATUS_ID", "COUNT", "RHO", "PASS")
    for name, price, policy, status, roots, expected in [
        ("PAIR", pair, "lowest", "solved", [0.41], 0.41),
        ("PAIR", pair, "highest", "multiple", [0.41, 0.43], 0.43),
        ("PAIR", pair, "unique", "multiple", [0.41, 0.43], None),
        ("TANGENT", lambda x: (x-0.42)**2, "unique", "unique", [0.42], 0.42),
        ("FLAT", lambda x: 0.0, "lowest", "flat PV", [], None),
        ("NONE", lambda x: 1.0, "lowest", "no root", [], None),
        ("ZERO", lambda x: x, "unique", "unique", [0.0], 0.0),
        ("CAP", lambda x: x-0.9, "unique", "unique", [0.9], 0.9),
    ]:
        args = (VALUE_DT, curves, [TRANCHE_DT], [0.03], [[0.01]])
        options = dict(root_policy=policy, grid_size=10, max_corr=0.9)
        surface = AnalyticSurface(*args, **options)
        rho = surface.correlations[0, 0]
        found = surface.roots[0, 0]
        actual = surface.status[0, 0]
        error = surface.check_calibration()[0, 0]
        ok = (actual == status and len(found) == len(roots)
              and np.allclose(found, roots, atol=1e-7, rtol=0))
        if expected is None:
            ok = ok and np.isnan(rho) and np.isnan(error)
            try:
                surface.correlation_from_strike_dt(0.03, TRANCHE_DT)
            except FinError as exc:
                ok = ok and "Unresolved" in str(exc)
            else:
                ok = False
            try:
                AnalyticSurface(*args, strict=True, **options)
            except FinError as exc:
                ok = ok and status in str(exc)
            else:
                ok = False
        else:
            ok = ok and abs(rho-expected) < 1e-7 and abs(error) <= surface.tol
        test_cases.print(name, policy, STATUS[actual], len(found), _reported(rho), int(ok))


# FinancePy regression runners may import this module instead of executing it.
cdx_hom = test_cdx_homogeneous()
itraxx_hom = test_itraxx_homogeneous()
cdx_het = test_cdx_heterogeneous()
test_native_compound(cdx_hom.issuer_curves)
test_root_selection(cdx_hom.issuer_curves)
test_cases.compare_test_cases()

if __name__ == "__main__":
    if SHOW_PLOTS:
        import matplotlib.pyplot as plt

        plt.show()
