"""OIS bootstraps where a node is far from the one before it."""

import warnings

import pytest

from financepy.market.curves.interpolator import InterpTypes
from financepy.market.curves.ois_curve import OISCurve
from financepy.products.rates.ibor_deposit import IborDeposit
from financepy.products.rates.ois import OIS
from financepy.products.rates.ois_future import OISFuture
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes

VALUE_DT = Date(4, 1, 2027)

########################################################################################


def build_swaps(quotes: list) -> list:
    """One annual ACT/360 OIS per (tenor, swap rate) quote."""

    swaps = []

    for tenor, swap_rate in quotes:
        swap = OIS(
            VALUE_DT,
            tenor,
            SwapTypes.PAY,
            swap_rate,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_360,
        )
        swaps.append(swap)

    return swaps


########################################################################################


def check_swaps_reprice(swaps: list, curve: OISCurve) -> None:
    """Every calibration swap must have its quoted rate as its par rate."""

    for swap in swaps:
        par_rate = swap.swap_rate(VALUE_DT, curve)

        assert par_rate == pytest.approx(swap.fixed_leg.cpn, abs=1e-8)


########################################################################################


@pytest.mark.parametrize(
    "interp_type",
    [
        InterpTypes.FLAT_FWD_RATES,
        InterpTypes.LINEAR_ZERO_RATES,
        InterpTypes.LINEAR_ONFWD_RATES,
    ],
)
def test_curve_reprices_a_long_dated_swap(interp_type: InterpTypes) -> None:
    """A 20 year gap before the last swap, at rates near 10%."""

    quotes = [("1Y", 0.100), ("2Y", 0.102), ("5Y", 0.104), ("10Y", 0.106), ("30Y", 0.108)]
    swaps = build_swaps(quotes)

    curve = OISCurve(VALUE_DT, [], [], swaps, interp_type=interp_type)

    check_swaps_reprice(swaps, curve)


########################################################################################


def test_bootstrap_agrees_with_global_fit() -> None:
    """The two ways of building the curve give the same discount factor."""

    swaps = build_swaps([("10Y", 0.100), ("30Y", 0.104)])

    bootstrap_curve = OISCurve(VALUE_DT, [], [], swaps)
    global_curve = OISCurve(VALUE_DT, [], [], swaps, global_fit=True)

    maturity_dt = swaps[-1].maturity_dt
    bootstrap_df = bootstrap_curve.df(maturity_dt)
    global_df = global_curve.df(maturity_dt)

    assert bootstrap_df == pytest.approx(global_df, rel=1e-6)


########################################################################################


def test_curve_reprices_a_deposit_far_from_the_previous_node() -> None:
    """A deposit starting five years after the one before it ends."""

    short_depo = IborDeposit(VALUE_DT, "1W", 0.20, DayCountTypes.ACT_360)

    start_dt = VALUE_DT.add_years(5)
    late_depo = IborDeposit(start_dt, "1Y", 0.20, DayCountTypes.ACT_360)

    curve = OISCurve(VALUE_DT, [short_depo, late_depo], [], [])

    assert late_depo.fair_rate(curve) == pytest.approx(0.20, abs=1e-8)


########################################################################################


def test_curve_reprices_a_future_far_from_the_previous_node() -> None:
    """A future starting five years after the only deposit ends."""

    depo = IborDeposit(VALUE_DT, "1W", 0.20, DayCountTypes.ACT_360)

    start_dt = VALUE_DT.add_years(5)
    future = OISFuture(start_dt, "3M", futures_price=80.0)

    curve = OISCurve(VALUE_DT, [depo], [future], [])

    assert future.fair_rate(curve) == pytest.approx(0.20, abs=1e-8)


########################################################################################


def test_quotes_without_a_solution_are_refused() -> None:
    """At 20% the coupons of the first ten years alone are worth more than par,
    so no positive discount factor can reprice the 50Y swap."""

    swaps = build_swaps([("10Y", 0.05), ("50Y", 0.20)])

    with pytest.raises(FinError, match="OIS bootstrap did not converge"):
        OISCurve(VALUE_DT, [], [], swaps)


########################################################################################


def test_negative_rates_reprice() -> None:
    """Discount factors above one, where the starting guess is below the root."""

    swaps = build_swaps([("1Y", -0.010), ("10Y", -0.005), ("50Y", -0.002)])

    curve = OISCurve(VALUE_DT, [], [], swaps)

    check_swaps_reprice(swaps, curve)


########################################################################################


@pytest.mark.parametrize(
    "interp_type, quotes, expected_dfs",
    [
        (
            InterpTypes.LINEAR_DISCOUNT,
            [("30Y", 0.06), ("40Y", 0.01)],
            [0.0603375843911, 0.7962110089023],
        ),
        (
            InterpTypes.FLAT_FWD_RATES,
            [("5Y", 0.21115), ("10Y", 0.15358), ("15Y", 0.18988), ("20Y", 0.02118)],
            [0.3787403456523, 0.2939296786378, 0.0340633400026, 0.8551588764642],
        ),
    ],
)
def test_curve_keeps_a_discount_factor_that_rises_steeply(
    interp_type: InterpTypes, quotes: list, expected_dfs: list
) -> None:
    """Very negative forwards between two swaps. The solve in df finds the
    discount factor there, and a solve in log(df) alone does not."""

    swaps = build_swaps(quotes)

    curve = OISCurve(VALUE_DT, [], [], swaps, interp_type=interp_type)

    for swap, expected_df in zip(swaps, expected_dfs):
        df = curve.df(swap.maturity_dt)

        assert df == pytest.approx(expected_df, rel=1e-10)

    check_swaps_reprice(swaps, curve)


########################################################################################


def test_successful_build_does_not_warn() -> None:
    """At 80% the far discount factors are tiny, and the solve in log(df) can
    end where the objective is flat, which SciPy reports as a warning."""

    swaps = build_swaps([("30Y", 0.80), ("50Y", 0.80)])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        curve = OISCurve(VALUE_DT, [], [], swaps)

    check_swaps_reprice(swaps, curve)
