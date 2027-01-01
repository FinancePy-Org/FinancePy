# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.composite_discount_curve import CompositeDiscountCurve
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.ns_discount_curve import NSDiscountCurve
from financepy.market.curves.nss_discount_curve import NSSDiscountCurve
from financepy.market.curves.poly_discount_curve import PolyDiscountCurve
from financepy.market.curves.pwf_discount_curve import PWFDiscountCurve
from financepy.market.curves.pwf_onf_discount_curve import PWFONFDiscountCurve
from financepy.market.curves.pwl_discount_curve import PWLDiscountCurve
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes

########################################################################################


def test_bump_bucket():

    value_dt = Date(1, 1, 2020)
    dates = [value_dt.add_years(1), value_dt.add_years(5), value_dt.add_years(10)]
    dfs = [0.97, 0.85, 0.70]
    bump = 0.0001

    curve = DiscountCurve(value_dt, dates, dfs)
    bumped = curve.bump_bucket(2.0, 4.0, bump)

    # Before the bucket the curve is unchanged
    assert np.isclose(bumped.df(dates[0]), 0.97, rtol=1e-12)

    # After the bucket the forward has been shifted only over [2, 4] years
    assert np.isclose(bumped.df(dates[1]), 0.85 * np.exp(-bump * 2.0), rtol=1e-12)
    assert np.isclose(bumped.df(dates[2]), 0.70 * np.exp(-bump * 2.0), rtol=1e-12)


FORMULA_DT = Date(1, 1, 2025)
FORMULA_DTS = FORMULA_DT.add_years([1.0, 5.0, 30.0])
FORMULA_RATES = [0.02, 0.03, 0.04]


@pytest.mark.parametrize("curve_dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360])
@pytest.mark.parametrize("make_curve", [
    lambda dc: FlatDiscountCurve(FORMULA_DT, 0.03, curve_dc_type=dc),
    lambda dc: NSDiscountCurve(FORMULA_DT, 0.04, -0.02, 0.01, 2.0, dc),
    lambda dc: NSSDiscountCurve(FORMULA_DT, 0.04, -0.02, 0.01, 0.01, 2.0, 5.0, curve_dc_type=dc),
    lambda dc: PolyDiscountCurve(FORMULA_DT, [0.02, 0.001, -0.00002], curve_dc_type=dc),
    lambda dc: PWFDiscountCurve(FORMULA_DT, FORMULA_DTS, FORMULA_RATES, curve_dc_type=dc),
    lambda dc: PWLDiscountCurve(FORMULA_DT, FORMULA_DTS, FORMULA_RATES, curve_dc_type=dc),
    lambda dc: PWFONFDiscountCurve(FORMULA_DT, FORMULA_DTS, FORMULA_RATES, dc),
    lambda dc: CompositeDiscountCurve([
        FlatDiscountCurve(FORMULA_DT, 0.03, curve_dc_type=dc),
        FlatDiscountCurve(FORMULA_DT, 0.01, curve_dc_type=dc),
    ]),
], ids=["flat", "ns", "nss", "poly", "pwf", "pwl", "pwf_onf", "composite"])
def test_bump_bucket_without_interpolated_nodes(make_curve, curve_dc_type):
    """Formula and composite curves have no interpolation scheme, so the bump
    must shift their forwards directly, inside the bucket only."""

    bump = 0.0001
    times = np.array([0.0, 1.0, 5.0, 7.0, 12.0, 15.0, 30.0])
    shifted_lengths = np.array([0.0, 0.0, 0.0, 2.0, 7.0, 7.0, 7.0])

    curve = make_curve(curve_dc_type)
    base_dfs = curve.df_t(times)
    bumped = curve.bump_bucket(5.0, 12.0, bump)

    np.testing.assert_allclose(
        bumped.df_t(times), base_dfs * np.exp(-bump * shifted_lengths), rtol=1e-12
    )
    assert isinstance(bumped.df_t(7.0), float)
    np.testing.assert_array_equal(curve.df_t(times), base_dfs)

    # Buckets that cover the curve add up to a parallel shift of the forwards
    for start, end in [(0.0, 5.0), (12.0, 30.0)]:
        bumped = bumped.bump_bucket(start, end, bump)

    np.testing.assert_allclose(
        bumped.df_t(times), base_dfs * np.exp(-bump * times), rtol=1e-12
    )


########################################################################################


@pytest.mark.parametrize("container", [list, tuple, np.asarray])
@pytest.mark.parametrize("frequency", [
    FrequencyTypes.CONTINUOUS,
    FrequencyTypes.SIMPLE_INTEREST,
    FrequencyTypes.ANNUAL,
])
def test_zero_rate_time_containers(container, frequency):
    curve = FlatDiscountCurve(Date(11, 11, 2026), 0.03)
    times = np.array([1.0, 2.0, 5.0])
    actual = curve.zero_rate_t(container(times), frequency)
    expected = curve.zero_rate_t(times, frequency)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert isinstance(actual, np.ndarray)


@pytest.mark.parametrize("container", [list, tuple, np.asarray])
def test_zero_rate_negative_time_containers(container):
    curve = FlatDiscountCurve(Date(11, 11, 2026), 0.03)
    with pytest.raises(FinError, match="Times to maturity cannot be zero or negative"):
        curve.zero_rate_cc_t(container([1.0, -1.0]))


def test_zero_rate_scalar_and_empty_inputs():
    curve = FlatDiscountCurve(Date(11, 11, 2026), 0.03)
    assert isinstance(curve.zero_rate_cc_t(1.0), float)
    assert curve.zero_rate_cc_t(1.0) == pytest.approx(0.03)
    np.testing.assert_array_equal(curve.zero_rate_cc_t([]), np.array([]))

########################################################################################


def test_forward_rate_between_times_has_a_default_frequency():
    """fwd_rate_t should compound like fwd_rate when no frequency is given.

    The signature used to default the frequency to None, which fell through to
    the compounding branch and raised "Unknown frequency type" for every curve.
    """

    value_dt = Date(15, 6, 2026)
    curve = DiscountCurve(
        value_dt, [Date(15, 6, 2027), Date(15, 6, 2028)], [0.95, 0.90]
    )

    df1 = curve.df_t(1.0)
    df2 = curve.df_t(2.0)
    simple = (df1 / df2 - 1.0) / 1.0

    assert curve.fwd_rate_t(1.0, 2.0) == pytest.approx(simple)
    assert curve.fwd_rate_t(1.0, 2.0) == pytest.approx(
        curve.fwd_rate_t(1.0, 2.0, None, FrequencyTypes.SIMPLE_INTEREST)
    )


########################################################################################


@pytest.mark.parametrize("freq_type", [
    FrequencyTypes.CONTINUOUS,
    FrequencyTypes.SIMPLE_INTEREST,
    FrequencyTypes.ANNUAL,
    FrequencyTypes.SEMI_ANNUAL,
    FrequencyTypes.TRI_ANNUAL,
    FrequencyTypes.QUARTERLY,
    FrequencyTypes.MONTHLY,
])
@pytest.mark.parametrize("rate", [-0.02, 0.04, 0.10])
def test_flat_curve_zero_time_df_and_zero_rate(freq_type, rate):
    """At t = 0, df_t(0) must equal 1.0 exactly and zero_rate_t(0) must recover
    the flat curve's zero rate without small-time cancellation."""

    anchor_dt = Date(1, 1, 2025)
    curve = FlatDiscountCurve(anchor_dt, rate, freq_type)

    assert curve.df_t(0.0) == 1.0
    assert curve.df(anchor_dt) == 1.0
    assert curve.zero_rate_t(0.0, freq_type) == pytest.approx(rate, abs=1e-7)
    assert curve.zero_rate(anchor_dt, freq_type) == pytest.approx(rate, abs=1e-7)

    # Vector containing t = 0 alongside positive maturities
    rates_vec = curve.zero_rate_t(np.array([0.0, 1.0, 5.0]), freq_type)
    assert rates_vec[0] == pytest.approx(rate, abs=1e-7)


@pytest.mark.parametrize("make_curve, expected_cc_rate", [
    (lambda dt: NSDiscountCurve(dt, 0.04, -0.01, 0.02, 1.5), 0.03),
    (lambda dt: NSSDiscountCurve(dt, 0.04, -0.01, 0.02, 0.01, 1.5, 3.0), 0.03),
    (lambda dt: PolyDiscountCurve(dt, [0.02, 0.005, -0.0001]), 0.02),
    (
        lambda dt: PWFONFDiscountCurve(dt, [dt.add_years(1.0), dt.add_years(5.0)], [0.03, 0.05]),
        0.03,
    ),
    (
        lambda dt: DiscountCurve(
            dt,
            [dt, dt.add_years(1.0), dt.add_years(5.0)],
            [1.0, np.exp(-0.04), np.exp(-0.25)],
        ),
        0.04,
    ),
], ids=["ns", "nss", "poly", "pwf_onf", "discount_curve"])
def test_parametric_and_discount_curves_zero_time_df_and_zero_rate(make_curve, expected_cc_rate):
    """Formula and discount curves must return df(0) == 1.0 and accurate zero_rate_t(0)."""

    anchor_dt = Date(1, 1, 2025)
    curve = make_curve(anchor_dt)

    assert curve.df_t(0.0) == 1.0
    assert curve.zero_rate_t(0.0, FrequencyTypes.CONTINUOUS) == pytest.approx(
        expected_cc_rate, abs=1e-6
    )

