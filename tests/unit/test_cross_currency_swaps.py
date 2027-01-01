# Copyright (C) 2026 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.products.rates.swaps.fixed_fixed_cross_ccy import FixedFixedCrossCurrencySwap
from financepy.products.rates.swaps.fixed_fixed_x_ccy_swap import FixedFixedXCcySwap
from financepy.products.rates.swaps.fixed_float_cross_ccy_swap import FixedFloatCrossCurrencySwap
from financepy.products.rates.swaps.ibor_ibor_x_ccy_swap import IborIborXCcySwap
from financepy.products.rates.ibor_swap import IborSwap
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes


SWAP_TYPES = (
    FixedFloatCrossCurrencySwap,
    FixedFixedXCcySwap,
    FixedFixedCrossCurrencySwap,
    IborIborXCcySwap,
)


def _build_curve(value_dt):
    dates = [
        value_dt,
        Date(1, 7, 2024),
        Date(1, 1, 2025),
        Date(1, 7, 2025),
    ]
    dfs = np.array([1.0, 0.99, 0.97, 0.95])
    return DiscountCurve(value_dt, dates, dfs, InterpTypes.FLAT_FWD_RATES)


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_value_initializes_discount_factor_before_fixed_leg(
    swap_type,
):
    value_dt = Date(1, 1, 2024)
    curve = _build_curve(value_dt)
    swap = swap_type(
        effective_dt=value_dt,
        term_dt_or_tenor="18M",
        fixed_leg_type=SwapTypes.RECEIVE,
        fixed_cpn=0.02,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.ACT_360,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
        calendar_type=CalendarTypes.WEEKEND,
    )

    value = swap.value(value_dt, curve, curve)

    assert np.isfinite(value)
    assert np.isfinite(swap.fixed_leg_value(value_dt, curve))


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_value_is_stable_and_changes_sign_with_leg_direction(
    swap_type,
):
    value_dt = Date(1, 1, 2024)
    curve = _build_curve(value_dt)
    common_args = dict(
        effective_dt=value_dt,
        term_dt_or_tenor="18M",
        fixed_cpn=0.02,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.ACT_360,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
        calendar_type=CalendarTypes.WEEKEND,
    )

    receive_swap = swap_type(fixed_leg_type=SwapTypes.RECEIVE, **common_args)
    pay_swap = swap_type(fixed_leg_type=SwapTypes.PAY, **common_args)

    receive_value = receive_swap.value(value_dt, curve, curve)
    repeated_value = receive_swap.value(value_dt, curve, curve)
    pay_value = pay_swap.value(value_dt, curve, curve)

    assert repeated_value == pytest.approx(receive_value)
    assert pay_value == pytest.approx(-receive_value)


def _swap_args(effective_dt, **overrides):
    args = dict(
        effective_dt=effective_dt,
        term_dt_or_tenor="18M",
        fixed_leg_type=SwapTypes.PAY,
        fixed_cpn=0.02,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.ACT_360,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
        calendar_type=CalendarTypes.WEEKEND,
    )
    args.update(overrides)
    return args


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_matches_ibor_swap(swap_type):
    value_dt = Date(1, 1, 2024)
    discount_curve = _build_curve(value_dt)
    index_curve = FlatDiscountCurve(value_dt, 0.05)
    swap = swap_type(**_swap_args(value_dt))
    reference = IborSwap(**_swap_args(value_dt))

    value = swap.value(value_dt, discount_curve, index_curve)
    expected = reference.value(value_dt, discount_curve, index_curve)

    assert value == pytest.approx(expected, rel=1e-10)
    assert swap.swap_rate(value_dt, discount_curve) == pytest.approx(
        reference.swap_rate(value_dt, discount_curve), rel=1e-10
    )


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_pv01_and_swap_rate_on_a_fresh_object(swap_type):
    # Neither needs value() to have been called first
    value_dt = Date(1, 1, 2024)
    curve = _build_curve(value_dt)
    reference = IborSwap(**_swap_args(value_dt))

    pv01 = swap_type(**_swap_args(value_dt)).pv01(value_dt, curve)
    swap_rate = swap_type(**_swap_args(value_dt)).swap_rate(value_dt, curve)

    assert pv01 == pytest.approx(reference.pv01(value_dt, curve), rel=1e-10)
    assert swap_rate == pytest.approx(reference.swap_rate(value_dt, curve), rel=1e-10)


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
@pytest.mark.parametrize("value_dt", [Date(1, 1, 2024), Date(15, 8, 2024)])
@pytest.mark.parametrize("leg_type", [SwapTypes.PAY, SwapTypes.RECEIVE])
def test_cross_currency_swap_pv01_and_swap_rate_with_a_zero_coupon(
    swap_type, value_dt, leg_type
):
    # The annuity is a property of the schedule and not of the coupon
    effective_dt = Date(1, 1, 2024)
    curve = FlatDiscountCurve(value_dt, 0.04)
    args = _swap_args(effective_dt, fixed_leg_type=leg_type, fixed_cpn=0.0)
    swap = swap_type(**args)
    reference = IborSwap(**args)

    pv01 = swap.pv01(value_dt, curve)

    assert pv01 == pytest.approx(reference.pv01(value_dt, curve), rel=1e-10)
    assert pv01 == pytest.approx(
        swap_type(**{**args, "fixed_cpn": 0.02}).pv01(value_dt, curve), rel=1e-10
    )

    # The par rate is for a swap that has not started, as in IborSwap
    if value_dt == effective_dt:
        assert swap.swap_rate(value_dt, curve) == pytest.approx(
            reference.swap_rate(value_dt, curve), rel=1e-10
        )


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_seasoned_with_first_fixing_matches_ibor_swap(swap_type):
    effective_dt = Date(1, 1, 2024)
    value_dt = Date(15, 8, 2024)
    discount_curve = FlatDiscountCurve(value_dt, 0.04)
    index_curve = FlatDiscountCurve(value_dt, 0.05)
    swap = swap_type(**_swap_args(effective_dt, float_spread=0.002))
    reference = IborSwap(**_swap_args(effective_dt, float_spread=0.002))

    value = swap.value(value_dt, discount_curve, index_curve, first_fixing_rate=0.03)
    expected = reference.value(value_dt, discount_curve, index_curve, first_fixing_rate=0.03)

    assert value == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_seasoned_implied_first_rate_matches_ibor_swap(swap_type):
    # With the curves anchored at the effective date the first floating
    # rate is implied from the previous payment date onwards
    effective_dt = Date(1, 1, 2024)
    value_dt = Date(15, 8, 2024)
    discount_curve = FlatDiscountCurve(effective_dt, 0.04)
    index_curve = FlatDiscountCurve(effective_dt, 0.05)
    swap = swap_type(**_swap_args(effective_dt))
    reference = IborSwap(**_swap_args(effective_dt))

    value = swap.value(value_dt, discount_curve, index_curve)
    expected = reference.value(value_dt, discount_curve, index_curve)

    assert value == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_prints_after_valuation(swap_type, capsys):
    value_dt = Date(1, 1, 2024)
    curve = _build_curve(value_dt)
    swap = swap_type(**_swap_args(value_dt))
    swap.value(value_dt, curve, curve)

    swap.print_fixed_leg_pv()
    swap.print_float_leg_pv()
    swap.print_fixed_leg_flows()
    out = capsys.readouterr().out

    # Dates print in the library's current global format
    assert "not calculated" not in out
    assert str(Date(1, 7, 2025)) in out


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_rate_matches_valuation_date_when_curve_starts_earlier(swap_type):
    effective_dt = Date(3, 1, 2025)
    value_dt = Date(1, 1, 2025)
    early_anchor_dt = Date(1, 1, 2024)
    end_dt = Date(1, 1, 2031)

    # Both curves have identical 4% forward rates from value_dt onward; the
    # earlier curve only differs before value_dt (10% in 2024).
    df_val = np.exp(-0.10)
    df_end = df_val * np.exp(-0.04 * 6.0)
    curve_from_value_dt = DiscountCurve(
        value_dt, [value_dt, end_dt], [1.0, np.exp(-0.04 * 6.0)], InterpTypes.FLAT_FWD_RATES
    )
    curve_from_earlier = DiscountCurve(
        early_anchor_dt,
        [early_anchor_dt, value_dt, end_dt],
        [1.0, df_val, df_end],
        InterpTypes.FLAT_FWD_RATES,
    )

    swap = swap_type(**_swap_args(effective_dt))
    reference = IborSwap(**_swap_args(effective_dt))

    expected_rate = reference.swap_rate(value_dt, curve_from_value_dt)
    rate_early = swap.swap_rate(value_dt, curve_from_earlier)
    rate_value_dt = swap.swap_rate(value_dt, curve_from_value_dt)

    assert rate_early == pytest.approx(expected_rate, rel=1e-10)
    assert rate_value_dt == pytest.approx(expected_rate, rel=1e-10)

    par_swap = swap_type(**_swap_args(effective_dt, fixed_cpn=rate_early))
    pv = par_swap.value(value_dt, curve_from_earlier, curve_from_earlier)
    assert pv == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("swap_type", SWAP_TYPES)
def test_cross_currency_swap_rate_seasoned_when_curve_starts_before_value_dt(swap_type):
    effective_dt = Date(1, 1, 2025)
    value_dt = Date(15, 1, 2026)
    end_dt = Date(1, 1, 2031)

    df_val = np.exp(-0.10 * ((value_dt - effective_dt) / 365.0))
    df_end_rel = np.exp(-0.04 * ((end_dt - value_dt) / 365.0))

    curve_from_value_dt = DiscountCurve(
        value_dt,
        [value_dt, end_dt],
        [1.0, df_end_rel],
        InterpTypes.FLAT_FWD_RATES,
    )
    curve_from_earlier = DiscountCurve(
        effective_dt,
        [effective_dt, value_dt, end_dt],
        [1.0, df_val, df_val * df_end_rel],
        InterpTypes.FLAT_FWD_RATES,
    )

    swap = swap_type(**_swap_args(effective_dt, term_dt_or_tenor=end_dt))
    pv01 = swap.pv01(value_dt, curve_from_value_dt)
    expected_rate = (1.0 - df_end_rel) / pv01

    rate_value_dt = swap.swap_rate(value_dt, curve_from_value_dt)
    rate_early = swap.swap_rate(value_dt, curve_from_earlier)

    assert rate_value_dt == pytest.approx(expected_rate, rel=1e-10)
    assert rate_early == pytest.approx(expected_rate, rel=1e-10)
