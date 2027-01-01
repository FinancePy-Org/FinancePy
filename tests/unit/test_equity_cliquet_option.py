# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest
from financepy.utils.error import FinError
from financepy.models.bs_european_analytic import european_value

from financepy.utils.global_types import (
    OptionTypes,
    CliquetTypes,
    PaymentTimingTypes,
)
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_cliquet_option import EquityCliquetOption


@pytest.mark.parametrize("value_dt", [Date(4, 1, 2026), Date(1, 7, 2025)])
def test_cliquet_rejects_dates_before_first_reset(value_dt):
    """A pre-inception stock level must not be treated as an observed reset."""
    curve = FlatDiscountCurve(value_dt, .03)
    option = EquityCliquetOption(Date(5, 1, 2026), Date(4, 1, 2027), OptionTypes.EUROPEAN_CALL, FrequencyTypes.ANNUAL)
    with pytest.raises(FinError, match="before start date"):
        option.value(value_dt, 100.0, curve, curve, BlackScholes(.2))


def test_one_period_cliquet_at_inception_matches_vanilla():
    """At the first reset the observed stock sets the one-period strike."""
    start = Date(5, 1, 2026)
    expiry = Date(4, 1, 2027)
    option = EquityCliquetOption(start, expiry, OptionTypes.EUROPEAN_CALL, FrequencyTypes.ANNUAL)
    curve = FlatDiscountCurve(start, .03)
    dividend = FlatDiscountCurve(start, .01)
    expected = european_value(100.0, (expiry - start) / 365.0, 100.0, .03, .01, .2, OptionTypes.EUROPEAN_CALL.value)
    assert option.value(start, 100.0, curve, dividend, BlackScholes(.2)) == pytest.approx(expected)


def test_cliquet_period_in_progress_uses_reset_price():
    """Between resets the current period is struck at the stock price fixed on
    its reset date, not at today's stock price."""
    value_dt = Date(15, 3, 2024)
    reset_dt = Date(15, 4, 2024)
    reset_price = 100.0
    s0 = 120.0
    r, q, vol = 0.05, 0.02, 0.25
    curve = FlatDiscountCurve(value_dt, r)
    dividend = FlatDiscountCurve(value_dt, q)
    model = BlackScholes(vol)
    t = (reset_dt - value_dt) / 365.0
    call = OptionTypes.EUROPEAN_CALL

    option = EquityCliquetOption(Date(15, 1, 2024), Date(15, 1, 2025), call, FrequencyTypes.QUARTERLY)
    option.value(value_dt, s0, curve, dividend, model, current_reset_price=reset_price)
    expected = european_value(s0, t, reset_price, r, q, vol, call.value)
    assert option.v_options[0] == pytest.approx(expected)

    option = EquityCliquetOption(
        Date(15, 1, 2024), Date(15, 1, 2025), call, FrequencyTypes.QUARTERLY, payoff_type=CliquetTypes.RETURN
    )
    option.value(value_dt, s0, curve, dividend, model, current_reset_price=reset_price)
    assert option.v_options[0] == pytest.approx(expected / reset_price)

    option = EquityCliquetOption(
        Date(15, 1, 2024),
        Date(15, 1, 2025),
        call,
        FrequencyTypes.QUARTERLY,
        payoff_type=CliquetTypes.RETURN,
        local_cap=0.10,
    )
    option.value(value_dt, s0, curve, dividend, model, current_reset_price=reset_price)
    capped = european_value(s0, t, 1.10 * reset_price, r, q, vol, call.value)
    assert option.v_options[0] == pytest.approx((expected - capped) / reset_price)

    with pytest.raises(FinError, match="Current reset price is required"):
        option.value(value_dt, s0, curve, dividend, model)


def test_cliquet_theta_on_reset_date():
    """Theta values the cliquet one day after a reset date, when the period
    starting on that date is in progress and struck at the stock price."""
    start = Date(15, 1, 2024)
    curve = FlatDiscountCurve(start, 0.05)
    dividend = FlatDiscountCurve(start, 0.02)
    model = BlackScholes(0.25)
    option = EquityCliquetOption(
        start, Date(15, 1, 2025), OptionTypes.EUROPEAN_CALL, FrequencyTypes.QUARTERLY
    )

    theta = option.theta(start, 100.0, curve, dividend, model)
    expected = option.theta(start, 100.0, curve, dividend, model, current_reset_price=100.0)
    assert theta == pytest.approx(expected)


def _cliquet_paid_at_maturity(start_dt=Date(15, 1, 2024), **kwargs):
    return EquityCliquetOption(
        start_dt,
        Date(15, 1, 2025),
        kwargs.pop("opt_type", OptionTypes.EUROPEAN_CALL),
        FrequencyTypes.QUARTERLY,
        payoff_type=kwargs.pop("payoff_type", CliquetTypes.RETURN),
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        notional=1000.0,
        **kwargs,
    )


def test_cliquet_paid_at_maturity_includes_fixed_payoffs():
    """The payoffs of completed periods are owed until the final expiry date."""
    reset_dt = Date(15, 4, 2024)
    curve = FlatDiscountCurve(reset_dt, 0.05)
    dividend = FlatDiscountCurve(reset_dt, 0.02)
    model = BlackScholes(0.25)
    option = _cliquet_paid_at_maturity()

    value = option.value(reset_dt, 110.0, curve, dividend, model, fixed_payoff=0.10)

    # A cliquet that starts on the reset date has the same remaining periods
    remaining = _cliquet_paid_at_maturity(reset_dt).value(reset_dt, 110.0, curve, dividend, model)
    owed = 1000.0 * 0.10 * np.exp(-0.05 * (Date(15, 1, 2025) - reset_dt) / 365.0)
    assert value == pytest.approx(remaining + owed)

    with pytest.raises(FinError, match="Fixed payoff of the completed periods is required"):
        option.value(reset_dt, 110.0, curve, dividend, model)

    # Nothing is fixed before the first reset
    curve = FlatDiscountCurve(Date(15, 1, 2024), 0.05)
    option.value(Date(15, 1, 2024), 110.0, curve, curve, model)


@pytest.mark.parametrize("timing", list(PaymentTimingTypes))
def test_cliquet_is_worth_nothing_on_the_final_expiry_date(timing):
    """What is due on that date counts as paid, so theta the day before is the
    loss of the whole value."""
    expiry_dt = Date(15, 1, 2025)
    eve_dt = Date(14, 1, 2025)
    model = BlackScholes(0.25)
    option = EquityCliquetOption(
        Date(15, 1, 2024),
        expiry_dt,
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.QUARTERLY,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=timing,
        notional=1000.0,
    )
    kwargs = {"current_reset_price": 100.0, "fixed_payoff": 0.03}

    curve = FlatDiscountCurve(expiry_dt, 0.05)
    assert option.value(expiry_dt, 110.0, curve, curve, model, **kwargs) == 0.0

    curve = FlatDiscountCurve(eve_dt, 0.05)
    today = option.value(eve_dt, 110.0, curve, curve, model, **kwargs)
    fixed = 0.03 if timing == PaymentTimingTypes.MATURITY else 0.0
    assert today == pytest.approx(1000.0 * (0.10 + fixed), abs=0.05)
    assert option.theta(eve_dt, 110.0, curve, curve, model, **kwargs) == pytest.approx(-today * 365.0)


@pytest.mark.parametrize("payoff_type", list(CliquetTypes))
def test_cliquet_paid_periodically_has_no_fixed_payoffs(payoff_type):
    """Completed periods have been paid, so only the remaining ones count."""
    reset_dt = Date(15, 7, 2024)
    curve = FlatDiscountCurve(reset_dt, 0.05)
    dividend = FlatDiscountCurve(reset_dt, 0.02)
    model = BlackScholes(0.25)

    def value(start_dt, **kwargs):
        option = EquityCliquetOption(
            start_dt, Date(15, 1, 2025), OptionTypes.EUROPEAN_CALL, FrequencyTypes.QUARTERLY, payoff_type=payoff_type
        )
        return option.value(reset_dt, 110.0, curve, dividend, model, **kwargs)

    # Two forward start options, the second one in units of its own strike
    call, t1, t2 = OptionTypes.EUROPEAN_CALL.value, 92.0 / 365.0, 92.0 / 365.0
    first = european_value(1.0, t1, 1.0, 0.05, 0.02, 0.25, call)
    second = european_value(1.0, t2, 1.0, 0.05, 0.02, 0.25, call)
    if payoff_type == CliquetTypes.PRICE:
        expected = 110.0 * (first + np.exp(-0.02 * t1) * second)
    else:
        expected = first + np.exp(-0.05 * t1) * second

    assert value(Date(15, 1, 2024)) == pytest.approx(expected)
    assert value(Date(15, 1, 2024), fixed_payoff=0.10) == pytest.approx(expected)


@pytest.mark.parametrize("timing", list(PaymentTimingTypes))
@pytest.mark.parametrize("payoff_type", list(CliquetTypes))
def test_cliquet_on_curves_that_start_before_the_valuation_date(timing, payoff_type):
    """Values are as of the valuation date, whenever the curves start."""
    option = EquityCliquetOption(
        Date(15, 1, 2024),
        Date(15, 1, 2025),
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.QUARTERLY,
        payoff_type=payoff_type,
        payoff_timing_type=timing,
    )

    def results(value_dt, anchor_dt):
        curves = FlatDiscountCurve(anchor_dt, 0.05), FlatDiscountCurve(anchor_dt, 0.02)
        args = value_dt, 110.0, *curves, BlackScholes(0.25)
        kwargs = {"current_reset_price": 100.0, "fixed_payoff": 0.10}
        values = [option.value(*args, **kwargs), option.theta(*args, **kwargs)]
        if value_dt == option.start_dt:
            values.append(option.value_mc(*args, num_paths=1000).value)
        return values

    # At the start, in the middle of a period, and on the day before one ends
    for value_dt in (Date(15, 1, 2024), Date(15, 5, 2024), Date(14, 7, 2024)):
        assert results(value_dt, Date(1, 12, 2023)) == pytest.approx(results(value_dt, value_dt))


@pytest.mark.parametrize("value_dt, fixed", [(Date(14, 4, 2024), None), (Date(14, 7, 2024), 0.03)])
@pytest.mark.parametrize(
    "terms, payoff",
    [
        ({}, 0.10),
        ({"local_cap": 0.04}, 0.04),
        ({"payoff_type": CliquetTypes.PRICE}, 10.0),
        ({"opt_type": OptionTypes.EUROPEAN_PUT}, 0.0),
        ({"opt_type": OptionTypes.EUROPEAN_PUT, "local_floor": -0.02}, -0.02),
    ],
)
def test_cliquet_theta_when_a_period_ends_the_next_day(value_dt, fixed, terms, payoff):
    """The payoff of the period that ends is fixed the next day, not lost."""
    model = BlackScholes(0.25)
    option = _cliquet_paid_at_maturity(**terms)

    def value(dt, **kwargs):
        curve = FlatDiscountCurve(dt, 0.05)
        return option.value(dt, 110.0, curve, FlatDiscountCurve(dt, 0.02), model, **kwargs)

    today = value(value_dt, current_reset_price=100.0, fixed_payoff=fixed)
    tomorrow = value(value_dt.add_days(1), fixed_payoff=(fixed or 0.0) + payoff)

    theta = option.theta(
        value_dt,
        110.0,
        FlatDiscountCurve(value_dt, 0.05),
        FlatDiscountCurve(value_dt, 0.02),
        model,
        current_reset_price=100.0,
        fixed_payoff=fixed,
    )
    assert theta == pytest.approx((tomorrow - today) * 365.0)


########################################################################################


def assert_close(value, expected, tol=2.0e-3):
    assert np.isclose(value, expected, atol=tol), (
        f"value={value:.10f}, expected={expected:.10f}, " f"diff={value - expected:.10f}"
    )


def test_equity_cliquet_option():

    start_dt = Date(1, 1, 2014)
    final_expiry_dt = Date(1, 1, 2017)
    freq_type = FrequencyTypes.QUARTERLY
    opt_type = OptionTypes.EUROPEAN_CALL

    cliquet_option = EquityCliquetOption(start_dt, final_expiry_dt, opt_type, freq_type)

    value_dt = Date(1, 1, 2015)
    stock_price = 100.0
    volatility = 0.20
    interest_rate = 0.05
    dividend_yield = 0.02
    model = BlackScholes(volatility)
    discount_curve = FlatDiscountCurve(value_dt, interest_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

    v = cliquet_option.value(value_dt, stock_price, discount_curve, dividend_curve, model)

    # 12 quarterly forward-start options from 1 Jan 2015. The previous expected
    # value of 34.531 included a spurious one-day option (1 Jan to 2 Jan 2014)
    # produced by regenerating the schedule from its adjusted termination date.
    assert_close(v, 34.136)


def test_cliquet_validation_caps_and_floors():
    """Verify input validation for local and global caps/floors."""
    start = Date(1, 1, 2026)
    expiry = Date(1, 1, 2027)

    # local_floor > local_cap
    with pytest.raises(FinError, match="local_floor must be less than or equal to local_cap"):
        EquityCliquetOption(
            start,
            expiry,
            OptionTypes.EUROPEAN_CALL,
            FrequencyTypes.QUARTERLY,
            local_floor=0.05,
            local_cap=0.02,
        )

    # global_floor > global_cap
    with pytest.raises(FinError, match="global_floor must be less than or equal to global_cap"):
        EquityCliquetOption(
            start,
            expiry,
            OptionTypes.EUROPEAN_CALL,
            FrequencyTypes.QUARTERLY,
            payoff_timing_type=PaymentTimingTypes.MATURITY,
            global_floor=0.10,
            global_cap=0.05,
        )

    # global_floor with PERIODIC payment timing
    with pytest.raises(
        FinError,
        match="global_floor and global_cap are only supported when payoff_timing_type is PaymentTimingTypes.MATURITY",
    ):
        EquityCliquetOption(
            start,
            expiry,
            OptionTypes.EUROPEAN_CALL,
            FrequencyTypes.QUARTERLY,
            payoff_timing_type=PaymentTimingTypes.PERIODIC,
            global_floor=0.0,
        )

    # Analytical valuation does not support global floor
    cliquet_global = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.QUARTERLY,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        global_floor=0.0,
    )
    curve = FlatDiscountCurve(start, 0.05)
    model = BlackScholes(0.20)
    with pytest.raises(
        FinError,
        match="Analytical valuation does not support global floor or global cap",
    ):
        cliquet_global.value(start, 100.0, curve, curve, model)


def test_cliquet_local_floor_and_cap_call_analytic_vs_mc():
    """Verify analytical valuation matches Monte Carlo for a Call Cliquet with local floor and cap."""
    start = Date(1, 1, 2026)
    expiry = Date(1, 1, 2027)
    freq = FrequencyTypes.QUARTERLY

    curve = FlatDiscountCurve(start, 0.05)
    dividend = FlatDiscountCurve(start, 0.02)
    model = BlackScholes(0.20)
    stock_price = 100.0

    # Test both PERIODIC and MATURITY
    for timing in (PaymentTimingTypes.PERIODIC, PaymentTimingTypes.MATURITY):
        cliquet = EquityCliquetOption(
            start,
            expiry,
            OptionTypes.EUROPEAN_CALL,
            freq,
            payoff_type=CliquetTypes.RETURN,
            payoff_timing_type=timing,
            local_floor=-0.02,
            local_cap=0.05,
        )

        v_analytic = cliquet.value(start, stock_price, curve, dividend, model)
        mc_res = cliquet.value_mc(
            start,
            stock_price,
            curve,
            dividend,
            model,
            num_paths=200_000,
            seed=1234,
        )

        z_score = abs(v_analytic - mc_res.value) / mc_res.std_err
        assert z_score < 3.0, (
            f"Call timing {timing}: analytic={v_analytic:.6f}, "
            f"mc={mc_res.value:.6f}, z={z_score:.2f}"
        )


def test_cliquet_local_floor_and_cap_put_analytic_vs_mc():
    """Verify analytical valuation matches Monte Carlo for a Put Cliquet with local floor and cap."""
    start = Date(1, 1, 2026)
    expiry = Date(1, 1, 2027)
    freq = FrequencyTypes.QUARTERLY

    curve = FlatDiscountCurve(start, 0.05)
    dividend = FlatDiscountCurve(start, 0.02)
    model = BlackScholes(0.20)
    stock_price = 100.0

    cliquet = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_PUT,
        freq,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        local_floor=-0.01,
        local_cap=0.06,
    )

    v_analytic = cliquet.value(start, stock_price, curve, dividend, model)
    mc_res = cliquet.value_mc(
        start,
        stock_price,
        curve,
        dividend,
        model,
        num_paths=200_000,
        seed=5678,
    )

    z_score = abs(v_analytic - mc_res.value) / mc_res.std_err
    assert z_score < 3.0, (
        f"Put: analytic={v_analytic:.6f}, "
        f"mc={mc_res.value:.6f}, z={z_score:.2f}"
    )


def test_cliquet_globally_floored_locally_capped_mc():
    """Verify Globally Floored Locally Capped (GFLC) Cliquet Monte Carlo pricing."""
    start = Date(1, 1, 2026)
    expiry = Date(1, 1, 2027)
    freq = FrequencyTypes.MONTHLY

    curve = FlatDiscountCurve(start, 0.05)
    dividend = FlatDiscountCurve(start, 0.02)
    model = BlackScholes(0.20)
    stock_price = 100.0
    notional = 1_000_000.0

    # Contract specification from Issue #221:
    # 1Y maturity, monthly resets, local floor -2%, local cap +5%, global floor 0%
    cliquet_base = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        freq,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        notional=notional,
        local_floor=-0.02,
        local_cap=0.05,
        global_floor=0.0,
    )

    res_base = cliquet_base.value_mc(
        start, stock_price, curve, dividend, model, num_paths=100_000, seed=42
    )
    assert res_base.value > 0.0

    # With higher global floor (e.g. 2%), price must be strictly higher
    cliquet_higher_floor = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        freq,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        notional=notional,
        local_floor=-0.02,
        local_cap=0.05,
        global_floor=0.02,
    )
    res_higher_floor = cliquet_higher_floor.value_mc(
        start, stock_price, curve, dividend, model, num_paths=100_000, seed=42
    )
    assert res_higher_floor.value > res_base.value

    # With higher local cap (e.g. 8%), price must be strictly higher
    cliquet_higher_cap = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        freq,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        notional=notional,
        local_floor=-0.02,
        local_cap=0.08,
        global_floor=0.0,
    )
    res_higher_cap = cliquet_higher_cap.value_mc(
        start, stock_price, curve, dividend, model, num_paths=100_000, seed=42
    )
    assert res_higher_cap.value > res_base.value


def test_cliquet_repr_includes_caps_floors():
    """Verify that __repr__ includes local and global caps and floors."""
    start = Date(1, 1, 2026)
    expiry = Date(1, 1, 2027)
    cliquet = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.QUARTERLY,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        local_floor=-0.02,
        local_cap=0.05,
        global_floor=0.0,
        global_cap=0.20,
    )
    rep = repr(cliquet)
    print(rep)
    assert "LOCAL FLOOR" in rep
    assert "LOCAL CAP" in rep
    assert "GLOBAL FLOOR" in rep
    assert "GLOBAL CAP" in rep


def test_one_period_cliquet_with_cap_matches_bull_spread():
    """Verify 1-period capped call cliquet analytically matches an exact textbook bull call spread."""
    start = Date(5, 1, 2026)
    expiry = Date(4, 1, 2027)
    s0 = 100.0
    r = 0.03
    q = 0.01
    vol = 0.20
    t = (expiry - start) / 365.0

    curve = FlatDiscountCurve(start, r)
    dividend = FlatDiscountCurve(start, q)
    model = BlackScholes(vol)

    cliquet = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.ANNUAL,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        local_cap=0.10,
    )
    v_cliquet = cliquet.value(start, s0, curve, dividend, model)

    c_atm = european_value(s0, t, s0, r, q, vol, OptionTypes.EUROPEAN_CALL.value)
    c_otm = european_value(s0, t, 1.10 * s0, r, q, vol, OptionTypes.EUROPEAN_CALL.value)
    expected_spread = (c_atm - c_otm) / s0

    assert v_cliquet == pytest.approx(expected_spread, rel=1e-10)


def test_cliquet_high_cap_converges_to_uncapped():
    """Verify that as local_cap -> inf, capped cliquet value converges to uncapped cliquet value."""
    start = Date(1, 1, 2026)
    expiry = Date(1, 1, 2027)
    curve = FlatDiscountCurve(start, 0.05)
    dividend = FlatDiscountCurve(start, 0.02)
    model = BlackScholes(0.20)
    s0 = 100.0

    c_uncapped = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.QUARTERLY,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
    )
    v_uncapped = c_uncapped.value(start, s0, curve, dividend, model)

    c_high_cap = EquityCliquetOption(
        start,
        expiry,
        OptionTypes.EUROPEAN_CALL,
        FrequencyTypes.QUARTERLY,
        payoff_type=CliquetTypes.RETURN,
        payoff_timing_type=PaymentTimingTypes.MATURITY,
        local_cap=10.0,
    )
    v_high_cap = c_high_cap.value(start, s0, curve, dividend, model)

    assert v_high_cap == pytest.approx(v_uncapped, rel=1e-8)
