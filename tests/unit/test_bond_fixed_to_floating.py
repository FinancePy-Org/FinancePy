# Copyright (C) 2018-2026 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.ibor_single_curve import IborSingleCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.products.bonds.bond import Bond
from financepy.products.bonds.bond_embedded_option import BondEmbeddedOption
from financepy.products.bonds.bond_fixed_to_floating import BondFixedToFloating
from financepy.products.rates.ibor_swap import IborSwap
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes


def _build_non_flat_curve(value_dt: Date) -> IborSingleCurve:
    dc_type = DayCountTypes.THIRTY_E_360
    fixed_freq = FrequencyTypes.ANNUAL
    swaps = [
        IborSwap(value_dt, "1Y", SwapTypes.PAY, 0.030, fixed_freq, dc_type),
        IborSwap(value_dt, "2Y", SwapTypes.PAY, 0.034, fixed_freq, dc_type),
        IborSwap(value_dt, "5Y", SwapTypes.PAY, 0.040, fixed_freq, dc_type),
        IborSwap(value_dt, "10Y", SwapTypes.PAY, 0.045, fixed_freq, dc_type),
    ]
    return IborSingleCurve(value_dt, [], [], swaps)


def test_pure_fixed_limit_matches_bond_and_embedded_option():
    """When switch_dt == maturity_dt, BondFixedToFloating reduces to a standard
    fixed callable/puttable bond."""

    issue_dt = Date(15, 6, 2020)
    maturity_dt = Date(15, 6, 2025)
    settle_dt = Date(15, 6, 2022)
    coupon = 0.0525
    freq = FrequencyTypes.ANNUAL
    dc = DayCountTypes.ACT_ACT_ICMA

    curve = FlatDiscountCurve(settle_dt, 0.04, FrequencyTypes.CONTINUOUS)
    call_dts = [Date(15, 6, 2023), Date(15, 6, 2024)]
    call_prices = np.array([100.0, 100.0])

    f2f = BondFixedToFloating(
        issue_dt=issue_dt,
        switch_dt=maturity_dt,
        maturity_dt=maturity_dt,
        fixed_cpn=coupon,
        fixed_freq_type=freq,
        fixed_dc_type=dc,
        float_margin=0.0,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
        call_dts=call_dts,
        call_prices=call_prices,
    )

    bond = Bond(issue_dt, maturity_dt, coupon, freq, dc)
    emb = BondEmbeddedOption(
        issue_dt,
        maturity_dt,
        coupon,
        freq,
        dc,
        call_dts,
        call_prices,
        [],
        np.array([]),
    )

    assert np.isclose(
        f2f.dirty_price_from_curves(settle_dt, curve),
        bond.dirty_price_from_discount_curve(settle_dt, curve),
        atol=1e-10,
    )
    assert np.isclose(
        f2f.clean_price_from_curves(settle_dt, curve),
        bond.clean_price_from_discount_curve(settle_dt, curve),
        atol=1e-10,
    )

    # The pure values are the same. The callable values agree up to the
    # discretisation of the tree: BondFixedToFloating moves each exercise
    # price from its date to the nearest tree step with the forward discount
    # factor and exercises on the payment date (15 Jun 2024 is a Saturday),
    # while BondEmbeddedOption exercises at the nearest step. The difference
    # goes to zero as the number of steps grows.
    for model in [HWTree(0.01, 0.05, 60), BKTree(0.20, 0.05, 60), BDTTree(0.20, 60)]:
        v_f2f = f2f.value(settle_dt, curve, model)
        v_emb = emb.value(settle_dt, curve, model)
        assert np.isclose(v_f2f[0], v_emb[0], atol=0.03)
        assert np.isclose(v_f2f[1], v_emb[1], atol=1e-8)

    for model in [HWTree(0.01, 0.05, 1000), BDTTree(0.20, 1000)]:
        v_f2f = f2f.value(settle_dt, curve, model)
        v_emb = emb.value(settle_dt, curve, model)
        assert np.isclose(v_f2f[0], v_emb[0], atol=0.002)
        assert np.isclose(v_f2f[1], v_emb[1], atol=1e-8)


def test_pure_floating_limit_prices_at_par_and_matches_risky_analytical():
    """A pure floating bond (switch_dt == issue_dt) with zero margin prices at
    par on reset dates when credit_spread == 0, and at 100 * exp(-s * T) when
    discounted at a constant continuous credit spread s."""

    issue_dt = Date(15, 6, 2022)
    maturity_dt = Date(15, 6, 2027)
    settle_dt = issue_dt

    curve = _build_non_flat_curve(settle_dt)

    frn = BondFixedToFloating(
        issue_dt=issue_dt,
        switch_dt=issue_dt,
        maturity_dt=maturity_dt,
        fixed_cpn=0.0,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.THIRTY_E_360,
        float_margin=0.0,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
    )

    # Curve-based par check (exact on non-flat curve when payment dates align)
    dirty_curve = frn.dirty_price_from_curves(settle_dt, curve)
    assert np.isclose(dirty_curve, 100.0, atol=1e-2)

    # Tree-based par check (exact to machine precision on all three models)
    for model in [HWTree(0.01, 0.05, 60), BKTree(0.20, 0.05, 60), BDTTree(0.20, 60)]:
        v_opt, v_pure = frn.value(settle_dt, curve, model, credit_spread=0.0)
        assert np.isclose(v_opt, 100.0, atol=1e-10)
        assert np.isclose(v_pure, 100.0, atol=1e-10)

    # Single-period risky par floater: exact analytical PV = 100 * exp(-s * T)
    credit_spread = 0.015
    one_period_frn = BondFixedToFloating(
        issue_dt=issue_dt,
        switch_dt=issue_dt,
        maturity_dt=issue_dt.add_months(3),
        fixed_cpn=0.0,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.THIRTY_E_360,
        float_margin=0.0,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
    )
    t_one = (one_period_frn.payment_dts[-1] - settle_dt) / 365.0
    expected_one = 100.0 * np.exp(-credit_spread * t_one)
    _, v_one_risky = one_period_frn.value(
        settle_dt, curve, HWTree(0.01, 0.05, 40), credit_spread=credit_spread
    )
    assert np.isclose(v_one_risky, expected_one, atol=1e-10)

    # Multi-period risky par floater matches dual-curve analytical valuation
    flat_rf = FlatDiscountCurve(settle_dt, 0.04, FrequencyTypes.CONTINUOUS)
    flat_risky = FlatDiscountCurve(
        settle_dt, 0.04 + credit_spread, FrequencyTypes.CONTINUOUS
    )
    expected_multi_risky = frn.dirty_price_from_curves(settle_dt, flat_risky, flat_rf)
    _, v_pure_risky = frn.value(
        settle_dt, flat_rf, HWTree(0.01, 0.05, 160), credit_spread=credit_spread
    )
    assert np.isclose(v_pure_risky, expected_multi_risky, atol=0.02)


def test_tier1_callable_step_up_calls_at_switch_date():
    """When float_margin > credit_spread (step-up), the floating leg trades
    above par at switch_dt so the issuer rationally calls at par on switch_dt,
    making the callable bond equal in value to a fixed bond maturing at switch_dt."""

    issue_dt = Date(15, 6, 2020)
    switch_dt = Date(15, 6, 2025)
    maturity_dt = Date(15, 6, 2030)
    settle_dt = Date(15, 6, 2022)

    rf_rate = 0.035
    credit_spread = 0.010  # 100 bp
    float_margin = 0.025  # 250 bp step-up > 100 bp credit spread

    rf_curve = FlatDiscountCurve(settle_dt, rf_rate, FrequencyTypes.CONTINUOUS)
    risky_curve = FlatDiscountCurve(
        settle_dt, rf_rate + credit_spread, FrequencyTypes.CONTINUOUS
    )

    # Callable at par on switch_dt and every quarterly floating date thereafter
    call_dts = []
    dt = switch_dt
    while dt < maturity_dt:
        call_dts.append(dt)
        dt = dt.add_months(3)
    call_prices = np.full(len(call_dts), 100.0)

    tier1 = BondFixedToFloating(
        issue_dt=issue_dt,
        switch_dt=switch_dt,
        maturity_dt=maturity_dt,
        fixed_cpn=0.055,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.ACT_ACT_ICMA,
        float_margin=float_margin,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
        call_dts=call_dts,
        call_prices=call_prices,
    )

    # Short fixed bond maturing at switch_dt (exact value if called at switch_dt)
    short_fixed = Bond(
        issue_dt, switch_dt, 0.055, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.ACT_ACT_ICMA
    )
    expected_called_price = short_fixed.dirty_price_from_discount_curve(
        settle_dt, risky_curve
    )

    # Pure fixed-to-floating price from dual curves
    expected_pure_price = tier1.dirty_price_from_curves(
        settle_dt, risky_curve, rf_curve
    )

    model = HWTree(0.01, 0.05, 200)
    v_callable, v_pure = tier1.value(
        settle_dt, rf_curve, model, credit_spread=credit_spread
    )

    assert v_callable < v_pure
    assert np.isclose(v_callable, expected_called_price, atol=0.05)
    assert np.isclose(v_pure, expected_pure_price, atol=0.05)


def test_tier1_callable_extension_risk_when_credit_spread_exceeds_margin():
    """When credit_spread > float_margin, the floating leg trades below par at
    switch_dt so the issuer does NOT call and the bond extends to maturity."""

    issue_dt = Date(15, 6, 2020)
    switch_dt = Date(15, 6, 2025)
    maturity_dt = Date(15, 6, 2030)
    settle_dt = Date(15, 6, 2022)

    rf_rate = 0.035
    credit_spread = 0.030  # 300 bp > 100 bp margin -> trades below par
    float_margin = 0.010

    rf_curve = FlatDiscountCurve(settle_dt, rf_rate, FrequencyTypes.CONTINUOUS)

    call_dts = []
    dt = switch_dt
    while dt < maturity_dt:
        call_dts.append(dt)
        dt = dt.add_months(3)
    call_prices = np.full(len(call_dts), 100.0)

    tier1 = BondFixedToFloating(
        issue_dt=issue_dt,
        switch_dt=switch_dt,
        maturity_dt=maturity_dt,
        fixed_cpn=0.055,
        fixed_freq_type=FrequencyTypes.SEMI_ANNUAL,
        fixed_dc_type=DayCountTypes.ACT_ACT_ICMA,
        float_margin=float_margin,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.ACT_360,
        call_dts=call_dts,
        call_prices=call_prices,
    )

    model = HWTree(0.01, 0.05, 80)
    v_callable, v_pure = tier1.value(
        settle_dt, rf_curve, model, credit_spread=credit_spread
    )

    # Never called at any node -> callable price equals pure price
    assert np.isclose(v_callable, v_pure, atol=1e-8)


def test_option_bounds_and_volatility_monotonicity_across_models():
    """Verify call <= pure <= put, credit spread monotonicity, and volatility
    sensitivity when callable during the fixed period."""

    issue_dt = Date(1, 1, 2020)
    switch_dt = Date(1, 1, 2025)
    maturity_dt = Date(1, 1, 2028)
    settle_dt = Date(1, 1, 2022)
    curve = FlatDiscountCurve(settle_dt, 0.04, FrequencyTypes.CONTINUOUS)

    # Callable starting before switch_dt so rate volatility drives fixed-leg calls
    call_dts = [Date(1, 1, 2023), Date(1, 1, 2024), Date(1, 1, 2025)]
    call_prices = [100.0, 100.0, 100.0]

    callable_bond = BondFixedToFloating(
        issue_dt,
        switch_dt,
        maturity_dt,
        0.045,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        0.010,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
        call_dts=call_dts,
        call_prices=call_prices,
    )

    puttable_bond = BondFixedToFloating(
        issue_dt,
        switch_dt,
        maturity_dt,
        0.045,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        0.010,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
        put_dts=call_dts,
        put_prices=call_prices,
    )

    for model in [HWTree(0.015, 0.05, 60), BKTree(0.25, 0.05, 60), BDTTree(0.25, 60)]:
        v_call, v_pure_c = callable_bond.value(settle_dt, curve, model)
        v_put, v_pure_p = puttable_bond.value(settle_dt, curve, model)
        assert np.isclose(v_pure_c, v_pure_p, atol=1e-10)
        assert v_call < v_pure_c < v_put

    # Higher short-rate volatility reduces callable bond value
    v_low_vol, _ = callable_bond.value(settle_dt, curve, HWTree(0.005, 0.05, 60))
    v_high_vol, _ = callable_bond.value(settle_dt, curve, HWTree(0.020, 0.05, 60))
    assert v_high_vol < v_low_vol

    # Higher credit spread reduces both pure and callable prices
    v_call_s0, v_pure_s0 = callable_bond.value(
        settle_dt, curve, HWTree(0.01, 0.05, 60), credit_spread=0.005
    )
    v_call_s1, v_pure_s1 = callable_bond.value(
        settle_dt, curve, HWTree(0.01, 0.05, 60), credit_spread=0.025
    )
    assert v_pure_s1 < v_pure_s0
    assert v_call_s1 < v_call_s0


def test_seasoned_settlement_in_fixed_and_floating_periods():
    """Verify accrued interest, clean/dirty curve pricing, and tree valuation
    for seasoned settlement dates in both the fixed and floating periods."""

    issue_dt = Date(15, 6, 2020)
    switch_dt = Date(15, 6, 2024)
    maturity_dt = Date(15, 6, 2027)
    call_dts = [Date(15, 6, 2025), Date(15, 6, 2026)]
    call_prices = [100.0, 100.0]

    bond = BondFixedToFloating(
        issue_dt,
        switch_dt,
        maturity_dt,
        0.06,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        0.015,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
        call_dts=call_dts,
        call_prices=call_prices,
    )

    # 1. Mid-fixed period settlement
    settle_fixed = Date(15, 9, 2022)
    curve_fixed = FlatDiscountCurve(settle_fixed, 0.04, FrequencyTypes.CONTINUOUS)
    acc_fixed = bond.accrued_interest(settle_fixed)
    assert acc_fixed > 0.0
    dirty_f = bond.dirty_price_from_curves(settle_fixed, curve_fixed)
    clean_f = bond.clean_price_from_curves(settle_fixed, curve_fixed)
    assert np.isclose(dirty_f - clean_f, acc_fixed, atol=1e-10)

    # 2. Mid-floating period settlement with known next_float_cpn
    settle_float = Date(1, 8, 2025)
    curve_float = FlatDiscountCurve(settle_float, 0.04, FrequencyTypes.CONTINUOUS)
    next_cpn = 0.055
    acc_float = bond.accrued_interest(settle_float, next_float_cpn=next_cpn)
    assert acc_float > 0.0
    dirty_fl = bond.dirty_price_from_curves(
        settle_float, curve_float, next_float_cpn=next_cpn
    )
    clean_fl = bond.clean_price_from_curves(
        settle_float, curve_float, next_float_cpn=next_cpn
    )
    assert np.isclose(dirty_fl - clean_fl, acc_float, atol=1e-10)

    v_opt, v_pure = bond.value(
        settle_float, curve_float, HWTree(0.01, 0.05, 60), next_float_cpn=next_cpn
    )
    assert v_opt <= v_pure
    assert np.isclose(v_pure, dirty_fl, atol=0.10)

    # Accrued interest between floating coupon dates without next_float_cpn raises
    with pytest.raises(FinError):
        bond.accrued_interest(settle_float)


def test_validation_and_repr():
    issue_dt = Date(1, 1, 2020)
    switch_dt = Date(1, 1, 2025)
    maturity_dt = Date(1, 1, 2030)

    # Invalid date ordering
    with pytest.raises(FinError):
        BondFixedToFloating(
            maturity_dt,
            switch_dt,
            issue_dt,
            0.05,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            0.01,
            FrequencyTypes.QUARTERLY,
            DayCountTypes.ACT_360,
        )

    with pytest.raises(FinError):
        BondFixedToFloating(
            issue_dt,
            Date(1, 1, 2031),
            maturity_dt,
            0.05,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            0.01,
            FrequencyTypes.QUARTERLY,
            DayCountTypes.ACT_360,
        )

    # Call date after maturity
    with pytest.raises(FinError):
        BondFixedToFloating(
            issue_dt,
            switch_dt,
            maturity_dt,
            0.05,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            0.01,
            FrequencyTypes.QUARTERLY,
            DayCountTypes.ACT_360,
            call_dts=[Date(1, 1, 2031)],
            call_prices=[100.0],
        )

    # Non-increasing call dates
    with pytest.raises(FinError):
        BondFixedToFloating(
            issue_dt,
            switch_dt,
            maturity_dt,
            0.05,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            0.01,
            FrequencyTypes.QUARTERLY,
            DayCountTypes.ACT_360,
            call_dts=[Date(1, 1, 2026), Date(1, 1, 2025)],
            call_prices=[100.0, 100.0],
        )

    # Negative call price
    with pytest.raises(FinError):
        BondFixedToFloating(
            issue_dt,
            switch_dt,
            maturity_dt,
            0.05,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            0.01,
            FrequencyTypes.QUARTERLY,
            DayCountTypes.ACT_360,
            call_dts=[Date(1, 1, 2025)],
            call_prices=[-1.0],
        )

    # Mismatched call dates and prices
    with pytest.raises(FinError):
        BondFixedToFloating(
            issue_dt,
            switch_dt,
            maturity_dt,
            0.05,
            FrequencyTypes.ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            0.01,
            FrequencyTypes.QUARTERLY,
            DayCountTypes.ACT_360,
            call_dts=[Date(1, 1, 2025), Date(1, 1, 2026)],
            call_prices=[100.0],
        )

    bond = BondFixedToFloating(
        issue_dt,
        switch_dt,
        maturity_dt,
        0.05,
        FrequencyTypes.ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        0.02,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
        call_dts=[Date(1, 1, 2025)],
        call_prices=[100.0],
    )
    text = repr(bond)
    assert "BondFixedToFloating" in text
    assert "SWITCH DATE" in text
    assert "FLOAT MARGIN" in text


########################################################################################
# A bond whose coupon dates fall on weekends in some years (17 Aug 2025 is a Sunday,
# 17 Aug 2030 a Saturday), so that payment dates and accrual dates differ


def _weekend_bond(call_dts=None, fixed_cpn=0.042, float_margin=0.004):
    if call_dts is None:
        call_dts = [
            Date(17, 8, 2025),
            Date(17, 2, 2026),
            Date(17, 8, 2026),
            Date(17, 2, 2027),
            Date(17, 8, 2027),
            Date(17, 8, 2028),
            Date(17, 8, 2029),
            Date(17, 8, 2030),
        ]
    return BondFixedToFloating(
        Date(17, 8, 2023),
        Date(17, 8, 2027),
        Date(17, 8, 2032),
        fixed_cpn,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.THIRTY_E_360,
        float_margin,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
        call_dts=call_dts,
        call_prices=np.full(len(call_dts), 100.0),
    )


def _tree(model_type, num_time_steps):
    if model_type is HWTree:
        return HWTree(0.01, 0.05, num_time_steps)
    if model_type is BKTree:
        return BKTree(0.20, 0.05, num_time_steps)
    return BDTTree(0.20, num_time_steps)


def test_exercise_after_switch_must_be_on_a_floating_coupon_date():
    """The tree values a floating coupon at its reset, so a call between two
    floating coupon dates is rejected rather than mispriced."""

    with pytest.raises(FinError, match="inside a floating coupon period"):
        _weekend_bond(call_dts=[Date(17, 8, 2028), Date(1, 10, 2028)])

    # A floating coupon date, or its adjusted payment date, is accepted:
    # 17 Aug 2030 is a Saturday and pays on Monday 19 Aug 2030
    _weekend_bond(call_dts=[Date(17, 8, 2030)])
    bond = _weekend_bond(call_dts=[Date(19, 8, 2030)])
    settle_dt = Date(20, 9, 2024)
    times, dirty = bond._exercise_times_and_dirty_prices(
        settle_dt, bond.call_dts, bond.call_prices
    )
    assert times[0] == (Date(19, 8, 2030) - settle_dt) / 365.0
    assert dirty[0] == 100.0


def test_dirty_exercise_prices_use_contractual_accrued_interest():
    """For a seasoned bond, the amount paid on a call between coupon dates is
    the call price plus the accrued interest from the last coupon date, not
    from the settlement date. A call on a coupon date is placed at the
    coupon's payment date with no accrued interest."""

    call_dts = [Date(17, 11, 2024), Date(17, 8, 2025)]
    bond = _weekend_bond(call_dts=call_dts)
    settle_dt = Date(20, 9, 2024)

    times, dirty = bond._exercise_times_and_dirty_prices(
        settle_dt, bond.call_dts, bond.call_prices
    )

    # 3 months of the 4.2% coupon accrued since 17 Aug 2024 (30E/360)
    assert bond.accrued_interest(Date(17, 11, 2024)) == pytest.approx(1.05, abs=1e-12)
    assert dirty[0] == pytest.approx(101.05, abs=1e-12)
    assert times[0] == (Date(17, 11, 2024) - settle_dt) / 365.0

    # 17 Aug 2025 is a Sunday: the coupon is paid on Monday 18 Aug 2025
    assert dirty[1] == 100.0
    assert times[1] == (Date(18, 8, 2025) - settle_dt) / 365.0

    # A call at 80 on 17 Nov 2024 is exercised for sure, so the bond is worth
    # the dirty call price discounted from that date
    curve = _build_non_flat_curve(settle_dt)
    bond = BondFixedToFloating(
        Date(17, 8, 2023),
        Date(17, 8, 2027),
        Date(17, 8, 2032),
        0.042,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.THIRTY_E_360,
        0.004,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
        call_dts=[Date(17, 11, 2024)],
        call_prices=[80.0],
    )
    v_opt, _ = bond.value(settle_dt, curve, HWTree(0.01, 0.05, 200))
    df = curve.df(Date(17, 11, 2024)) / curve.df(settle_dt)
    assert v_opt == pytest.approx(81.05 * df, abs=1e-6)


@pytest.mark.parametrize("model_type", [HWTree, BKTree, BDTTree])
@pytest.mark.parametrize("num_time_steps", [50, 200])
def test_tree_pure_value_agrees_with_curve_price(model_type, num_time_steps):
    """With no options and no credit spread, the tree values the floating
    coupons on the same dates as dirty_price_from_curves: the reference rate
    over the unadjusted accrual dates, paid on the adjusted payment date. So
    the pure tree value equals the curve price on a non-flat curve, for any
    number of time steps, also for a settlement date between coupon dates."""

    bond = _weekend_bond()
    for settle_dt in (Date(20, 9, 2024), Date(2, 10, 2028)):
        curve = _build_non_flat_curve(settle_dt)
        expected = bond.dirty_price_from_curves(settle_dt, curve)
        _, v_pure = bond.value(settle_dt, curve, _tree(model_type, num_time_steps))
        assert v_pure == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("model_type", [HWTree, BKTree, BDTTree])
def test_callable_value_converges_on_non_flat_curve(model_type):
    """A bond with calls in both periods that are not certain to be
    exercised (the credit spread is above the margin) converges as the
    number of time steps grows."""

    bond = _weekend_bond()
    settle_dt = Date(20, 9, 2024)
    curve = _build_non_flat_curve(settle_dt)

    values = []
    for num_time_steps in (100, 200, 400, 800):
        v_opt, v_pure = bond.value(
            settle_dt, curve, _tree(model_type, num_time_steps), credit_spread=0.006
        )
        assert v_opt < v_pure - 0.05
        values.append(v_opt)

    assert max(values) - min(values) < 0.01
    assert abs(values[-1] - values[-2]) < 0.002


def test_tree_too_coarse_for_the_schedule_raises():
    """Quarterly floating periods on a tree with steps of more than half a
    year would overwrite each other, so the valuation raises."""

    bond = _weekend_bond(call_dts=[])
    settle_dt = Date(20, 9, 2024)
    curve = _build_non_flat_curve(settle_dt)
    with pytest.raises(FinError, match="Increase the number of tree time steps"):
        bond.value(settle_dt, curve, HWTree(0.01, 0.05, 10))
