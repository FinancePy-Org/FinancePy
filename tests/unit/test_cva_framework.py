from math import exp, inf, sqrt

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black import Black
from financepy.models.cva import (
    CollateralAgreement,
    CounterpartyValuationAdjustment,
    ExposureProfile,
    _first_to_default_probs,
)
from financepy.products.credit.cds import CDS
from financepy.products.rates.ibor_swap import IborSwap
from financepy.products.rates.ibor_swap_cva import IborSwapCVA
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes

START_DT = Date(3, 2, 2025)
RATE = 0.03
HAZARD_C = 0.02
HAZARD_I = 0.015
RECOVERY_C = 0.40
RECOVERY_I = 0.40


def flat_discount(rate=RATE, value_dt=START_DT):
    return FlatDiscountCurve(value_dt, rate)


def flat_survival(hazard, value_dt=START_DT):
    return FlatDiscountCurve(value_dt, hazard)


def annual_grid(years=3, start_dt=START_DT):
    return [start_dt.add_days(365 * y) for y in range(1, years + 1)]


def test_unilateral_cva_matches_closed_form_constant_exposure():
    # Constant undiscounted exposure E = 100 over 3 years on a daily grid
    # converges to (1 - R) * E * lambda / (lambda + r) * (1 - exp(-(lambda + r) * T)).
    exposure = 100.0
    t_mat = 3.0
    dts = [START_DT.add_days(d) for d in range(1, int(365 * t_mat) + 1)]
    ee = np.full(len(dts), exposure)

    engine = CounterpartyValuationAdjustment(RECOVERY_C)
    actual = engine.cva(START_DT, dts, ee, flat_discount(), flat_survival(HAZARD_C))

    analytic = (
        (1.0 - RECOVERY_C)
        * exposure
        * (HAZARD_C / (HAZARD_C + RATE))
        * (1.0 - exp(-(HAZARD_C + RATE) * t_mat))
    )
    assert actual == pytest.approx(analytic, rel=1e-3)


def test_bilateral_cva_matches_closed_form_first_to_default():
    # Independent constant hazard rates lambda_C, lambda_I, flat rate r,
    # constant EE and ENE over T years.
    ee_const = 100.0
    ene_const = 60.0
    t_mat = 3.0
    dts = [START_DT.add_days(d) for d in range(1, int(365 * t_mat) + 1)]
    ee = np.full(len(dts), ee_const)
    ene = np.full(len(dts), ene_const)

    engine = CounterpartyValuationAdjustment(RECOVERY_C, own_recovery_rate=RECOVERY_I)
    res = engine.bilateral_cva(
        START_DT,
        dts,
        ee,
        ene,
        flat_discount(),
        flat_survival(HAZARD_C),
        flat_survival(HAZARD_I),
    )

    denom = HAZARD_C + HAZARD_I + RATE
    factor = (1.0 - exp(-denom * t_mat)) / denom
    expected_cva = (1.0 - RECOVERY_C) * ee_const * HAZARD_C * factor
    expected_dva = (1.0 - RECOVERY_I) * ene_const * HAZARD_I * factor

    assert res["cva"] == pytest.approx(expected_cva, rel=1e-3)
    assert res["dva"] == pytest.approx(expected_dva, rel=1e-3)
    assert res["bcva"] == pytest.approx(expected_cva - expected_dva, rel=1e-3)


def test_agrees_exactly_with_ibor_swap_cva():
    swap = IborSwap(
        START_DT,
        "3Y",
        SwapTypes.PAY,
        0.03,
        FrequencyTypes.ANNUAL,
        DayCountTypes.THIRTY_E_360,
        1_000_000.0,
    )
    disc = FlatDiscountCurve(START_DT, 0.03, FrequencyTypes.ANNUAL)
    cds_contracts = [
        CDS(START_DT, tenor, spread)
        for tenor, spread in [("1Y", 0.01), ("3Y", 0.02), ("5Y", 0.025)]
    ]
    cds_curve = CDSCurve(START_DT, cds_contracts, disc, RECOVERY_C)
    model = Black(0.20)

    swap_cva = IborSwapCVA(swap, RECOVERY_C)
    dts, disc_exposures = swap_cva.expected_exposures(START_DT, disc, model)
    expected = swap_cva.value(START_DT, disc, cds_curve, model)

    engine = CounterpartyValuationAdjustment(RECOVERY_C)
    actual = engine.cva(START_DT, dts, disc_exposures, disc, cds_curve, discounted=True)
    assert actual == pytest.approx(expected, rel=1e-12)


def test_bilateral_symmetry_and_unilateral_limit():
    rng = np.random.default_rng(42)
    dts = annual_grid(5)
    mtm = rng.normal(loc=5.0, scale=25.0, size=(5000, len(dts)))

    disc = flat_discount()
    surv_c = flat_survival(0.03)
    surv_i = flat_survival(0.015)

    prof_a = ExposureProfile(START_DT, dts, mtm)
    prof_b = ExposureProfile(START_DT, dts, -mtm)

    res_a = CounterpartyValuationAdjustment(0.4, 0.3).value_profile(
        prof_a, disc, surv_c, surv_i
    )
    res_b = CounterpartyValuationAdjustment(0.3, 0.4).value_profile(
        prof_b, disc, surv_i, surv_c
    )

    assert res_a["cva"] == pytest.approx(res_b["dva"], rel=1e-12)
    assert res_a["dva"] == pytest.approx(res_b["cva"], rel=1e-12)
    assert res_a["bcva"] == pytest.approx(-res_b["bcva"], rel=1e-12)

    # Zero own hazard rate reduces bilateral CVA to unilateral CVA with DVA = 0
    zero_own = flat_survival(0.0)
    uni = CounterpartyValuationAdjustment(0.4).value_profile(prof_a, disc, surv_c)
    bi_zero = CounterpartyValuationAdjustment(0.4, 0.4).value_profile(
        prof_a, disc, surv_c, zero_own
    )
    assert bi_zero["cva"] == pytest.approx(uni["cva"], rel=1e-12)
    assert bi_zero["dva"] == 0.0
    assert bi_zero["bcva"] == pytest.approx(uni["cva"], rel=1e-12)

    # First-to-default conditioning makes bilateral CVA <= unilateral CVA
    assert res_a["cva"] < uni["cva"]


def test_netting_reduces_exposure_and_cancels_offsetting_trades():
    rng = np.random.default_rng(7)
    dts = annual_grid(4)
    trade_1 = rng.normal(loc=0.0, scale=100.0, size=(4000, len(dts)))
    trade_2 = rng.normal(loc=0.0, scale=100.0, size=(4000, len(dts)))

    netted = ExposureProfile(START_DT, dts, [trade_1, trade_2], netting=True)
    unnetted = ExposureProfile(START_DT, dts, [trade_1, trade_2], netting=False)

    assert np.all(netted.ee < unnetted.ee)
    assert np.all(netted.ene < unnetted.ene)

    disc = flat_discount()
    surv = flat_survival(HAZARD_C)
    engine = CounterpartyValuationAdjustment(RECOVERY_C)
    cva_net = engine.value_profile(netted, disc, surv)["cva"]
    cva_gross = engine.value_profile(unnetted, disc, surv)["cva"]
    cva_sum = (
        engine.value_profile(ExposureProfile(START_DT, dts, trade_1), disc, surv)["cva"]
        + engine.value_profile(ExposureProfile(START_DT, dts, trade_2), disc, surv)["cva"]
    )
    assert cva_gross == pytest.approx(cva_sum, rel=1e-12)
    assert cva_net < cva_gross

    # Exact offsetting trades cancel completely under netting
    offset = ExposureProfile(START_DT, dts, [trade_1, -trade_1], netting=True)
    assert np.all(offset.ee == 0.0)
    assert engine.value_profile(offset, disc, surv)["cva"] == 0.0


def test_collateral_agreement_limits_and_monotonicity():
    rng = np.random.default_rng(99)
    dts = annual_grid(4)
    mtm = rng.normal(loc=10.0, scale=50.0, size=(4000, len(dts)))
    disc = flat_discount()
    surv = flat_survival(HAZARD_C)
    engine = CounterpartyValuationAdjustment(RECOVERY_C)

    # Full collateralization (zero threshold, zero MTA, zero IA) eliminates exposure
    full_csa = CollateralAgreement(threshold=0.0)
    prof_full = ExposureProfile(START_DT, dts, mtm, collateral=full_csa)
    assert np.allclose(prof_full.ee, 0.0)
    assert np.allclose(prof_full.ene, 0.0)
    assert engine.value_profile(prof_full, disc, surv)["cva"] == 0.0

    # Infinite threshold equals uncollateralized
    no_csa = CollateralAgreement(threshold=inf)
    prof_inf = ExposureProfile(START_DT, dts, mtm, collateral=no_csa)
    prof_raw = ExposureProfile(START_DT, dts, mtm)
    assert np.allclose(prof_inf.ee, prof_raw.ee)

    # Lower threshold strictly lowers CVA
    cvas = [
        engine.value_profile(
            ExposureProfile(START_DT, dts, mtm, collateral=CollateralAgreement(threshold=h)),
            disc,
            surv,
        )["cva"]
        for h in [5.0, 20.0, 50.0, inf]
    ]
    assert np.all(np.diff(cvas) > 0.0)

    # Positive independent amount posted by counterparty reduces positive exposure
    prof_ia = ExposureProfile(
        START_DT,
        dts,
        mtm,
        collateral=CollateralAgreement(threshold=inf, independent_amount=25.0),
    )
    assert np.all(prof_ia.ee < prof_raw.ee)

    # Non-zero MTA leaves residual exposure above zero threshold
    csa_mta = CollateralAgreement(threshold=0.0, min_transfer_amount=10.0)
    prof_mta = ExposureProfile(START_DT, dts, mtm, collateral=csa_mta)
    assert np.all(prof_mta.ee > 0.0)
    assert np.all(prof_mta.ee < prof_raw.ee)


def test_exposure_metrics_pfe_epe_and_eepe():
    # Standard normal MtM at year 1 (scale 100) and decreasing scale 50 at year 2
    # so EE(1) > EE(2) and EEPE > EPE strictly.
    rng = np.random.default_rng(123)
    dts = annual_grid(2)
    mtm = np.column_stack(
        [rng.normal(0.0, 100.0, 20_000), rng.normal(0.0, 50.0, 20_000)]
    )
    profile = ExposureProfile(START_DT, dts, mtm)

    # E[max(sigma Z, 0)] = sigma / sqrt(2 * pi)
    expected_ee_1 = 100.0 / sqrt(2.0 * np.pi)
    expected_ee_2 = 50.0 / sqrt(2.0 * np.pi)
    assert profile.ee[0] == pytest.approx(expected_ee_1, rel=0.03)
    assert profile.ee[1] == pytest.approx(expected_ee_2, rel=0.03)

    # PFE increases with confidence level
    pfe_95 = profile.pfe(0.95)
    pfe_99 = profile.pfe(0.99)
    assert np.all(pfe_99 > pfe_95)
    assert np.all(pfe_95 > profile.ee)

    # Effective EE is non-decreasing and EEPE > EPE for declining EE
    eee = profile.effective_ee()
    assert eee[0] == profile.ee[0]
    assert eee[1] == profile.ee[0]
    assert profile.eepe() > profile.epe()
    assert profile.epe(horizon_dt=dts[0]) == pytest.approx(profile.ee[0], rel=1e-12)
    assert profile.eepe(horizon_dt=dts[0]) == pytest.approx(profile.ee[0], rel=1e-12)


def test_limiting_cases_and_input_validation():
    dts = annual_grid(2)
    mtm = np.ones((10, 2)) * 100.0
    disc = flat_discount()
    surv = flat_survival(HAZARD_C)

    # Zero hazard rate and full recovery give zero CVA
    assert CounterpartyValuationAdjustment(1.0).cva(START_DT, dts, [100.0, 100.0], disc, surv) == 0.0
    assert CounterpartyValuationAdjustment(0.4).cva(
        START_DT, dts, [100.0, 100.0], disc, flat_survival(0.0)
    ) == 0.0

    # Invalid recovery rates
    for bad_r in [-0.1, 1.1, float("nan")]:
        with pytest.raises(FinError, match="Recovery rate"):
            CounterpartyValuationAdjustment(bad_r)
        with pytest.raises(FinError, match="Own recovery rate"):
            CounterpartyValuationAdjustment(0.4, own_recovery_rate=bad_r)

    # DVA requires own_recovery_rate
    with pytest.raises(FinError, match="Own recovery rate"):
        CounterpartyValuationAdjustment(0.4).dva(START_DT, dts, [10.0, 10.0], disc, surv)

    # Collateral requires netting
    with pytest.raises(FinError, match="netting"):
        ExposureProfile(
            START_DT, dts, [mtm, mtm], netting=False, collateral=CollateralAgreement()
        )

    # Invalid collateral parameters
    with pytest.raises(FinError, match="Threshold"):
        CollateralAgreement(threshold=-1.0)
    with pytest.raises(FinError, match="Minimum transfer"):
        CollateralAgreement(min_transfer_amount=-1.0)

    # Invalid dates / shapes / quantile
    with pytest.raises(FinError, match="strictly increasing"):
        ExposureProfile(START_DT, [dts[1], dts[0]], mtm)
    with pytest.raises(FinError, match="after valuation"):
        ExposureProfile(START_DT, [START_DT, dts[0]], mtm)
    with pytest.raises(FinError, match="columns"):
        ExposureProfile(START_DT, dts, np.ones((10, 3)))
    with pytest.raises(FinError, match="Quantile"):
        ExposureProfile(START_DT, dts, mtm).pfe(1.0)

    # Mismatched curve anchor date
    later_dt = START_DT.add_days(1)
    with pytest.raises(FinError, match="anchor date"):
        CounterpartyValuationAdjustment(0.4).cva(
            later_dt, dts, [100.0, 100.0], flat_discount(value_dt=later_dt), surv
        )

    # Negative exposure vector rejected
    with pytest.raises(FinError, match="non-negative"):
        CounterpartyValuationAdjustment(0.4).cva(START_DT, dts, [100.0, -1.0], disc, surv)

    # String representations work cleanly
    assert "CollateralAgreement" in repr(CollateralAgreement())
    assert "ExposureProfile" in repr(ExposureProfile(START_DT, dts, mtm))
    assert "CounterpartyValuationAdjustment" in repr(CounterpartyValuationAdjustment(0.4))


########################################################################################
# First-to-default with competing hazard rates


def test_bilateral_single_period_counts_defaults_of_both_parties():
    """Equal 10% hazard rates, 40% recovery, exposure 100, no discounting and
    one one-year period: the counterparty defaults first with probability
    0.5 * (1 - exp(-0.2)), so CVA = 0.6 * 100 * 0.5 * (1 - exp(-0.2)) =
    5.438077. Weighting its marginal default probability by the survival of
    the other party to the end of the period gave 5.166400."""

    dts = [START_DT.add_days(365)]
    engine = CounterpartyValuationAdjustment(0.40, own_recovery_rate=0.40)
    res = engine.bilateral_cva(
        START_DT,
        dts,
        [100.0],
        [100.0],
        flat_discount(),
        flat_survival(0.10),
        flat_survival(0.10),
        discounted=True,
    )

    expected = 0.6 * 100.0 * 0.5 * (1.0 - exp(-0.2))
    assert expected == pytest.approx(5.438077, abs=1e-6)
    assert res["cva"] == pytest.approx(expected, abs=1e-9)
    assert res["dva"] == pytest.approx(expected, abs=1e-9)
    assert res["bcva"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("days_per_period", [1, 73, 365])
def test_bilateral_is_exact_on_any_grid_for_constant_hazards(days_per_period):
    """With constant hazard rates, constant exposures and no discounting,
    the first-to-default probabilities of each period add up to the
    continuous-time result, so the grid does not matter."""

    t_days = 3 * 365
    dts = [START_DT.add_days(d) for d in range(days_per_period, t_days + 1, days_per_period)]
    lambda_c, lambda_i = 0.05, 0.02
    engine = CounterpartyValuationAdjustment(0.40, own_recovery_rate=0.30)
    res = engine.bilateral_cva(
        START_DT,
        dts,
        np.full(len(dts), 100.0),
        np.full(len(dts), 60.0),
        flat_discount(),
        flat_survival(lambda_c),
        flat_survival(lambda_i),
        discounted=True,
    )

    total = lambda_c + lambda_i
    p_any = 1.0 - exp(-total * 3.0)
    assert res["cva"] == pytest.approx(0.6 * 100.0 * lambda_c / total * p_any, rel=1e-12)
    assert res["dva"] == pytest.approx(0.7 * 60.0 * lambda_i / total * p_any, rel=1e-12)


def test_first_to_default_probabilities_limiting_cases():
    # No default risk in the period
    assert _first_to_default_probs(0.9, 0.9, 0.8, 0.8) == (0.0, 0.0)
    # Only one party can default: it defaults first whenever it defaults
    p_c, p_i = _first_to_default_probs(0.9, 0.8, 0.7, 0.7)
    assert p_c == pytest.approx(0.7 * (0.9 - 0.8), abs=1e-15)
    assert p_i == 0.0
    # Certain default of the counterparty within the period
    p_c, p_i = _first_to_default_probs(0.5, 0.0, 1.0, 0.9)
    assert p_c == pytest.approx(0.5, abs=1e-15)
    assert p_i == 0.0
    # A party that has already defaulted for sure
    assert _first_to_default_probs(0.0, 0.0, 1.0, 0.9) == (0.0, 0.0)
    # The two probabilities add up to the probability of a first default
    p_c, p_i = _first_to_default_probs(0.9, 0.85, 0.95, 0.9)
    assert p_c + p_i == pytest.approx(0.9 * 0.95 - 0.85 * 0.9, abs=1e-15)
    assert p_c > p_i


########################################################################################
# Effective EE and EPE


def _deterministic_profile(values, days):
    dts = [START_DT.add_days(d) for d in days]
    mtm = np.tile(np.asarray(values, dtype=float), (3, 1))
    return ExposureProfile(START_DT, dts, mtm), dts


DAYS = [91, 182, 273, 365, 456, 547]
VALUES = [10.0, 30.0, 20.0, 15.0, 50.0, 60.0]


def test_basel_effective_ee_starts_from_current_exposure():
    profile, _ = _deterministic_profile(VALUES, DAYS)

    # The general measure starts from the first exposure date
    assert np.array_equal(profile.effective_ee(), [10.0, 30.0, 30.0, 30.0, 50.0, 60.0])
    # The Basel measure starts from the current exposure
    assert np.array_equal(profile.basel_effective_ee(40.0), [40.0] * 4 + [50.0, 60.0])
    assert np.array_equal(profile.basel_effective_ee(5.0), profile.effective_ee())

    with pytest.raises(FinError, match="Current exposure"):
        profile.basel_effective_ee(-1.0)


def test_basel_eepe_averages_over_the_first_year_or_to_maturity():
    profile, _ = _deterministic_profile(VALUES, DAYS)

    # First year only (3 Feb 2026 is the fourth exposure date)
    assert profile.basel_eepe(40.0) == pytest.approx(40.0, abs=1e-12)
    expected = (10.0 * 91 + 30.0 * 91 + 30.0 * 91 + 30.0 * 92) / 365
    assert profile.basel_eepe(5.0) == pytest.approx(expected, abs=1e-12)

    # Netting set maturing before one year: average to maturity, including
    # the partial period (182, 200] days with the value of day 273
    maturity_dt = START_DT.add_days(200)
    expected = (10.0 * 91 + 30.0 * 91 + 30.0 * 18) / 200
    assert profile.basel_eepe(5.0, maturity_dt) == pytest.approx(expected, abs=1e-12)

    # Without maturity_dt, a profile shorter than a year ends the horizon
    short, _ = _deterministic_profile(VALUES[:2], DAYS[:2])
    assert short.basel_eepe(5.0) == pytest.approx((10.0 * 91 + 30.0 * 91) / 182, abs=1e-12)

    # The general eepe averages over the whole profile by default
    eee = profile.effective_ee()
    weights = np.diff([0] + DAYS)
    assert profile.eepe() == pytest.approx(np.dot(eee, weights) / 547, abs=1e-12)


def test_time_average_includes_the_partial_period_to_the_horizon():
    profile, dts = _deterministic_profile(VALUES, DAYS)

    # 300 days: full periods to day 273, then 27 days of the day-365 value
    horizon_dt = START_DT.add_days(300)
    expected = (10.0 * 91 + 30.0 * 91 + 20.0 * 91 + 15.0 * 27) / 300
    assert profile.epe(horizon_dt) == pytest.approx(expected, abs=1e-12)

    # Within the first period the average is the first value
    assert profile.epe(START_DT.add_days(30)) == pytest.approx(10.0, abs=1e-12)
    # On an exposure date nothing of the next period is included
    assert profile.epe(dts[1]) == pytest.approx((10.0 * 91 + 30.0 * 91) / 182, abs=1e-12)

    with pytest.raises(FinError, match="after the last exposure date"):
        profile.epe(dts[-1].add_days(1))
    with pytest.raises(FinError, match="after the valuation date"):
        profile.epe(START_DT)


########################################################################################
# Incremental aggregation


def test_trades_are_aggregated_incrementally_from_any_iterable():
    rng = np.random.default_rng(11)
    dts = annual_grid(3)
    trades = [rng.normal(0.0, 50.0, size=(500, len(dts))) for _ in range(5)]

    for netting in (True, False):
        from_list = ExposureProfile(START_DT, dts, trades, netting=netting)
        from_generator = ExposureProfile(START_DT, dts, (t for t in trades), netting=netting)
        assert from_generator.num_trades == 5
        assert np.allclose(from_generator.positive_exposures, from_list.positive_exposures)
        assert np.allclose(from_generator.negative_exposures, from_list.negative_exposures)

    netted = ExposureProfile(START_DT, dts, trades)
    assert np.allclose(netted.positive_exposures, np.maximum(np.sum(trades, axis=0), 0.0))

    # The input arrays are not changed by the running sum
    copy_0 = trades[0].copy()
    ExposureProfile(START_DT, dts, trades)
    assert np.array_equal(trades[0], copy_0)

    with pytest.raises(FinError, match="cannot be empty"):
        ExposureProfile(START_DT, dts, (t for t in []))
    with pytest.raises(FinError, match="same shape"):
        ExposureProfile(START_DT, dts, [trades[0], trades[1][:10]])
