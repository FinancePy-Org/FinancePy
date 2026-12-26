from math import erf, exp, log, sqrt

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bachelier import Bachelier
from financepy.models.black import Black
from financepy.models.hw_tree import HWTree
from financepy.products.credit.cds import CDS
from financepy.products.rates.ibor_swap import IborSwap
from financepy.products.rates.ibor_swap_cva import IborSwapCVA
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes

ANNUAL = FrequencyTypes.ANNUAL
SEMI_ANNUAL = FrequencyTypes.SEMI_ANNUAL
QUARTERLY = FrequencyTypes.QUARTERLY
MONTHLY = FrequencyTypes.MONTHLY
PAY = SwapTypes.PAY
RECEIVE = SwapTypes.RECEIVE

# The payment dates 3 February 2026, 2027 and 2028 are weekdays and 365, 730
# and 1095 days after the start, so the times are 1, 2 and 3 years on ACT/365.
START_DT = Date(3, 2, 2025)
RATE = 0.03
VOL = 0.20
HAZARD = 0.02
RECOVERY = 0.40
MODEL = Black(VOL)


def flat_curve(value_dt=START_DT):
    # Discount factors of 1.03^-t
    return FlatDiscountCurve(value_dt, RATE, ANNUAL)


def survival_curve(hazard=HAZARD, value_dt=START_DT):
    # Survival probabilities of exp(-hazard x t)
    return FlatDiscountCurve(value_dt, hazard)


def make_swap(leg_type=PAY, cpn=0.03, notional=1_000_000.0, tenor="3Y", fixed_freq=ANNUAL, **kwargs):
    return IborSwap(START_DT, tenor, leg_type, cpn, fixed_freq, DayCountTypes.THIRTY_E_360, notional, **kwargs)


def cva(swap, recovery=RECOVERY, hazard=HAZARD, model=MODEL, freq_type=None):
    return IborSwapCVA(swap, recovery, freq_type).value(START_DT, flat_curve(), survival_curve(hazard), model)


def normal_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def swaption_by_hand(t_exp, pay_times, cpn, leg_type):
    """Black's formula for one year fixed periods, without the library."""
    annuity = sum(1.03**-t for t in pay_times if t > t_exp)
    fwd = (1.03**-t_exp - 1.03 ** -pay_times[-1]) / annuity
    std = VOL * sqrt(t_exp)
    d1 = log(fwd / cpn) / std + 0.5 * std
    d2 = d1 - std
    if leg_type == PAY:
        return 1_000_000.0 * annuity * (fwd * normal_cdf(d1) - cpn * normal_cdf(d2))
    return 1_000_000.0 * annuity * (cpn * normal_cdf(-d2) - fwd * normal_cdf(-d1))


def cva_by_hand(pay_times, cpn, leg_type):
    total = 0.0
    prev_t = 0.0
    for t in pay_times[:-1]:
        default_prob = exp(-HAZARD * prev_t) - exp(-HAZARD * t)
        total += (1.0 - RECOVERY) * default_prob * swaption_by_hand(t, pay_times, cpn, leg_type)
        prev_t = t
    return total


def test_worked_example():
    # Discount factors 0.970874, 0.942596 and 0.915142.
    #
    # Year 1: annuity 1.857738, forward rate 3%, d1 = 0.1, so the swaption is
    # 1,000,000 x 1.857738 x 0.03 x (2 N(0.1) - 1 = 0.0796557) = 4,439.38.
    # Year 2: annuity 0.915142, forward rate 3%, d1 = 0.1414214, so it is
    # 1,000,000 x 0.915142 x 0.03 x 0.1124629 = 3,087.58.
    # Year 3: nothing is left.
    #
    # Default probabilities 1 - 0.9801987 = 0.0198013 and
    # 0.9801987 - 0.9607894 = 0.0194092.
    #
    # CVA = 0.6 x (0.0198013 x 4,439.38 + 0.0194092 x 3,087.58)
    #     = 52.74 + 35.96 = 88.70
    dts, exposures = IborSwapCVA(make_swap(), RECOVERY).expected_exposures(START_DT, flat_curve(), MODEL)

    assert dts == [Date(3, 2, 2026), Date(3, 2, 2027)]
    # The normal distribution of the library is accurate to 7.5e-8
    assert exposures == pytest.approx([4439.3802, 3087.5850], abs=0.02)
    assert cva(make_swap()) == pytest.approx(88.69997, abs=1e-3)


@pytest.mark.parametrize("leg_type", [PAY, RECEIVE])
@pytest.mark.parametrize("cpn", [0.02, 0.03, 0.045])
def test_in_and_out_of_the_money(leg_type, cpn):
    expected = cva_by_hand([1.0, 2.0, 3.0], cpn, leg_type)
    assert cva(make_swap(leg_type, cpn)) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("leg_type", [PAY, RECEIVE])
def test_valuation_inside_the_life_of_the_swap(leg_type):
    # 1 July 2026 is 217 days before 3 February 2027. The payment of 2026 is
    # in the past. No fixing is needed as the next exposure is on the payment
    # date, on which the floating rate is set again.
    value_dt = Date(1, 7, 2026)
    pay_times = [217.0 / 365.0, 582.0 / 365.0]
    expected = cva_by_hand(pay_times, 0.035, leg_type)
    actual = IborSwapCVA(make_swap(leg_type, 0.035), RECOVERY).value(
        value_dt, flat_curve(value_dt), survival_curve(value_dt=value_dt), MODEL
    )
    assert expected > 1.0
    assert actual == pytest.approx(expected, abs=1e-3)


def test_uses_the_survival_probabilities_of_a_cds_curve():
    contracts = [
        CDS(START_DT, tenor, spread) for tenor, spread in [("1Y", 0.01), ("3Y", 0.02), ("5Y", 0.025)]
    ]
    cds_curve = CDSCurve(START_DT, contracts, flat_curve(), RECOVERY)
    q1 = cds_curve.survival_prob(Date(3, 2, 2026))
    q2 = cds_curve.survival_prob(Date(3, 2, 2027))
    pay_times = [1.0, 2.0, 3.0]
    expected = (1.0 - RECOVERY) * (
        (1.0 - q1) * swaption_by_hand(1.0, pay_times, 0.03, PAY)
        + (q1 - q2) * swaption_by_hand(2.0, pay_times, 0.03, PAY)
    )
    actual = IborSwapCVA(make_swap(), RECOVERY).value(START_DT, flat_curve(), cds_curve, MODEL)

    # The credit triangle puts the first year's default probability near 1.7%
    assert 0.012 < 1.0 - q1 < 0.022
    assert q2 < q1
    assert actual == pytest.approx(expected, abs=1e-3)


def test_no_default_risk_and_full_recovery_give_zero():
    assert cva(make_swap(), hazard=0.0) == 0.0
    assert cva(make_swap(), recovery=1.0) == 0.0


def test_scales_with_notional_and_loss_given_default():
    base = cva(make_swap())
    assert cva(make_swap(notional=2_500_000.0)) == pytest.approx(2.5 * base, rel=1e-12)
    assert cva(make_swap(), recovery=0.0) == pytest.approx(base / 0.6, rel=1e-12)


def test_rises_with_hazard_rate_and_volatility():
    by_hazard = [cva(make_swap(), hazard=h) for h in [0.005, 0.01, 0.02, 0.05]]
    by_vol = [cva(make_swap(), model=Black(v)) for v in [0.05, 0.10, 0.20, 0.40]]
    assert np.all(np.diff(by_hazard) > 1.0)
    assert np.all(np.diff(by_vol) > 1.0)


def remaining_value(swap, dt, df):
    """Value today to the payer of all payments after dt, from the dates and
    accrual factors of the legs."""
    float_leg, fixed_leg = swap.float_leg, swap.fixed_leg
    value = 0.0
    for start_dt, end_dt, alpha in zip(float_leg.start_accrued_dts, float_leg.payment_dts, float_leg.year_fracs):
        if end_dt > dt:
            value += df(start_dt) - df(end_dt) + float_leg.spread * alpha * df(end_dt)
    for payment_dt, alpha in zip(fixed_leg.payment_dts, fixed_leg.year_fracs):
        if payment_dt > dt:
            value -= fixed_leg.cpn * alpha * df(payment_dt)
    return value * fixed_leg.notional


@pytest.mark.parametrize(
    "swap_args",
    [
        {},
        {"float_freq_type": SEMI_ANNUAL, "float_spread": 0.002},
        {"fixed_freq": SEMI_ANNUAL, "tenor": "30M"},
        # Month ends. Without the rule the payment of 31 October is on the 30th
        {"fixed_freq": SEMI_ANNUAL, "tenor": Date(30, 4, 2027), "end_of_month": True},
    ],
)
@pytest.mark.parametrize("freq_type", [None, QUARTERLY, MONTHLY])
@pytest.mark.parametrize("value_dt", [Date(15, 11, 2024), START_DT])
def test_payer_less_receiver_is_the_expected_forward_value(swap_args, freq_type, value_dt):
    # Call less put is the forward, on each grid date and so for the CVA. The
    # curve is not flat. The first valuation date is before the swap starts.
    years = [0.5, 1.0, 2.0, 4.0]
    dfs = np.exp(-np.array([0.02, 0.025, 0.035, 0.04]) * years)
    discount_curve = DiscountCurve(value_dt, value_dt.add_years(years), dfs)
    credit_curve = survival_curve(value_dt=value_dt)

    payer = make_swap(PAY, 0.03, **swap_args)
    receiver = make_swap(RECEIVE, 0.03, **swap_args)
    payer_cva = IborSwapCVA(payer, RECOVERY, freq_type)
    receiver_cva = IborSwapCVA(receiver, RECOVERY, freq_type)

    dts, payer_exposures = payer_cva.expected_exposures(value_dt, discount_curve, MODEL)
    _, receiver_exposures = receiver_cva.expected_exposures(value_dt, discount_curve, MODEL)
    fwd_values = [remaining_value(payer, dt, discount_curve.df) for dt in dts]

    assert (START_DT in dts) == (value_dt < START_DT)
    if freq_type is None:
        assert [dt for dt in dts if dt > START_DT] == payer.fixed_leg.payment_dts[:-1]

    assert np.subtract(payer_exposures, receiver_exposures) == pytest.approx(fwd_values, abs=1e-6)

    qs = [1.0] + [exp(-HAZARD * (dt - value_dt) / 365.0) for dt in dts]
    expected = (1.0 - RECOVERY) * np.dot(-np.diff(qs), fwd_values)
    actual = payer_cva.value(value_dt, discount_curve, credit_curve, MODEL)
    actual -= receiver_cva.value(value_dt, discount_curve, credit_curve, MODEL)
    assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("leg_type, cpn", [(PAY, 0.01), (RECEIVE, 0.05)])
def test_finer_grid_converges(leg_type, cpn):
    # With no volatility the exposure is the forward value of the remaining
    # payments, which can be summed over each day of the swap.
    swap = make_swap(leg_type, cpn)
    sign = 1.0 if leg_type == PAY else -1.0
    limit = 0.0
    for days in range(1, 1095):
        default_prob = exp(-HAZARD * (days - 1) / 365.0) - exp(-HAZARD * days / 365.0)
        value = remaining_value(swap, START_DT.add_days(days), flat_curve().df)
        limit += (1.0 - RECOVERY) * default_prob * max(sign * value, 0.0)

    freqs = [ANNUAL, SEMI_ANNUAL, QUARTERLY, MONTHLY]
    errors = [abs(cva(swap, model=Black(0.0), freq_type=f) / limit - 1.0) for f in freqs]

    assert np.all(np.diff(errors) < 0.0)
    assert errors[0] > 0.10
    assert errors[-1] < 0.07


@pytest.mark.parametrize("leg_type", [PAY, RECEIVE])
def test_matches_a_simulation_of_rates_and_default(leg_type):
    # A swap with an annual fixed and a quarterly floating leg on a quarterly
    # grid. Default times are drawn from an exponential distribution and moved
    # to the end of the quarter. The swap is then valued from its payments in
    # the Hull-White model. In the forward measure of the default date t the
    # price of a zero coupon bond is
    #
    #   P(t,T) = P(0,T) / P(0,t) x exp(-B s Z - B^2 s^2 / 2),
    #
    # B = (1 - exp(-a (T - t))) / a, s^2 = sigma^2 (1 - exp(-2 a t)) / (2 a).
    #
    # The remaining swap on a floating payment date is worth 1 - P(t,T_n) less
    # the fixed coupons in full, with the part that has already accrued. If
    # that part is left out the values are about 133 and 136, not 48 and 427.
    sigma, a, hazard, num_paths = 0.008, 0.05, 0.02, 2_000_000
    swap = make_swap(leg_type, 0.0304545)
    curve = FlatDiscountCurve(START_DT, 0.03)

    rng = np.random.default_rng(1234)
    default_times = rng.exponential(1.0 / hazard, num_paths)
    z = rng.standard_normal(num_paths)

    grid_dts = swap.float_leg.payment_dts
    grid_times = np.array([(dt - START_DT) / 365.0 for dt in grid_dts])
    pay_times = [1.0, 2.0, 3.0]
    period = np.searchsorted(grid_times, default_times)
    losses = np.zeros(num_paths)

    for i, t in enumerate(grid_times[:-1]):
        paths = period == i
        std = sigma * sqrt((1.0 - exp(-2.0 * a * t)) / (2.0 * a))
        value = np.ones(np.sum(paths))
        for pay_time in pay_times:
            if pay_time > t + 1e-9:
                b = (1.0 - exp(-a * (pay_time - t))) / a
                bond = np.exp(-0.03 * (pay_time - t) - b * std * z[paths] - 0.5 * (b * std) ** 2)
                value -= (0.0304545 + (pay_time == 3.0)) * bond
        if leg_type == RECEIVE:
            value = -value
        losses[paths] = 0.6 * 1_000_000.0 * exp(-0.03 * t) * np.maximum(value, 0.0)

    std_err = np.std(losses) / sqrt(num_paths)
    actual = IborSwapCVA(swap, 0.4, QUARTERLY).value(START_DT, curve, survival_curve(hazard), HWTree(sigma, a))

    assert std_err < 0.02 * np.mean(losses)
    assert actual == pytest.approx(np.mean(losses), abs=4.0 * std_err)


def test_first_fixing_rate():
    # Fixed payments every quarter and floating ones every year. The rate paid
    # on 3 February 2026 was set before the valuation date, 1 April 2025.
    value_dt = Date(1, 4, 2025)
    curve = flat_curve(value_dt)
    model = Bachelier(0.006)
    args = {"fixed_freq": QUARTERLY, "float_freq_type": ANNUAL, "float_dc_type": DayCountTypes.THIRTY_E_360}
    payer = IborSwapCVA(make_swap(PAY, **args), RECOVERY)
    receiver = IborSwapCVA(make_swap(RECEIVE, **args), RECOVERY)

    with pytest.raises(FinError, match="First fixing rate required"):
        payer.expected_exposures(value_dt, curve, model)

    # The payer is owed nine months of floating rate just before the end, which
    # is a negative fixed rate on the last three months.
    with pytest.raises(FinError, match="negative fixed rate"):
        payer.expected_exposures(value_dt, curve, MODEL, 0.05)

    dts, payer_exposures = payer.expected_exposures(value_dt, curve, model, 0.05)
    _, receiver_exposures = receiver.expected_exposures(value_dt, curve, model, 0.05)

    def fwd_value(dt):
        # Three annual floating payments of which the first is 5%
        value = 0.05 * curve.df(Date(3, 2, 2026)) if dt < Date(3, 2, 2026) else 0.0
        for start_dt, end_dt in [(Date(3, 2, 2026), Date(3, 2, 2027)), (Date(3, 2, 2027), Date(3, 2, 2028))]:
            value += curve.df(start_dt) - curve.df(end_dt) if dt < end_dt else 0.0
        fixed_leg = payer.swap.fixed_leg
        for payment_dt, alpha in zip(fixed_leg.payment_dts, fixed_leg.year_fracs):
            value -= 0.03 * alpha * curve.df(payment_dt) if dt < payment_dt else 0.0
        return 1_000_000.0 * value

    assert len(dts) == 11
    expected = [fwd_value(dt) for dt in dts]
    assert np.subtract(payer_exposures, receiver_exposures) == pytest.approx(expected, abs=1e-6)


def test_the_swap_is_not_changed():
    swap = make_swap()
    swap.value(START_DT, flat_curve())
    before = list(swap.fixed_leg.payment_pvs), list(swap.float_leg.payment_pvs)
    cva(swap)
    assert (swap.fixed_leg.payment_pvs, swap.float_leg.payment_pvs) == before


def test_input_errors():
    swap = make_swap()

    for recovery in [-0.1, 1.1, float("nan")]:
        with pytest.raises(FinError, match="Recovery rate"):
            IborSwapCVA(swap, recovery)

    with pytest.raises(FinError, match="Notional"):
        IborSwapCVA(make_swap(notional=-1_000_000.0), RECOVERY)

    with pytest.raises(FinError):
        IborSwapCVA("swap", RECOVERY)

    product = IborSwapCVA(swap, RECOVERY)
    later_dt = START_DT.add_days(1)

    # Either curve on another date than the valuation
    with pytest.raises(FinError, match="anchor date"):
        product.value(later_dt, flat_curve(later_dt), survival_curve(), MODEL)

    with pytest.raises(FinError, match="anchor date"):
        product.value(later_dt, flat_curve(), survival_curve(value_dt=later_dt), MODEL)

    for value_dt in [Date(3, 2, 2028), Date(4, 2, 2028)]:
        with pytest.raises(FinError, match="matured"):
            product.value(value_dt, flat_curve(value_dt), survival_curve(value_dt=value_dt), MODEL)
