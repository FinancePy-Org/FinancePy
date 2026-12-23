from math import erf, exp, log, sqrt

import numpy as np
import pytest

from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import DigitalOptionTypes, OptionTypes
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_digital_option import EquityDigitalOption
from financepy.products.equity.equity_range_note import EquityRangeNote

START_DT = Date(1, 2, 2021)
MATURITY_DT = Date(1, 2, 2023)
S0 = 100.0
DISCOUNT_CURVE = FlatDiscountCurve(START_DT, 0.05)
DIVIDEND_CURVE = FlatDiscountCurve(START_DT, 0.02)
MODEL = BlackScholes(0.25)


def note(lower=90.0, upper=115.0, **kwargs):
    return EquityRangeNote(START_DT, MATURITY_DT, FrequencyTypes.QUARTERLY, 0.08, lower, upper, **kwargs)


def value(product, model=MODEL):
    return product.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, model)


def normal_cdf(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def test_worked_example():
    # Good Friday (2 April) and Easter Monday (5 April) 2021 are holidays in
    # London, so the note from Wednesday 31 March to Thursday 8 April observes
    # the stock on 1, 6, 7 and 8 April: 1, 6, 7 and 8 days after the start.
    # The coupon is paid on day 8 for 8 days on ACT/365.
    start_dt = Date(31, 3, 2021)
    product = EquityRangeNote(
        start_dt,
        Date(8, 4, 2021),
        FrequencyTypes.QUARTERLY,
        coupon=0.10,
        lower_bound=98.0,
        upper_bound=103.0,
        notional=1_000_000.0,
        calendar_type=CalendarTypes.LONDON,
    )
    r, q, vol = 0.05, 0.02, 0.25

    prob_in_range = 0.0
    for days in (1, 6, 7, 8):
        t = days / 365.0
        mean = log(100.0) + (r - q - 0.5 * vol**2) * t
        std = vol * sqrt(t)
        prob_in_range += normal_cdf((log(103.0) - mean) / std) - normal_cdf((log(98.0) - mean) / std)

    expected = 1_000_000.0 * (1.0 + 0.10 * 8.0 / 365.0 * prob_in_range / 4.0) * exp(-r * 8.0 / 365.0)

    actual = product.value(
        start_dt, 100.0, FlatDiscountCurve(start_dt, r), FlatDiscountCurve(start_dt, q), BlackScholes(vol)
    )
    assert product.observation_dts == [[Date(1, 4, 2021), Date(6, 4, 2021), Date(7, 4, 2021), Date(8, 4, 2021)]]
    # The library's normal distribution is a polynomial, accurate to 7.5e-8. A
    # date uses it twice, on a full coupon of 2,192, so the error is below 4e-4.
    assert actual == pytest.approx(expected, abs=4e-4)


@pytest.mark.parametrize(
    "calendar_type, num_dts",
    # 31 March to 8 April 2021: 8 calendar days, 6 weekdays, 4 London business days
    [(CalendarTypes.NONE, 8), (CalendarTypes.WEEKEND, 6), (CalendarTypes.LONDON, 4)],
)
def test_observation_dates_follow_the_calendar(calendar_type, num_dts):
    product = EquityRangeNote(
        Date(31, 3, 2021), Date(8, 4, 2021), FrequencyTypes.QUARTERLY, 0.1, 98.0, 103.0, calendar_type=calendar_type
    )
    assert [len(dts) for dts in product.observation_dts] == [num_dts]


def test_no_bounds_is_a_fixed_coupon_bond():
    # 1 May 2021, 1 August 2021 and 1 May 2022 fall on a weekend, so those
    # coupons accrue to the next Monday and are paid on it.
    product = note(None, None)
    pay_dts = [
        Date(3, 5, 2021),
        Date(2, 8, 2021),
        Date(1, 11, 2021),
        Date(1, 2, 2022),
        Date(2, 5, 2022),
        Date(1, 8, 2022),
        Date(1, 11, 2022),
        Date(1, 2, 2023),
    ]
    days = [dt - START_DT for dt in pay_dts]
    dfs = [exp(-0.05 * d / 365.0) for d in days]
    accrued = [(d - d_prev) / 365.0 for d_prev, d in zip([0] + days[:-1], days)]
    bond = dfs[-1] + 0.08 * sum(a * df for a, df in zip(accrued, dfs))

    assert product.payment_dts == pay_dts
    assert value(product) == pytest.approx(bond, abs=1e-12)
    assert value(note(1e-6, 1e6)) == pytest.approx(bond, abs=1e-12)


def test_range_out_of_reach_pays_the_principal_only():
    principal = exp(-0.05 * 730.0 / 365.0)
    assert value(note(1e5, 1e6)) == pytest.approx(principal, abs=1e-12)
    assert value(note(None, 1e-3)) == pytest.approx(principal, abs=1e-12)
    assert value(note(1e5, None)) == pytest.approx(principal, abs=1e-12)


def test_adjacent_ranges_add_up():
    # The coupons add up, and each note also repays the principal
    principal = exp(-0.05 * 730.0 / 365.0)
    coupons = [value(note(*bounds)) - principal for bounds in [(None, 90.0), (90.0, 115.0), (115.0, None)]]
    assert min(coupons) > 0.01
    assert sum(coupons) == pytest.approx(value(note(None, None)) - principal, abs=1e-12)


def test_matches_a_strip_of_digital_options():
    # A digital option pays on its observation date, so each one is moved to
    # the coupon payment date. Rates and dividends are not flat.
    years = [0.5, 1.0, 2.0, 3.0]
    dts = START_DT.add_years(years)
    discount_curve = DiscountCurve(START_DT, dts, np.exp(-np.array([0.01, 0.02, 0.035, 0.05]) * years))
    dividend_curve = DiscountCurve(START_DT, dts, np.exp(-np.array([0.04, 0.03, 0.02, 0.01]) * years))
    product = note()

    def digital(dt, barrier):
        option = EquityDigitalOption(dt, barrier, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING)
        return option.value(START_DT, S0, discount_curve, dividend_curve, MODEL)

    expected = discount_curve.df(product.payment_dts[-1])
    for pay_dt, year_frac, obs_dts in zip(product.payment_dts, product.year_fracs, product.observation_dts):
        for dt in obs_dts:
            in_range = digital(dt, 90.0) - digital(dt, 115.0)
            in_range *= discount_curve.df(pay_dt) / discount_curve.df(dt)
            expected += 0.08 * year_frac / len(obs_dts) * in_range

    actual = product.value(START_DT, S0, discount_curve, dividend_curve, MODEL)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_matches_monte_carlo():
    # Daily paths on calendar days, counted on the weekdays of each period
    r, q, vol = 0.05, 0.02, 0.25
    num_paths = 20_000
    num_days = 181
    start_dt = Date(1, 2, 2021)  # A Monday
    product = EquityRangeNote(start_dt, Date(1, 8, 2021), FrequencyTypes.QUARTERLY, 0.08, 90.0, 115.0)

    # Monday 3 May (day 91) and Monday 2 August (day 182)
    periods = [(0, 91), (91, 182)]
    rng = np.random.default_rng(1234)
    log_s = np.full(num_paths, log(100.0))
    counts = np.zeros((2, num_paths))
    num_obs = [0, 0]

    for day in range(1, num_days + 2):
        z = rng.standard_normal(num_paths)
        log_s += (r - q - 0.5 * vol**2) / 365.0 + vol * sqrt(1.0 / 365.0) * z
        if day % 7 in (5, 6):  # Saturday and Sunday
            continue
        i = 0 if day <= 91 else 1
        s = np.exp(log_s)
        counts[i] += (s >= 90.0) & (s <= 115.0)
        num_obs[i] += 1

    pv = np.full(num_paths, exp(-r * 182.0 / 365.0))
    for i, (d_start, d_end) in enumerate(periods):
        pv += 0.08 * (d_end - d_start) / 365.0 * counts[i] / num_obs[i] * exp(-r * d_end / 365.0)

    std_err = np.std(pv) / sqrt(num_paths)
    actual = product.value(
        start_dt, 100.0, FlatDiscountCurve(start_dt, r), FlatDiscountCurve(start_dt, q), BlackScholes(vol)
    )
    assert std_err < 1e-4
    assert abs(actual - np.mean(pv)) < 4.0 * std_err


# A week from Monday 1 to Monday 8 February 2021 with five observation dates
WEEK = [Date(2, 2, 2021), Date(3, 2, 2021), Date(4, 2, 2021), Date(5, 2, 2021), Date(8, 2, 2021)]


def week_note(lower=90.0, upper=115.0):
    return EquityRangeNote(START_DT, WEEK[-1], FrequencyTypes.QUARTERLY, 0.73, lower, upper)


def test_valuation_inside_a_period_uses_the_fixings():
    # Valued on Friday: Tuesday is in the range, Wednesday is not, Thursday is
    # on the bound and counts. Friday uses today's stock price, and without
    # volatility Monday is in the range as well. That is 4 dates out of 5.
    # The coupon is 0.73 x 7 / 365 x 4 / 5 = 0.0112, paid in 3 days.
    value_dt = WEEK[3]
    curves = FlatDiscountCurve(value_dt, 0.05), FlatDiscountCurve(value_dt, 0.02)
    fixings = {WEEK[0]: 100.0, WEEK[1]: 89.9, WEEK[2]: 90.0}
    v = week_note().value(value_dt, 100.0, *curves, BlackScholes(0.0), past_fixings=fixings)
    assert v == pytest.approx(1.0112 * exp(-0.05 * 3.0 / 365.0), abs=1e-12)

    # A missing fixing is an error and is not guessed
    del fixings[WEEK[1]]
    with pytest.raises(FinError):
        week_note().value(value_dt, 100.0, *curves, MODEL, past_fixings=fixings)
    with pytest.raises(FinError):
        week_note().value(value_dt, 100.0, *curves, MODEL)


def test_curves_anchored_before_the_valuation_date():
    # Only the discounting from today matters. With a bound at today's stock
    # price the probability for Monday depends on the drift from today.
    value_dt = WEEK[3]
    fixings = {dt: 100.0 for dt in WEEK[:3]}
    values = [
        week_note(100.0, 115.0).value(
            value_dt,
            100.0,
            FlatDiscountCurve(anchor_dt, 0.05),
            FlatDiscountCurve(anchor_dt, 0.02),
            MODEL,
            past_fixings=fixings,
        )
        for anchor_dt in (START_DT, value_dt)
    ]
    assert values[0] == pytest.approx(values[1], abs=1e-12)


@pytest.mark.parametrize("stock_price, in_range", [(89.99, 0), (90.0, 1), (115.0, 1), (115.01, 0)])
def test_both_bounds_are_in_the_range(stock_price, in_range):
    # Only today's observation differs from a note whose range is always hit
    value_dt = WEEK[0]
    curves = FlatDiscountCurve(value_dt, 0.05), FlatDiscountCurve(value_dt, 0.02)
    product = week_note()
    later = sum(product._prob_in_range(value_dt, stock_price, *curves, 0.25, WEEK[1:]))
    expected = (1.0 + 0.014 * (in_range + later) / 5.0) * exp(-0.05 * 6.0 / 365.0)
    assert product.value(value_dt, stock_price, *curves, MODEL) == pytest.approx(expected, abs=1e-12)


def test_paid_coupons_are_not_valued():
    # On a payment date the coupon of that date has gone and no fixing of its
    # period is needed
    product = note(None, None)
    value_dt = product.payment_dts[-2]
    curves = FlatDiscountCurve(value_dt, 0.05), FlatDiscountCurve(value_dt, 0.02)
    days = MATURITY_DT - value_dt
    expected = (1.0 + 0.08 * days / 365.0) * exp(-0.05 * days / 365.0)
    assert product.value(value_dt, S0, *curves, MODEL) == pytest.approx(expected, abs=1e-12)

    curves = FlatDiscountCurve(MATURITY_DT, 0.05), FlatDiscountCurve(MATURITY_DT, 0.02)
    assert product.value(MATURITY_DT, S0, *curves, MODEL) == 0.0


def test_theta_turns_the_observation_today_into_a_fixing():
    # Without volatility only the discounting moves from Tuesday to Wednesday
    value_dt = WEEK[0]
    curves = FlatDiscountCurve(value_dt, 0.05), FlatDiscountCurve(value_dt, 0.02)
    theta = week_note().theta(value_dt, 100.0, *curves, BlackScholes(0.0))
    v0, v1 = (1.014 * exp(-0.05 * days / 365.0) for days in (6.0, 5.0))
    assert theta == pytest.approx((v1 - v0) * 365.0, abs=1e-9)


def test_day_count_and_notional():
    # 1 February 2021 to 1 February 2022 is 360 days on 30E/360
    product = EquityRangeNote(
        START_DT,
        Date(1, 2, 2022),
        FrequencyTypes.ANNUAL,
        0.08,
        None,
        None,
        day_count_type=DayCountTypes.THIRTY_E_360,
        notional=1000.0,
    )
    assert value(product) == pytest.approx(1080.0 * exp(-0.05), abs=1e-9)

    # 30E/360 ISDA does not move the end of February to the 30th on the last
    # date, so 28 August 2021 to 28 February 2022 is 180 days and not 182
    product = EquityRangeNote(
        Date(28, 8, 2021),
        Date(28, 2, 2022),
        FrequencyTypes.SEMI_ANNUAL,
        0.08,
        None,
        None,
        day_count_type=DayCountTypes.THIRTY_E_360_ISDA,
    )
    assert product.year_fracs == [0.5]


def test_bad_inputs_raise():
    for lower, upper in [(115.0, 90.0), (100.0, 100.0), (0.0, 100.0), (-1.0, None), (90.0, np.inf), (np.nan, 100.0)]:
        with pytest.raises(FinError):
            note(lower, upper)
    with pytest.raises(FinError):
        note(notional=0.0)
    with pytest.raises(FinError):
        note(day_count_type=DayCountTypes.ACT_ACT_ICMA)
    with pytest.raises(FinError):
        EquityRangeNote(MATURITY_DT, START_DT, FrequencyTypes.QUARTERLY, 0.08, 90.0, 115.0)
    with pytest.raises(FinError):
        # Friday 5 to Sunday 7 February 2021 has no business day after the start
        EquityRangeNote(
            Date(5, 2, 2021),
            Date(7, 2, 2021),
            FrequencyTypes.QUARTERLY,
            0.08,
            90.0,
            115.0,
            bus_day_adjust_type=BusDayAdjustTypes.NONE,
        )

    product = note()
    with pytest.raises(FinError):
        product.value(START_DT.add_days(-1), S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    with pytest.raises(FinError):
        product.value(MATURITY_DT.add_days(1), S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    with pytest.raises(FinError):
        product.value(START_DT, -1.0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    with pytest.raises(FinError):
        product.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, BlackScholes(-0.1))
