# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest
from financepy.utils.calendar import Calendar, CalendarTypes
from financepy.utils.calendar import BusDayAdjustTypes
from financepy.utils.date import Date
from financepy.utils.date_format import set_date_format
from financepy.utils.date_format import DateFormatTypes
from financepy.utils.error import FinError

bus_days_in_decade = {
    CalendarTypes.NONE: 3653,
    CalendarTypes.WEEKEND: 2609,
    CalendarTypes.AUSTRALIA: 2517,
    CalendarTypes.CANADA: 2502,
    CalendarTypes.FRANCE: 2507,
    CalendarTypes.GERMANY: 2529,
    CalendarTypes.ITALY: 2519,
    CalendarTypes.JAPAN: 2466,
    CalendarTypes.NEW_ZEALAND: 2520,
    CalendarTypes.NORWAY: 2526,
    CalendarTypes.SWEDEN: 2514,
    CalendarTypes.SWITZERLAND: 2530,
    CalendarTypes.TARGET: 2562,
    CalendarTypes.UNITED_STATES: 2507,
    CalendarTypes.LONDON: 2527,
}

MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def date_from_string(s):
    _, d, m, y = s.split()
    return Date(int(d), MONTHS[m], int(y))


########################################################################################


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_add_business_days_round_trip(calendar_type):

    cal = Calendar(calendar_type)

    start_dates = [
        Date(3, 1, 2020),
        Date(28, 2, 2020),
        Date(24, 12, 2021),
        Date(31, 12, 2024),
    ]

    steps = [0, 1, 2, 5, 10, 50, 250, -1, -2, -5, -10, -50, -250]

    for start in start_dates:

        if not cal.is_business_day(start):
            continue

        for n in steps:
            end = cal.add_business_days(start, n)
            back = cal.add_business_days(end, -n)

            assert back == start, (
                f"{calendar_type}: round-trip failed: "
                f"{start} + {n} business days = {end}, "
                f"then back {-n} gives {back}"
            )


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_add_business_days_from_non_business_day_lands_consistently(calendar_type):

    cal = Calendar(calendar_type)
    start = Date(24, 12, 2021)

    if cal.is_business_day(start):
        return

    next_bd = cal.add_business_days(start, 1)
    prev_bd = cal.add_business_days(start, -1)

    assert cal.is_business_day(next_bd)
    assert cal.is_business_day(prev_bd)
    assert next_bd > start
    assert prev_bd < start


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_add_business_days_matches_day_by_day_count(calendar_type):

    cal = Calendar(calendar_type)

    start = Date(3, 1, 2020)

    for n in [1, 2, 5, 10, 50, 100, 250]:

        d = start
        count = 0

        while count < n:
            d = d.add_days(1)
            if cal.is_business_day(d):
                count += 1

        assert cal.add_business_days(start, n) == d, (
            f"{calendar_type}: add_business_days disagrees with "
            f"day-by-day business-day counting for n={n}"
        )


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_add_business_days_round_trip_from_business_days(calendar_type):

    cal = Calendar(calendar_type)

    start_dates = [
        Date(3, 1, 2020),
        Date(28, 2, 2020),
        Date(23, 12, 2021),
        Date(31, 12, 2024),
    ]

    steps = [0, 1, 2, 5, 10, 50, 250, -1, -2, -5, -10, -50, -250]

    for start in start_dates:

        if not cal.is_business_day(start):
            continue

        for n in steps:
            end = cal.add_business_days(start, n)
            back = cal.add_business_days(end, -n)

            assert back == start, (
                f"{calendar_type}: {start} + {n} business days = {end}, "
                f"then back gives {back}"
            )


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_adjust_none_returns_same_date(calendar_type):
    cal = Calendar(calendar_type)
    dt = Date(4, 7, 2020)

    assert cal.adjust(dt, BusDayAdjustTypes.NONE) == dt


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
@pytest.mark.parametrize("bus_day_adjust_type", list(BusDayAdjustTypes))
def test_adjusted_date_is_business_day_unless_no_adjustment(calendar_type, bus_day_adjust_type):
    cal = Calendar(calendar_type)
    dt = Date(4, 7, 2020)

    adjusted = cal.adjust(dt, bus_day_adjust_type)

    if calendar_type is CalendarTypes.NONE or bus_day_adjust_type is BusDayAdjustTypes.NONE:
        assert adjusted == dt
    else:
        assert cal.is_business_day(adjusted)


def test_us_observed_independence_day_2010():
    cal = Calendar(CalendarTypes.UNITED_STATES)

    assert cal.is_holiday(Date(4, 7, 2010))
    assert cal.is_holiday(Date(5, 7, 2010))
    assert not cal.is_business_day(Date(5, 7, 2010))
    assert cal.adjust(Date(4, 7, 2010), BusDayAdjustTypes.FOLLOWING) == Date(6, 7, 2010)


def test_us_government_securities_new_year_on_saturday():
    cal = Calendar(CalendarTypes.US_GOVERNMENT_SECURITIES)

    # When 1 January is a Saturday SIFMA only recommends an early close on
    # the Friday before, so 31 December is still a business day
    for dt in [Date(31, 12, 2010), Date(31, 12, 2021), Date(31, 12, 2027)]:
        assert not cal.is_holiday(dt), dt
        assert cal.is_business_day(dt), dt

    # 1 January itself stays a holiday when it falls on a weekday
    assert cal.is_holiday(Date(1, 1, 2026))
    assert cal.adjust(Date(30, 12, 2021), BusDayAdjustTypes.FOLLOWING) == Date(30, 12, 2021)
    assert cal.add_business_days(Date(30, 12, 2021), 1) == Date(31, 12, 2021)


def test_us_government_securities_veterans_day_on_saturday():
    cal = Calendar(CalendarTypes.US_GOVERNMENT_SECURITIES)

    # When 11 November is a Saturday the market is open on the Friday before.
    # The New York Fed published SOFR for 10 November 2023
    for dt in [Date(10, 11, 2017), Date(10, 11, 2023), Date(10, 11, 2028)]:
        assert not cal.is_holiday(dt), dt
        assert cal.is_business_day(dt), dt

    # On a weekday it is a holiday, and a Sunday is observed on Monday
    assert cal.is_holiday(Date(11, 11, 2022))
    assert cal.is_holiday(Date(12, 11, 2018))


def test_us_government_securities_day_of_mourning_2018():
    cal = Calendar(CalendarTypes.US_GOVERNMENT_SECURITIES)

    assert cal.is_holiday(Date(5, 12, 2018))
    assert cal.add_business_days(Date(4, 12, 2018), 1) == Date(6, 12, 2018)


def test_us_new_year_on_saturday():
    cal = Calendar(CalendarTypes.UNITED_STATES)

    # When 1 January is a Saturday the holiday is observed on Friday
    # 31 December, and Monday 3 January is a normal business day
    for year in [2011, 2022, 2028]:
        assert cal.is_holiday(Date(31, 12, year - 1)), year
        assert cal.is_business_day(Date(3, 1, year)), year

    # When 1 January is a Sunday it is still observed on Monday 2 January
    assert cal.is_holiday(Date(2, 1, 2023))
    assert cal.add_business_days(Date(30, 12, 2021), 1) == Date(3, 1, 2022)


@pytest.mark.parametrize(
    "calendar_type", [CalendarTypes.UNITED_KINGDOM, CalendarTypes.LONDON]
)
def test_uk_moved_bank_holidays(calendar_type):
    cal = Calendar(calendar_type)

    # The usual Monday was a working day when the bank holiday was moved
    for dt in [
        Date(1, 5, 1995),
        Date(27, 5, 2002),
        Date(28, 5, 2012),
        Date(4, 5, 2020),
        Date(30, 5, 2022),
    ]:
        assert not cal.is_holiday(dt), dt
        assert cal.is_business_day(dt), dt

    # The dates the bank holidays were moved to
    for dt in [
        Date(8, 5, 1995),
        Date(4, 6, 2002),
        Date(4, 6, 2012),
        Date(8, 5, 2020),
        Date(2, 6, 2022),
    ]:
        assert cal.is_holiday(dt), dt

    # The jubilee bank holidays next to them
    for dt in [Date(3, 6, 2002), Date(5, 6, 2012), Date(3, 6, 2022)]:
        assert cal.is_holiday(dt), dt


def test_nz_new_year_on_sunday_observed_on_tuesday():
    cal = Calendar(CalendarTypes.NEW_ZEALAND)

    # 1 January falls on a Sunday, so 2 January (Monday) is the day after
    # New Year's Day and New Year's Day itself is observed on 3 January
    for y in [2006, 2012, 2017, 2023]:
        assert cal.is_holiday(Date(2, 1, y)), y
        assert cal.is_holiday(Date(3, 1, y)), y
        assert cal.is_business_day(Date(4, 1, y)), y


def test_toronto_new_year_on_saturday_observed_on_monday():
    cal = Calendar(CalendarTypes.TORONTO)

    for y in [2011, 2022, 2028]:
        assert cal.is_holiday(Date(3, 1, y)), y


def test_toronto_weekend_holidays_observed_on_monday():
    cal = Calendar(CalendarTypes.TORONTO)

    # 30 September and 11 November fall on a Saturday in 2023 and on a
    # Sunday in 2029
    for dt in [Date(2, 10, 2023), Date(13, 11, 2023), Date(1, 10, 2029), Date(12, 11, 2029)]:
        assert cal.is_holiday(dt), dt

    # On a weekday the next day is a business day
    for dt in [Date(1, 10, 2024), Date(12, 11, 2024)]:
        assert cal.is_business_day(dt), dt

    # The day was first observed in 2021
    assert cal.is_business_day(Date(2, 10, 2017))


def test_canada_boxing_day_observed():
    cal = Calendar(CalendarTypes.CANADA)

    # 26 December falls on a Saturday, so Boxing Day is observed on
    # Monday 28 December
    for y in [2015, 2020, 2026]:
        assert cal.is_holiday(Date(28, 12, y)), y
        assert cal.is_business_day(Date(29, 12, y)), y

    # 25 December falls on a Sunday, so Christmas is observed on Monday
    # 26 December and Boxing Day on Tuesday 27 December
    for y in [2016, 2022]:
        assert cal.is_holiday(Date(26, 12, y)), y
        assert cal.is_holiday(Date(27, 12, y)), y
        assert cal.is_business_day(Date(28, 12, y)), y

    # 25 December falls on a Saturday, so both are observed on Monday
    # 27 and Tuesday 28 December
    for y in [2021, 2027]:
        assert cal.is_holiday(Date(27, 12, y)), y
        assert cal.is_holiday(Date(28, 12, y)), y
        assert cal.is_business_day(Date(29, 12, y)), y

    assert cal.add_business_days(Date(23, 12, 2022), 1) == Date(28, 12, 2022)
    assert cal.add_business_days(Date(24, 12, 2026), 1) == Date(29, 12, 2026)


@pytest.mark.parametrize("calendar_type", [CalendarTypes.CANADA, CalendarTypes.TORONTO])
def test_canada_national_day_for_truth_and_reconciliation(calendar_type):
    cal = Calendar(calendar_type)

    for y in [2021, 2022, 2024, 2025, 2026, 2027]:
        assert cal.is_holiday(Date(30, 9, y)), y
        assert not cal.is_holiday(Date(1, 10, y)), y

    # 30 September falls on a Saturday in 2023 and on a Sunday in 2029, so
    # the banks close on the Monday after it
    assert cal.is_holiday(Date(2, 10, 2023))
    assert cal.is_business_day(Date(3, 10, 2023))
    assert cal.is_holiday(Date(1, 10, 2029))
    assert cal.is_business_day(Date(2, 10, 2029))

    assert cal.adjust(Date(30, 9, 2026), BusDayAdjustTypes.FOLLOWING) == Date(1, 10, 2026)
    assert cal.add_business_days(Date(29, 9, 2023), 1) == Date(3, 10, 2023)

    # It was a working day before 2021
    assert cal.is_business_day(Date(30, 9, 2020))
    assert cal.is_business_day(Date(1, 10, 2018))


def test_italy_st_francis_national_holiday_from_2026():
    cal = Calendar(CalendarTypes.ITALY)

    # Law 151/2025 made 4 October a national holiday from 2026
    for y in [2026, 2027, 2028, 2029, 2030]:
        assert cal.is_holiday(Date(4, 10, y)), y

    assert not cal.is_business_day(Date(4, 10, 2027))
    assert cal.adjust(Date(4, 10, 2027), BusDayAdjustTypes.FOLLOWING) == Date(5, 10, 2027)

    # It was a working day before then
    assert not cal.is_holiday(Date(4, 10, 2024))
    assert cal.is_business_day(Date(4, 10, 2024))


def test_japan_holiday_rules_before_2007():
    cal = Calendar(CalendarTypes.JAPAN)

    # Until 2007 a Sunday holiday moved only to the Monday after it, and
    # a citizens' holiday (4 May) was not a national holiday, so it had
    # no substitute. These were working days.
    for dt in [Date(6, 5, 1992), Date(6, 5, 1997), Date(6, 5, 1998), Date(6, 5, 2003)]:
        assert cal.is_business_day(dt), dt

    # 5 May 2002 was a Sunday, so the Monday was a substitute holiday
    assert not cal.is_business_day(Date(6, 5, 2002))

    # Citizens' holidays start in 1986
    assert cal.is_business_day(Date(4, 5, 1983))
    assert not cal.is_business_day(Date(4, 5, 1988))

    # Imperial one-off holidays
    for dt in [Date(24, 2, 1989), Date(12, 11, 1990), Date(9, 6, 1993)]:
        assert not cal.is_business_day(dt), dt

    # The 2007 rule is unchanged: 3 May 2026 is a Sunday, so 6 May is off
    assert not cal.is_business_day(Date(6, 5, 2026))


def test_norway_christmas_eve_from_2002():
    cal = Calendar(CalendarTypes.NORWAY)

    assert cal.is_business_day(Date(24, 12, 2001))
    assert not cal.is_business_day(Date(24, 12, 2002))
    assert cal.is_holiday(Date(24, 12, 2022))


def test_sweden_whit_monday_before_2005():
    cal = Calendar(CalendarTypes.SWEDEN)

    # Until 2004 Whit Monday was a public holiday and 6 June was not
    assert not cal.is_business_day(Date(31, 5, 2004))
    assert cal.is_business_day(Date(6, 6, 2002))

    # From 2005 National Day replaced Whit Monday
    assert not cal.is_business_day(Date(6, 6, 2005))
    assert cal.is_business_day(Date(16, 5, 2005))


def test_germany_holidays_that_are_no_longer_annual():
    cal = Calendar(CalendarTypes.GERMANY)

    # Repentance Day was a national holiday until 1994
    assert not cal.is_business_day(Date(20, 11, 1991))
    assert not cal.is_business_day(Date(16, 11, 1994))
    assert cal.is_business_day(Date(17, 11, 1994))
    assert cal.is_business_day(Date(22, 11, 1995))

    # Reformation Day was a national holiday in 2017 only
    assert not cal.is_business_day(Date(31, 10, 2017))
    assert cal.is_business_day(Date(31, 10, 2016))
    assert cal.is_business_day(Date(31, 10, 2018))


def test_italy_unification_anniversary():
    cal = Calendar(CalendarTypes.ITALY)

    assert not cal.is_business_day(Date(17, 3, 2011))
    assert cal.is_business_day(Date(17, 3, 2010))
    assert cal.is_business_day(Date(19, 3, 2012))


def test_hong_kong_2025_holidays():
    cal = Calendar(CalendarTypes.HONG_KONG)

    # Gazetted 2025 general holidays that fall on weekdays
    for dt in [
        Date(29, 1, 2025),
        Date(30, 1, 2025),
        Date(31, 1, 2025),
        Date(4, 4, 2025),
        Date(5, 5, 2025),
        Date(7, 10, 2025),
        Date(29, 10, 2025),
        Date(26, 12, 2025),
    ]:
        assert not cal.is_business_day(dt), dt


@pytest.mark.parametrize(
    "calendar_type, holidays",
    [
        # Lunar New Year 2015, victory anniversary 2015, substitute days 2020 and 2022,
        # Mid-Autumn 2023, Chung Yeung 2024
        (
            CalendarTypes.HONG_KONG,
            [(19, 2, 2015), (3, 9, 2015), (28, 1, 2020), (26, 12, 2022), (27, 12, 2022),
             (2, 10, 2023), (11, 10, 2024)],
        ),
        # Chinese New Year 2015, SG50 2015, Polling Day 2020, Deepavali 2021,
        # Hari Raya Haji 2023, Vesak Day 2024
        (
            CalendarTypes.SINGAPORE,
            [(19, 2, 2015), (7, 8, 2015), (10, 7, 2020), (4, 11, 2021), (29, 6, 2023),
             (22, 5, 2024)],
        ),
    ],
)
def test_asian_moving_holidays_before_2025(calendar_type, holidays):
    cal = Calendar(calendar_type)

    for d, m, y in holidays:
        assert not cal.is_business_day(Date(d, m, y)), (d, m, y)


@pytest.mark.parametrize(
    "calendar_type, expected",
    [(CalendarTypes.HONG_KONG, 247), (CalendarTypes.SINGAPORE, 252)],
)
def test_asian_business_days_in_2024(calendar_type, expected):
    cal = Calendar(calendar_type)
    start_dt = Date(1, 1, 2024)
    days = [start_dt.add_days(i) for i in range(366)]
    assert sum(cal.is_business_day(dt) for dt in days) == expected


@pytest.mark.parametrize(
    "calendar_type", [CalendarTypes.HONG_KONG, CalendarTypes.SINGAPORE]
)
def test_is_holiday_returns_false_on_working_days(calendar_type):
    assert Calendar(calendar_type).is_holiday(Date(15, 7, 2026)) is False


@pytest.mark.parametrize(
    "calendar_type", [CalendarTypes.UNITED_KINGDOM, CalendarTypes.LONDON]
)
def test_uk_one_off_bank_holidays(calendar_type):
    cal = Calendar(calendar_type)

    # Royal weddings in 1981 and 2011 and the Millennium in 1999
    for dt in [Date(29, 7, 1981), Date(31, 12, 1999), Date(29, 4, 2011)]:
        assert cal.is_holiday(dt), dt
        assert not cal.is_business_day(dt), dt

    # 2 May 2011 was the early May bank holiday
    assert cal.adjust(Date(29, 4, 2011), BusDayAdjustTypes.FOLLOWING) == Date(3, 5, 2011)
    assert cal.is_business_day(Date(31, 12, 2010))


def test_australia_new_year_observed():
    cal = Calendar(CalendarTypes.AUSTRALIA)

    # 1 January falls on a Saturday, so New Year's Day is observed on
    # Monday 3 January
    for y in [2022, 2028, 2033]:
        assert cal.is_holiday(Date(3, 1, y)), y
        assert cal.is_business_day(Date(4, 1, y)), y

    # 1 January falls on a Sunday, so New Year's Day is observed on
    # Monday 2 January
    for y in [2012, 2017, 2023]:
        assert cal.is_holiday(Date(2, 1, y)), y
        assert cal.is_business_day(Date(3, 1, y)), y

    assert cal.add_business_days(Date(30, 12, 2022), 1) == Date(3, 1, 2023)


def test_australia_christmas_and_boxing_day_observed():
    cal = Calendar(CalendarTypes.AUSTRALIA)

    # 25 December falls on a Sunday, so Boxing Day is Monday 26 December
    # and Christmas is observed on Tuesday 27 December
    for y in [2016, 2022, 2033]:
        assert cal.is_holiday(Date(26, 12, y)), y
        assert cal.is_holiday(Date(27, 12, y)), y
        assert cal.is_business_day(Date(28, 12, y)), y

    # 25 December falls on a Saturday, so Christmas is observed on Monday
    # 27 December and Boxing Day on Tuesday 28 December
    for y in [2021, 2027, 2032]:
        assert cal.is_holiday(Date(27, 12, y)), y
        assert cal.is_holiday(Date(28, 12, y)), y
        assert cal.is_business_day(Date(29, 12, y)), y

    # 26 December falls on a Saturday, so Boxing Day is observed on
    # Monday 28 December (unchanged)
    for y in [2015, 2020, 2026]:
        assert cal.is_holiday(Date(28, 12, y)), y
        assert cal.is_business_day(Date(29, 12, y)), y

    assert cal.add_business_days(Date(23, 12, 2022), 1) == Date(28, 12, 2022)
    assert cal.add_business_days(Date(24, 12, 2021), 1) == Date(29, 12, 2021)


@pytest.mark.parametrize(
    "calendar_type",
    [
        CalendarTypes.AUSTRALIA,
        CalendarTypes.SYDNEY,
        CalendarTypes.AUSTRALIA_RITS,
        CalendarTypes.AUD_FX_SETTLEMENT,
    ],
)
def test_australia_national_day_of_mourning_2022(calendar_type):
    cal = Calendar(calendar_type)

    assert cal.is_holiday(Date(22, 9, 2022))
    assert cal.adjust(Date(22, 9, 2022), BusDayAdjustTypes.FOLLOWING) == Date(23, 9, 2022)

    # One-off holiday
    assert cal.is_business_day(Date(22, 9, 2023))


def test_nz_queen_elizabeth_ii_memorial_day_2022():
    cal = Calendar(CalendarTypes.NEW_ZEALAND)

    assert cal.is_holiday(Date(26, 9, 2022))
    assert cal.adjust(Date(26, 9, 2022), BusDayAdjustTypes.FOLLOWING) == Date(27, 9, 2022)

    # One-off holiday
    assert cal.is_business_day(Date(26, 9, 2023))


def test_target_additional_closing_days():
    cal = Calendar(CalendarTypes.TARGET)

    # Year 2000 changeover and euro cash changeover
    for dt in [Date(31, 12, 1999), Date(31, 12, 2001)]:
        assert cal.is_holiday(dt), dt
        assert not cal.is_business_day(dt), dt

    assert cal.is_business_day(Date(31, 12, 2002))
    assert cal.is_business_day(Date(31, 12, 2026))


def test_target_closing_days_start_in_2000():
    cal = Calendar(CalendarTypes.TARGET)

    # Good Friday and Easter Monday became TARGET closing days in 2000
    for dt in [Date(2, 4, 1999), Date(5, 4, 1999)]:
        assert not cal.is_holiday(dt), dt
        assert cal.is_business_day(dt), dt

    for dt in [Date(21, 4, 2000), Date(24, 4, 2000), Date(18, 4, 2025), Date(21, 4, 2025)]:
        assert cal.is_holiday(dt), dt
        assert not cal.is_business_day(dt), dt

    # 1999 closing days were New Year's Day, Christmas Day and 31 December
    for dt in [Date(1, 1, 1999), Date(25, 12, 1999), Date(31, 12, 1999)]:
        assert cal.is_holiday(dt), dt

    # 1 May and 26 December are closing days from 2000
    for dt in [Date(1, 5, 2000), Date(26, 12, 2000), Date(1, 5, 2026), Date(26, 12, 2025)]:
        assert cal.is_holiday(dt), dt

    for dt in [Date(1, 5, 1999), Date(26, 12, 1999)]:
        assert not cal.is_holiday(dt), dt


def test_modified_following_does_not_cross_month():
    cal = Calendar(CalendarTypes.WEEKEND)

    dt = Date(31, 7, 2021)  # Saturday
    adjusted = cal.adjust(dt, BusDayAdjustTypes.MODIFIED_FOLLOWING)

    assert adjusted == Date(30, 7, 2021)


def test_weekend_add_business_days_from_weekend_start():
    cal = Calendar(CalendarTypes.WEEKEND)

    assert cal.add_business_days(Date(24, 10, 2026), 5) == Date(30, 10, 2026)  # Sat
    assert cal.add_business_days(Date(25, 10, 2026), 5) == Date(30, 10, 2026)  # Sun
    assert cal.add_business_days(Date(24, 10, 2026), -5) == Date(19, 10, 2026)


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_add_zero_business_days_returns_same_date(calendar_type):
    cal = Calendar(calendar_type)
    dt = Date(24, 12, 2021)

    assert cal.add_business_days(dt, 0) == dt


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_add_business_days_old_matches_new(calendar_type):
    cal = Calendar(calendar_type)
    start = Date(3, 1, 2020)

    for n in [-20, -5, -1, 0, 1, 5, 20]:
        assert cal.add_business_days(start, n) == cal.add_business_days_old(start, n)


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_get_holiday_list_contains_only_holidays(calendar_type):

    cal = Calendar(calendar_type)
    set_date_format(DateFormatTypes.UK_LONGEST)
    for holiday in cal.get_holiday_list(2021):
        dt = date_from_string(holiday)
        assert cal.is_holiday(dt)


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
@pytest.mark.parametrize("bus_day_adjust_type", list(BusDayAdjustTypes))
def test_fast_adjust_matches_adjust(calendar_type, bus_day_adjust_type):

    cal = Calendar(calendar_type)

    dates = [
        Date(31, 1, 2021),
        Date(28, 2, 2021),
        Date(24, 12, 2021),
        Date(25, 12, 2021),
        Date(31, 12, 2021),
    ]

    for dt in dates:
        assert cal.fast_adjust(dt, bus_day_adjust_type) == cal.adjust(dt, bus_day_adjust_type)


########################################################################################
# Joint calendars — a list of calendar types unions their holidays
########################################################################################


JOINT_US_UK = [CalendarTypes.UNITED_STATES, CalendarTypes.UNITED_KINGDOM]


def test_joint_calendar_holiday_is_union():

    us = Calendar(CalendarTypes.UNITED_STATES)
    uk = Calendar(CalendarTypes.UNITED_KINGDOM)
    joint = Calendar(JOINT_US_UK)

    july_4_2023 = Date(4, 7, 2023)  # US Independence Day, UK business day
    assert us.is_holiday(july_4_2023)
    assert not uk.is_holiday(july_4_2023)
    assert joint.is_holiday(july_4_2023)

    aug_28_2023 = Date(28, 8, 2023)  # UK late summer bank holiday, US business day
    assert not us.is_holiday(aug_28_2023)
    assert uk.is_holiday(aug_28_2023)
    assert joint.is_holiday(aug_28_2023)

    plain_day = Date(6, 6, 2023)
    assert not joint.is_holiday(plain_day)
    assert joint.is_business_day(plain_day)


def test_joint_business_day_is_intersection_over_full_years():

    us = Calendar(CalendarTypes.UNITED_STATES)
    uk = Calendar(CalendarTypes.UNITED_KINGDOM)
    joint = Calendar(JOINT_US_UK)

    dt = Date(1, 1, 2020)
    end = Date(1, 1, 2024)

    while dt < end:
        assert joint.is_business_day(dt) == (
            us.is_business_day(dt) and uk.is_business_day(dt)
        ), f"joint disagrees with single-calendar intersection on {dt}"
        dt = dt.add_days(1)


def test_joint_adjust_skips_holidays_of_both_markets():

    # Good Friday 2021-04-02 and Easter Monday 2021-04-05 are UK bank
    # holidays but US business days, so a joint US+UK calendar must jump
    # from the Friday all the way to Tuesday 2021-04-06
    us = Calendar(CalendarTypes.UNITED_STATES)
    joint = Calendar(JOINT_US_UK)

    good_friday = Date(2, 4, 2021)
    assert us.adjust(good_friday, BusDayAdjustTypes.FOLLOWING) == good_friday
    assert joint.adjust(good_friday, BusDayAdjustTypes.FOLLOWING) == Date(6, 4, 2021)


@pytest.mark.parametrize("bus_day_adjust_type", list(BusDayAdjustTypes))
def test_joint_fast_adjust_matches_adjust(bus_day_adjust_type):

    joint = Calendar(JOINT_US_UK)

    dates = [
        Date(2, 4, 2021),
        Date(31, 1, 2021),
        Date(24, 12, 2021),
        Date(25, 12, 2021),
        Date(31, 12, 2021),
    ]

    for dt in dates:
        assert joint.fast_adjust(dt, bus_day_adjust_type) == joint.adjust(dt, bus_day_adjust_type)


def test_joint_add_business_days_round_trip():

    joint = Calendar(JOINT_US_UK)
    start = Date(3, 1, 2020)

    for n in [0, 1, 5, 50, 250, -1, -5, -50, -250]:
        end = joint.add_business_days(start, n)
        back = joint.add_business_days(end, -n)
        assert back == start


def test_joint_holiday_list_is_union_of_lists():

    us = Calendar(CalendarTypes.UNITED_STATES)
    uk = Calendar(CalendarTypes.UNITED_KINGDOM)
    joint = Calendar(JOINT_US_UK)

    year = 2023
    us_holidays = set(us.get_holiday_list(year))
    uk_holidays = set(uk.get_holiday_list(year))

    assert set(joint.get_holiday_list(year)) == us_holidays | uk_holidays


def test_joint_single_entry_and_duplicates_collapse():

    single = Calendar([CalendarTypes.UNITED_STATES])
    assert single.calendar_type == CalendarTypes.UNITED_STATES

    duplicate = Calendar([CalendarTypes.UNITED_STATES, CalendarTypes.UNITED_STATES])
    assert duplicate.calendar_type == CalendarTypes.UNITED_STATES


def test_joint_str_and_repr():

    joint = Calendar(JOINT_US_UK)
    assert str(joint) == "JOINT(UNITED_STATES,UNITED_KINGDOM)"
    assert repr(joint) == str(joint)


def test_joint_invalid_inputs_raise():

    with pytest.raises(FinError):
        Calendar([])

    with pytest.raises(FinError):
        Calendar([CalendarTypes.UNITED_STATES, "TARGET"])


########################################################################################


@pytest.mark.parametrize("calendar_type", list(CalendarTypes))
def test_time_of_day_does_not_change_holidays(calendar_type):

    cal = Calendar(calendar_type)
    dt = Date(1, 1, 2024)

    while dt.y == 2024:
        intraday_dt = Date(dt.d, dt.m, dt.y, 14, 30)
        assert cal.is_holiday(intraday_dt) == cal.is_holiday(dt), str(dt)
        assert cal.is_business_day(intraday_dt) == cal.is_business_day(dt), str(dt)
        dt = dt.add_days(1)
