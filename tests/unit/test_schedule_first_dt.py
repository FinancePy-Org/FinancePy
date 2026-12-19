# Copyright (C) 2026 Dominic O'Kane

from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes, DateGenRuleTypes
from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.schedule import Schedule


########################################################################################

EFFECTIVE_DT = Date(15, 6, 2025)
TERMINATION_DT = Date(31, 12, 2026)


def _schedule(first_dt=None, next_to_last_dt=None):
    return Schedule(
        EFFECTIVE_DT,
        TERMINATION_DT,
        FrequencyTypes.SEMI_ANNUAL,
        CalendarTypes.UNITED_STATES,
        BusDayAdjustTypes.FOLLOWING,
        DateGenRuleTypes.BACKWARD,
        True,
        False,
        first_dt,
        next_to_last_dt,
    ).schedule_dts()


def test_schedule_without_anchors_is_unchanged():
    assert _schedule() == [
        Date(15, 6, 2025),
        Date(30, 6, 2025),
        Date(31, 12, 2025),
        Date(30, 6, 2026),
        Date(31, 12, 2026),
    ]


def test_schedule_honours_the_first_coupon_date():
    dts = _schedule(first_dt=Date(15, 9, 2025))

    assert Date(15, 9, 2025) in dts
    assert dts[0] == EFFECTIVE_DT
    assert dts[1] == Date(15, 9, 2025)
    assert dts[-1] == TERMINATION_DT


def test_schedule_honours_the_penultimate_coupon_date():
    dts = _schedule(next_to_last_dt=Date(30, 6, 2026))

    assert Date(30, 6, 2026) in dts
    assert dts[-2] == Date(30, 6, 2026)
    assert dts[-1] == TERMINATION_DT


def test_schedule_honours_both_anchors():
    dts = _schedule(first_dt=Date(15, 9, 2025), next_to_last_dt=Date(30, 6, 2026))

    assert dts[0] == EFFECTIVE_DT
    assert dts[1] == Date(15, 9, 2025)
    assert dts[-2] == Date(30, 6, 2026)
    assert dts[-1] == TERMINATION_DT
