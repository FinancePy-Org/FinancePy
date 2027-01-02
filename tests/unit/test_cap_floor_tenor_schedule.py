import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black import Black
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes
from financepy.utils.date import Date
from financepy.utils.global_types import CapFloorTypes

# The caplet dates of a cap or floor given by tenor roll on the unadjusted end
# date and are adjusted for business days afterwards. A one year quarterly cap
# from Friday 15 January 2027 ends on Saturday 15 January 2028.

START_DT = Date(15, 1, 2027)
END_DT = Date(15, 1, 2028)
STRIKE = 0.03


@pytest.mark.parametrize(
    "bus_day_adjust_type, maturity_dt",
    [
        (BusDayAdjustTypes.FOLLOWING, Date(17, 1, 2028)),
        (BusDayAdjustTypes.PRECEDING, Date(14, 1, 2028)),
    ],
)
def test_tenor_ending_on_weekend_keeps_regular_caplet_dates(bus_day_adjust_type, maturity_dt):
    cap = IborCapFloor(
        START_DT, "1Y", CapFloorTypes.CAP, STRIKE, bus_day_adjust_type=bus_day_adjust_type
    )

    expected_dts = [
        Date(15, 1, 2027),
        Date(15, 4, 2027),
        Date(15, 7, 2027),
        Date(15, 10, 2027),
        maturity_dt,
    ]

    assert cap.caplet_floorlet_dates == expected_dts
    assert cap.maturity_dt == maturity_dt


def test_tenor_ending_on_holiday_keeps_regular_caplet_dates():
    # 26 March 2027 is Good Friday, a TARGET holiday
    cap = IborCapFloor(
        Date(26, 3, 2026),
        "1Y",
        CapFloorTypes.CAP,
        STRIKE,
        calendar_type=CalendarTypes.TARGET,
        bus_day_adjust_type=BusDayAdjustTypes.MODIFIED_FOLLOWING,
    )

    expected_dts = [
        Date(26, 3, 2026),
        Date(26, 6, 2026),
        Date(28, 9, 2026),
        Date(28, 12, 2026),
        Date(30, 3, 2027),
    ]

    assert cap.caplet_floorlet_dates == expected_dts


@pytest.mark.parametrize("opt_type", [CapFloorTypes.CAP, CapFloorTypes.FLOOR])
def test_tenor_value_matches_same_contract_given_by_date(opt_type):
    curve = FlatDiscountCurve(START_DT, 0.03)
    model = Black(0.30)

    by_tenor = IborCapFloor(START_DT, "1Y", opt_type, STRIKE)
    by_date = IborCapFloor(START_DT, END_DT, opt_type, STRIKE)

    value_by_tenor = by_tenor.value(START_DT, curve, model)
    value_by_date = by_date.value(START_DT, curve, model)

    assert value_by_date > 0.0
    assert value_by_tenor == pytest.approx(value_by_date, abs=1e-6)
