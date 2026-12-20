"""Check nominal treasury cash schedules against a hand-calculated bond."""

import pytest

from financepy.products.bonds.bond import Bond, BondCashFlow
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes


@pytest.fixture
def bond():
    return Bond(
        Date(15, 1, 2022),
        Date(15, 1, 2023),
        0.04,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
        ex_div_days=7,
    )


def test_coupon_and_principal_are_separate_at_adjusted_dates(bond):
    assert bond.cash_flow_schedule(Date(15, 1, 2022), face=1000) == [
        BondCashFlow(Date(15, 7, 2022), Date(15, 7, 2022), 20, 0),
        BondCashFlow(Date(15, 1, 2023), Date(16, 1, 2023), 20, 1000),
    ]


def test_window_uses_payment_dates_and_includes_its_boundaries(bond):
    july = Date(15, 7, 2022)
    maturity = Date(15, 1, 2023)
    redemption = Date(16, 1, 2023)
    assert bond.cash_flow_schedule(july, maturity) == [BondCashFlow(july, july, 2, 0)]
    assert bond.cash_flow_schedule(redemption, redemption, face=-1000) == [
        BondCashFlow(maturity, redemption, -20, -1000)
    ]
    assert bond.cash_flow_schedule(Date(17, 1, 2023)) == []


def test_invalid_cash_forecast_inputs_raise(bond):
    with pytest.raises(FinError, match="end date precedes"):
        bond.cash_flow_schedule(Date(16, 1, 2023), Date(15, 1, 2023))
    with pytest.raises(FinError, match="finite face"):
        bond.cash_flow_schedule(Date(16, 1, 2023), face=float("inf"))
