"""Check nominal treasury cash schedules against a hand-calculated bond."""

import pytest

from financepy.products.bonds.bond import Bond
from financepy.products.bonds.cashflow import Cashflow
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes

ISSUE = Date(15, 1, 2022)
JULY = Date(15, 7, 2022)
MATURITY = Date(15, 1, 2023)
REDEMPTION = Date(16, 1, 2023)


@pytest.fixture
def bond():
    return Bond(
        ISSUE,
        MATURITY,
        0.04,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )


def test_coupon_and_principal_are_separate_at_adjusted_dates(bond):
    assert bond.cash_flow_schedule(ISSUE, face=1000) == [
        Cashflow(JULY, 20, accrual_start_dt=ISSUE, accrual_end_dt=JULY),
        Cashflow(REDEMPTION, 20, accrual_start_dt=JULY, accrual_end_dt=MATURITY),
        Cashflow(REDEMPTION, 1000, is_principal=True),
    ]


def test_window_uses_payment_dates_and_includes_its_boundaries(bond):
    assert bond.cash_flow_schedule(JULY, MATURITY) == [
        Cashflow(JULY, 2, accrual_start_dt=ISSUE, accrual_end_dt=JULY)
    ]
    assert bond.cash_flow_schedule(REDEMPTION, REDEMPTION, face=-1000) == [
        Cashflow(REDEMPTION, -20, accrual_start_dt=JULY, accrual_end_dt=MATURITY),
        Cashflow(REDEMPTION, -1000, is_principal=True),
    ]
    assert bond.cash_flow_schedule(Date(17, 1, 2023)) == []


def test_invalid_cash_forecast_inputs_raise(bond):
    with pytest.raises(FinError, match="end date precedes"):
        bond.cash_flow_schedule(REDEMPTION, MATURITY)
    with pytest.raises(FinError, match="finite face"):
        bond.cash_flow_schedule(REDEMPTION, face=float("inf"))
