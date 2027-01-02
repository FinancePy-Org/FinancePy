"""First coupon of a CDS when a coupon date is adjusted past the step-in date."""

import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.global_types import CDSModelTypes

########################################################################################


# The 2009 cases are examples 5c and 5d of the ISDA "Standard CDS Examples".
@pytest.mark.parametrize(
    "trade_dt, maturity_dt, accrual_start_dt, payment_dt, accrued_days",
    [
        (Date(19, 3, 2009), Date(20, 3, 2010), Date(20, 3, 2009), Date(22, 6, 2009), 0),
        (Date(20, 6, 2009), Date(20, 3, 2010), Date(20, 3, 2009), Date(22, 6, 2009), 93),
        (Date(21, 6, 2009), Date(20, 3, 2010), Date(22, 6, 2009), Date(21, 9, 2009), 0),
        (Date(19, 6, 2026), Date(20, 6, 2031), Date(20, 3, 2026), Date(22, 6, 2026), 92),
        (Date(19, 12, 2026), Date(20, 12, 2030), Date(21, 9, 2026), Date(21, 12, 2026), 90),
    ],
    ids=["isda-5c", "isda-5d", "isda-5d-next-day", "saturday-imm", "sunday-imm"],
)
def test_first_coupon_is_first_payment_after_step_in(
    trade_dt, maturity_dt, accrual_start_dt, payment_dt, accrued_days
):

    step_in_dt = trade_dt.add_days(1)
    notional = 10_000_000.0
    cds = CDS(step_in_dt, maturity_dt, 0.01, notional)

    assert cds.accrual_start_dts[0] == accrual_start_dt
    assert cds.payment_dts[0] == payment_dt
    assert cds.accrued_days(trade_dt) == accrued_days

    expected_accrued = accrued_days / 360.0 * 0.01 * notional
    assert cds.accrued_interest(trade_dt) == pytest.approx(expected_accrued)


def test_first_coupon_when_imm_date_is_a_holiday():

    # Wednesday 20 March 2024 is a holiday in Japan
    trade_dt = Date(19, 3, 2024)
    step_in_dt = Date(20, 3, 2024)
    cds = CDS(step_in_dt, Date(20, 6, 2029), 0.01, calendar_type=CalendarTypes.JAPAN)

    assert cds.accrual_start_dts[0] == Date(20, 12, 2023)
    assert cds.payment_dts[0] == Date(21, 3, 2024)
    assert cds.accrued_days(trade_dt) == 91


@pytest.mark.parametrize("cds_model", [CDSModelTypes.ISDA, CDSModelTypes.MIDPOINT])
def test_value_matches_same_contract_traded_earlier(cds_model):

    # Traded on the Friday before a Saturday IMM date
    trade_dt = Date(19, 6, 2026)
    step_in_dt = Date(20, 6, 2026)
    earlier_step_in_dt = Date(2, 3, 2026)
    maturity_dt = Date(20, 6, 2031)
    recovery_rate = 0.4
    discount_curve = FlatDiscountCurve(trade_dt, 0.03)

    curve = CDSCurve(
        trade_dt,
        [CDS(step_in_dt, maturity_dt, 0.02)],
        discount_curve,
        recovery_rate,
        cds_model=cds_model,
    )
    reference_curve = CDSCurve(
        trade_dt,
        [CDS(earlier_step_in_dt, maturity_dt, 0.02)],
        discount_curve,
        recovery_rate,
        cds_model=cds_model,
    )

    assert curve.survival_prob(maturity_dt) == pytest.approx(
        reference_curve.survival_prob(maturity_dt), rel=1e-10
    )

    cds = CDS(step_in_dt, maturity_dt, 0.01, 10_000_000.0)
    reference = CDS(earlier_step_in_dt, maturity_dt, 0.01, 10_000_000.0)

    cash = cds.cash_settlement_amount(trade_dt, reference_curve, recovery_rate)
    expected_cash = reference.cash_settlement_amount(trade_dt, reference_curve, recovery_rate)

    assert cash == pytest.approx(expected_cash, rel=1e-10)
