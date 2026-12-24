import pytest

from financepy.products.bonds.bond_zero import BondZero
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes

ISSUE_DT = Date(15, 1, 2020)
MATURITY_DT = Date(15, 1, 2030)


@pytest.mark.parametrize(
    "settle_dt, years",
    [
        (Date(15, 1, 2025), 5.0),
        (Date(15, 7, 2027), 2.0 + 184 / 365),
        (Date(15, 7, 2029), 184 / 365),
    ],
)
def test_act_act_icma_counts_annual_periods_to_maturity(settle_dt, years):
    """ZERO frequency has no coupon periods, so ICMA counts annual ones."""
    bond = BondZero(ISSUE_DT, MATURITY_DT, 60.0, DayCountTypes.ACT_ACT_ICMA)

    assert bond.macaulay_duration(settle_dt, 0.05) == pytest.approx(years)

    price = bond.clean_price_from_ytm(settle_dt, 0.05)
    assert bond.dirty_price_from_ytm(settle_dt, 0.05) < 100.0
    assert bond.yield_to_maturity(settle_dt, price) == pytest.approx(0.05)


def test_act_act_icma_current_yield_is_positive():
    bond = BondZero(ISSUE_DT, MATURITY_DT, 60.0, DayCountTypes.ACT_ACT_ICMA)

    # 40 of discount over 10 years on a price of 80
    assert bond.zero_current_yield(80.0) == pytest.approx(0.05)


def test_act_act_icma_leap_day_maturity():
    bond = BondZero(ISSUE_DT, Date(29, 2, 2032), 60.0, DayCountTypes.ACT_ACT_ICMA)

    # the current annual period runs from 28 Feb 2031 to 29 Feb 2032
    years = bond.macaulay_duration(Date(1, 6, 2031), 0.05)
    assert years == pytest.approx(273 / 366)


def test_act_act_icma_at_maturity_is_priced_at_par():
    bond = BondZero(ISSUE_DT, MATURITY_DT, 60.0, DayCountTypes.ACT_ACT_ICMA)

    assert bond.dirty_price_from_ytm(MATURITY_DT, 0.05) == pytest.approx(100.0)
