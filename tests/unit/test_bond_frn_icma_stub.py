# Copyright (C) 2018-2026 Dominic O'Kane

import numpy as np

from financepy.products.bonds.bond_frn import BondFRN
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes


def _icma_frn(issue_dt, maturity_dt):
    return BondFRN(
        issue_dt,
        maturity_dt,
        0.0,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_ACT_ICMA,
    )


def test_icma_short_first_period_earns_part_of_a_coupon():
    # Issued 15 Sep 2025, so the first period to 15 Oct 2025 has 30 days of the
    # 92 day regular quarter that starts on 15 Jul 2025 (ICMA Rule 251)
    issue_dt = Date(15, 9, 2025)
    settle_dt = Date(14, 10, 2025)
    bond = _icma_frn(issue_dt, Date(15, 10, 2027))

    accrued = bond.accrued_interest(settle_dt, 0.04) * 100.0
    assert np.isclose(accrued, 4.0 * 29 / (4 * 92))
    assert bond.accrued_days == 29
    assert np.isclose(bond.alpha, 1 / 92)

    # The next coupon is 5% and the later ones are at the index, so the note
    # is worth that coupon plus par on 15 Oct, discounted over the days left
    for dt, days_left in [(issue_dt, 30), (settle_dt, 1)]:
        dirty_price = bond.dirty_price_from_dm(dt, 0.05, 0.04, 0.04, 0.0)
        expected = 100.0 * (1.0 + 0.05 * 30 / (4 * 92))
        expected /= 1.0 + 0.04 * days_left / (4 * 92)
        assert np.isclose(dirty_price, expected, rtol=1e-12, atol=0.0)


def test_icma_regular_period_before_a_month_end_coupon():
    # Due 30 April, so the regular period before the first coupon of
    # 31 January 2026 starts on the month end of 31 October, 92 days earlier
    bond = _icma_frn(Date(15, 12, 2025), Date(30, 4, 2027))

    accrued = bond.accrued_interest(Date(16, 12, 2025), 0.04) * 100.0
    assert np.isclose(accrued, 4.0 * 1 / (4 * 92))
