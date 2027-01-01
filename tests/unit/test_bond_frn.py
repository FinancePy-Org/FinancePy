# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np

from financepy.utils.date import Date
from financepy.products.bonds.bond_frn import BondFRN
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.day_count import DayCountTypes

########################################################################################


def test_bond_frn_1():

    # https://data.bloomberglp.com/bat/sites/3/2017/07/SF-2017_Paul-Fjeldsted.pdf
    issue_dt = Date(10, 11, 2010)
    maturity_dt = Date(10, 11, 2021)
    quoted_margin = 0.0025
    freq_type = FrequencyTypes.QUARTERLY
    dc_type = DayCountTypes.THIRTY_E_360

    bond = BondFRN(issue_dt, maturity_dt, quoted_margin, freq_type, dc_type)

    clean_price = 96.793
    reset_ibor = 0.0143456 - quoted_margin
    current_ibor = 0.0120534
    future_ibors = 0.0130522

    settle_dt = Date(21, 7, 2017)

    dm = bond.discount_margin(
        settle_dt, reset_ibor, current_ibor, future_ibors, clean_price
    )

    assert round(dm * 10000, 4) == 103.1985

    dirty_price = bond.dirty_price_from_dm(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(dirty_price, 4) == 97.0266

    last_coupon_dt = bond._pcd
    assert last_coupon_dt == Date(10, 5, 2017)

    accddays = bond.accrued_days
    assert accddays == 71

    accd_amount = bond.accrued_int
    assert round(accd_amount, 4) == 0.0023

    principal = bond.principal(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(principal, 4) == 96.7930

    duration = bond.dollar_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(duration, 4) == 5.1148

    modified_duration = bond.modified_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(modified_duration, 4) == 0.0527

    macaulay_duration = bond.macaulay_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(macaulay_duration, 4) == 0.0530

    convexity = bond.convexity_from_dm(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(convexity, 4) == 18.5050

    duration = bond.dollar_credit_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(duration, 4) == 401.0636

    modified_duration = bond.modified_credit_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(modified_duration, 4) == 4.1335


########################################################################################


def test_bond_frn_2():

    # https://ebrary.net/14293/economics/actual_floater
    issue_dt = Date(28, 3, 2000)
    settle_dt = Date(28, 3, 2014)
    maturity_dt = Date(3, 2, 2021)
    quoted_margin = 0.0020
    freq_type = FrequencyTypes.SEMI_ANNUAL
    dc_type = DayCountTypes.THIRTY_E_360_ISDA

    bond = BondFRN(issue_dt, maturity_dt, quoted_margin, freq_type, dc_type)

    clean_price = 93.08
    reset_ibor = 0.00537 - quoted_margin
    current_ibor = 0.027558
    future_ibors = 0.03295

    dm = bond.discount_margin(
        settle_dt, reset_ibor, current_ibor, future_ibors, clean_price
    )

    assert round(dm * 10000, 4) == 123.0623

    dirty_price = bond.dirty_price_from_dm(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(dirty_price, 4) == 93.1315

    last_coupon_dt = bond._pcd
    assert last_coupon_dt == Date(3, 2, 2014)

    accddays = bond.accrued_days
    assert accddays == 55

    accd_amount = bond.accrued_int
    assert round(accd_amount, 4) == 0.0005

    principal = bond.principal(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(principal, 4) == 93.0800

    duration = bond.dollar_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(duration, 4) == 31.8958

    modified_duration = bond.modified_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(modified_duration, 4) == 0.3425

    macaulay_duration = bond.macaulay_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(macaulay_duration, 4) == 0.3452

    convexity = bond.convexity_from_dm(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(convexity, 4) == 41.8182

    principal = bond.principal(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(principal, 4) == 93.0800

    duration = bond.dollar_credit_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(duration, 4) == 563.2624

    modified_duration = bond.modified_credit_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    assert round(modified_duration, 4) == 6.0480


########################################################################################


def test_bond_frn_principal_scales_with_face_without_prior_state():
    issue_dt = Date(10, 11, 2010)
    maturity_dt = Date(10, 11, 2021)
    settle_dt = Date(21, 7, 2017)
    quoted_margin = 0.0025
    reset_ibor = 0.0143456 - quoted_margin
    current_ibor = 0.0120534
    future_ibor = 0.0130522
    dm = 0.01031985

    clean_price_bond = BondFRN(
        issue_dt,
        maturity_dt,
        quoted_margin,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.THIRTY_E_360,
    )
    clean_price = clean_price_bond.clean_price_from_dm(
        settle_dt, reset_ibor, current_ibor, future_ibor, dm
    )

    bond = BondFRN(
        issue_dt,
        maturity_dt,
        quoted_margin,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.THIRTY_E_360,
    )
    principal_1 = bond.principal(
        settle_dt, reset_ibor, current_ibor, future_ibor, dm, 1.0
    )
    principal_100 = bond.principal(
        settle_dt, reset_ibor, current_ibor, future_ibor, dm, 100.0
    )
    principal_million = bond.principal(
        settle_dt, reset_ibor, current_ibor, future_ibor, dm, 1_000_000.0
    )
    assert np.isclose(principal_1, clean_price / bond.par)
    assert np.isclose(principal_100, clean_price)
    assert np.isclose(
        principal_million, clean_price * 1_000_000.0 / bond.par
    )


########################################################################################

def test_bond_frn_dm_pricing_without_prior_accrued_call():
    """Pricing from a discount margin must not depend on accrued_interest
    having been called first to set the coupon period."""

    issue_dt = Date(20, 10, 2024)
    maturity_dt = Date(20, 10, 2030)
    bond = BondFRN(
        issue_dt, maturity_dt, 0.0, FrequencyTypes.QUARTERLY, DayCountTypes.ACT_360
    )
    settle_dt = Date(20, 10, 2026)

    fresh = bond.dirty_price_from_dm(settle_dt, 0.04, 0.04, 0.04, 0.0)

    bond_primed = BondFRN(
        issue_dt, maturity_dt, 0.0, FrequencyTypes.QUARTERLY, DayCountTypes.ACT_360
    )
    bond_primed.accrued_interest(settle_dt, 0.04)
    primed = bond_primed.dirty_price_from_dm(settle_dt, 0.04, 0.04, 0.04, 0.0)

    # On a coupon date, a zero-margin FRN discounted at its own index is at par
    assert fresh == primed
    assert abs(fresh - 100.0) < 1e-9

    # The coupon period must follow the settlement date, not a stale one
    later = Date(20, 1, 2029)
    bond.dirty_price_from_dm(later, 0.04, 0.04, 0.04, 0.0)
    assert bond._pcd == Date(20, 1, 2029)
    assert bond._ncd == Date(20, 4, 2029)

########################################################################################


def test_bond_frn_act_act_icma_dm_pricing():
    """BondFRN DM pricing and margin solving must support ACT_ACT_ICMA."""

    issue_dt = Date(15, 1, 2024)
    maturity_dt = Date(15, 1, 2028)
    bond = BondFRN(
        issue_dt,
        maturity_dt,
        0.0,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_ACT_ICMA,
    )

    # On a coupon date, a zero-margin FRN discounted at its index is at par
    assert np.isclose(
        bond.dirty_price_from_dm(issue_dt, 0.04, 0.04, 0.04, 0.0), 100.0
    )

    # Mid-period: 15-Apr-2024 to 15-Jul-2024 is 91 days out of 182
    settle_dt = Date(15, 4, 2024)
    expected_dp = 100.0 * (1.0 + 0.04 * 0.5) / (1.0 + 0.04 * 0.25)
    dp = bond.dirty_price_from_dm(settle_dt, 0.04, 0.04, 0.04, 0.0)
    assert np.isclose(dp, expected_dp)

    # Discount margin round-trip must succeed and recover the clean price
    target_clean_price = 99.5
    dm = bond.discount_margin(
        settle_dt, 0.04, 0.04, 0.04, target_clean_price
    )
    recovered_clean = bond.clean_price_from_dm(
        settle_dt, 0.04, 0.04, 0.04, dm
    )
    assert np.isclose(recovered_clean, target_clean_price)


########################################################################################


def test_bond_frn_act_365l_quarterly_uses_freq_and_ref_date():
    """ACT_365L must receive dt3 and self.freq_type so non-annual periods
    ending in a leap year use a 366-day denominator even before Feb 29."""

    issue_dt = Date(15, 11, 2023)
    maturity_dt = Date(15, 5, 2024)
    bond = BondFRN(
        issue_dt,
        maturity_dt,
        0.0,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_365L,
    )

    assert np.isclose(
        bond.dirty_price_from_dm(issue_dt, 0.04, 0.04, 0.04, 0.0), 100.0
    )

    # 15-Nov-2023 -> 15-Feb-2024 (92d) and 15-Feb-2024 -> 15-May-2024 (90d) both
    # end in leap year 2024 so quarterly ACT_365L uses 366 in every period.
    settle_dt = Date(15, 12, 2023)
    alpha_rem = 62.0 / 366.0
    alpha_1 = 92.0 / 366.0
    alpha_2 = 90.0 / 366.0
    df_1 = 1.0 / (1.0 + alpha_rem * (0.04 + 0.02))
    df_2 = df_1 / (1.0 + alpha_2 * (0.04 + 0.02))
    expected_dp = 100.0 * (0.05 * alpha_1 * df_1 + (1.0 + 0.04 * alpha_2) * df_2)
    dp = bond.dirty_price_from_dm(settle_dt, 0.05, 0.04, 0.04, 0.02)
    assert np.isclose(dp, expected_dp, rtol=1e-12, atol=1e-12)


########################################################################################


def test_bond_frn_month_end_maturity_keeps_month_end_coupons():
    """The US Treasury 2-year FRN 91282CMX6, dated 30 April 2025 and due 30
    April 2027, pays on month ends. Its Treasury daily index starts a new
    interest period on 31 July 2025, not on 30 July:
    https://fiscaldata.treasury.gov/datasets/frn-daily-indexes/"""

    bond = BondFRN(
        Date(30, 4, 2025),
        Date(30, 4, 2027),
        0.0016,
        FrequencyTypes.QUARTERLY,
        DayCountTypes.ACT_360,
    )

    assert bond.cpn_dts == [
        Date(30, 4, 2025),
        Date(31, 7, 2025),
        Date(31, 10, 2025),
        Date(31, 1, 2026),
        Date(30, 4, 2026),
        Date(31, 7, 2026),
        Date(31, 10, 2026),
        Date(31, 1, 2027),
        Date(30, 4, 2027),
    ]

    # One day of interest on 1 August 2025. At that day's rate of 4.445935706%
    # the Treasury publishes 0.012349821 per 100.
    accrued = bond.accrued_interest(Date(1, 8, 2025), 0.04445935706) * 100.0
    assert np.isclose(accrued, 0.012349821, rtol=0.0, atol=1e-9)


########################################################################################


def test_bond_frn_convexity_from_dm_bumps_the_discount_margin():

    # The convexity from the discount margin is (1/P) d2P/dDM2, so it has to
    # pair with the credit duration. Bumping the Ibor fixing instead measures
    # the rate convexity, which is a different quantity, and that is what this
    # test rules out.

    issue_dt = Date(10, 11, 2010)
    maturity_dt = Date(10, 11, 2021)
    quoted_margin = 0.0025
    freq_type = FrequencyTypes.QUARTERLY
    dc_type = DayCountTypes.THIRTY_E_360

    bond = BondFRN(issue_dt, maturity_dt, quoted_margin, freq_type, dc_type)

    settle_dt = Date(21, 7, 2017)
    reset_ibor = 0.0143456 - quoted_margin
    current_ibor = 0.0120534
    future_ibors = 0.0130522

    dm = bond.discount_margin(
        settle_dt, reset_ibor, current_ibor, future_ibors, 96.793
    )

    def price(discount_margin):
        return bond.dirty_price_from_dm(
            settle_dt, reset_ibor, current_ibor, future_ibors, discount_margin
        )

    p = price(dm)

    convexity = bond.convexity_from_dm(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    # An independent second difference of the price function, taken at two step
    # sizes and Richardson extrapolated, so the reference does not depend on the
    # bump the implementation uses.
    def second_difference(h):
        return (price(dm - h) - 2.0 * p + price(dm + h)) / h / h / p

    reference = (4.0 * second_difference(5e-5) - second_difference(1e-4)) / 3.0

    assert abs(convexity - reference) < 1e-4 * abs(reference)

    # A second order Taylor expansion in the discount margin has to match an
    # actual price move: dP/P = -MD_credit * dDM + 0.5 * C * dDM**2.
    modified_credit_duration = bond.modified_credit_duration(
        settle_dt, reset_ibor, current_ibor, future_ibors, dm
    )

    for h in (1e-4, 5e-4, 1e-3):
        actual = (price(dm + h) - p) / p
        taylor = -modified_credit_duration * h + 0.5 * convexity * h * h
        assert abs(actual - taylor) < 2e-6

    # The rate convexity, the same second difference taken in the Ibor fixing,
    # is a different number and is what the implementation used to return.
    rate_convexity = (
        bond.dirty_price_from_dm(
            settle_dt, reset_ibor, current_ibor - 1e-4, future_ibors, dm
        )
        - 2.0 * p
        + bond.dirty_price_from_dm(
            settle_dt, reset_ibor, current_ibor + 1e-4, future_ibors, dm
        )
    ) / 1e-4 / 1e-4 / p

    assert abs(convexity - rate_convexity) > 1.0
