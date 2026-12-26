"""The fitted curve must use the coupons that the bond buyer is owed."""

import pytest

from financepy.market.curves.bond_parametric_discount_curve import (
    BondParametricDiscountCurve,
    CurveFitTypes,
)
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.bonds.bond import Bond
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes


@pytest.mark.parametrize(
    "anchor_dt",
    [
        Date(20, 2, 2025),  # before the ex-dividend date of the 7 March coupon
        Date(26, 2, 2025),  # ex-dividend
        Date(7, 9, 2025),  # coupon date on a Sunday, paid the next day
    ],
)
def test_fit_reprices_bonds_priced_off_a_flat_curve(anchor_dt):
    bonds = [
        Bond(
            Date(7, 3, 2020),
            Date(7, 3, year),
            0.05,
            FrequencyTypes.SEMI_ANNUAL,
            DayCountTypes.ACT_ACT_ICMA,
            10,
            CalendarTypes.WEEKEND,
        )
        for year in (2026, 2027, 2028, 2030, 2032)
    ]
    flat_curve = FlatDiscountCurve(anchor_dt, 0.05)
    prices = [bond.clean_price_from_discount_curve(anchor_dt, flat_curve) for bond in bonds]

    curve = BondParametricDiscountCurve(anchor_dt, bonds, prices, CurveFitTypes.CUBIC_POLYNOMIAL)

    fitted = [bond.clean_price_from_discount_curve(anchor_dt, curve) for bond in bonds]
    assert fitted == pytest.approx(prices, abs=1e-3)
    assert curve.rms_price_error() < 1e-3
