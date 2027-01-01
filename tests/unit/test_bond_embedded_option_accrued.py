# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWTree
from financepy.products.bonds.bond import Bond
from financepy.products.bonds.bond_embedded_option import BondEmbeddedOption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes

# A bond that pays on 15 March and 15 September
issue_dt = Date(15, 3, 2020)
maturity_dt = Date(15, 3, 2030)
freq_type = FrequencyTypes.SEMI_ANNUAL
dc_type = DayCountTypes.THIRTY_360_BOND
rate = 0.03

models = [HWTree(0.01, 0.05, 400), BKTree(0.3, 0.05, 400), BDTTree(0.3, 400)]


def _monthly(first_dt):
    dts = [first_dt.add_months(i) for i in range(60)]
    return [dt for dt in dts if dt < maturity_dt]


########################################################################################


@pytest.mark.parametrize("model", models, ids=lambda m: type(m).__name__)
@pytest.mark.parametrize("settle_dt", [
    Date(20, 4, 2026), Date(1, 6, 2026), Date(3, 8, 2026), Date(14, 9, 2026),
])
def test_certain_call_pays_the_accrued_interest_since_the_last_coupon(model, settle_dt):
    """An 8% bond is called on the first call date when rates are 3%. The issuer
    then pays par plus the interest accrued since the previous coupon date. On the
    last settlement date a coupon is due the next day, before the first call."""

    curve = FlatDiscountCurve(settle_dt, rate, FrequencyTypes.CONTINUOUS)
    call_dts = _monthly(settle_dt.add_days(14))

    bond = BondEmbeddedOption(
        issue_dt, maturity_dt, 0.08, freq_type, dc_type,
        call_dts, np.full(len(call_dts), 100.0), [], np.array([]),
    )
    v, _ = bond.value(settle_dt, curve, model)

    straight = Bond(issue_dt, maturity_dt, 0.08, freq_type, dc_type)
    accrued = straight.accrued_interest(call_dts[0])
    expected = (100.0 + accrued) * curve.df(call_dts[0])
    for dt in straight.cpn_dts:
        if settle_dt < dt <= call_dts[0]:
            expected += 4.0 * curve.df(dt)

    # The tree moves the call date by up to half a time step, which is two days
    assert v == pytest.approx(expected, abs=0.06)


########################################################################################


@pytest.mark.parametrize("settle_dt, call_px, put_px", [
    (Date(20, 4, 2026), 100.9726, 100.0210),
    (Date(1, 6, 2026), 101.8827, 100.1347),
    (Date(3, 8, 2026), 103.2589, 100.3067),
])
def test_dirty_price_agrees_with_quantlib(settle_dt, call_px, put_px):
    """Prices from the QuantLib TreeCallableFixedRateBondEngine with the Hull-White
    model, clean exercise prices of par and 1500 time steps."""

    curve = FlatDiscountCurve(settle_dt, rate, FrequencyTypes.CONTINUOUS)
    dts = _monthly(settle_dt.add_days(14))
    prices = np.full(len(dts), 100.0)
    model = HWTree(0.01, 0.05, 400)

    callable_bond = BondEmbeddedOption(
        issue_dt, maturity_dt, 0.08, freq_type, dc_type, dts, prices, [], np.array([]),
    )
    puttable_bond = BondEmbeddedOption(
        issue_dt, maturity_dt, 0.01, freq_type, dc_type, [], np.array([]), dts, prices,
    )

    assert callable_bond.value(settle_dt, curve, model)[0] == pytest.approx(call_px, abs=0.06)
    assert puttable_bond.value(settle_dt, curve, model)[0] == pytest.approx(put_px, abs=0.06)
