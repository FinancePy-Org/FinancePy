# Copyright (C) 2018-2026 Dominic O'Kane

"""The CDS legs must use the discount factors of the curve they are given,
whatever its interpolation or day count."""

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.composite_discount_curve import CompositeDiscountCurve
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.market.curves.ns_discount_curve import NSDiscountCurve
from financepy.market.curves.pwf_discount_curve import PWFDiscountCurve
from financepy.market.curves.pwl_discount_curve import PWLDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.global_types import CDSModelTypes

VALUE_DT = Date(15, 7, 2026)
YEARS = [1, 3, 5, 10]
RATES = [0.01, 0.03, 0.045, 0.052]
DATES = [VALUE_DT.add_years(y) for y in YEARS]


def _node_curve(interp_type):
    dts = [VALUE_DT] + DATES
    times = np.array([(dt - VALUE_DT) / 365 for dt in dts])
    dfs = np.exp(-np.array([RATES[0]] + RATES) * times)
    return DiscountCurve(VALUE_DT, dts, dfs, interp_type)


CURVES = {
    "flat_fwd": lambda: _node_curve(InterpTypes.FLAT_FWD_RATES),
    "linear_zero": lambda: _node_curve(InterpTypes.LINEAR_ZERO_RATES),
    "pchip": lambda: _node_curve(InterpTypes.PCHIP_ZERO_RATES),
    "nelson_siegel": lambda: NSDiscountCurve(VALUE_DT, 0.05, -0.04, 0.03, 2.0),
    "piecewise_flat": lambda: PWFDiscountCurve(VALUE_DT, DATES, RATES),
    "piecewise_linear": lambda: PWLDiscountCurve(VALUE_DT, DATES, RATES),
    "act_360": lambda: FlatDiscountCurve(
        VALUE_DT, 0.05, curve_dc_type=DayCountTypes.ACT_360
    ),
    "composite": lambda: CompositeDiscountCurve(
        [
            _node_curve(InterpTypes.FLAT_FWD_RATES),
            FlatDiscountCurve(VALUE_DT, 0.01),
        ]
    ),
}


def _daily_curve(curve):
    """The same discount factors on every day, so interpolation is irrelevant"""
    dts = [VALUE_DT.add_days(i) for i in range(11 * 365)]
    dfs = np.array([curve.df(dt) for dt in dts])
    return DiscountCurve(VALUE_DT, dts, dfs, InterpTypes.FLAT_FWD_RATES)


def _legs(libor_curve, cds_model):
    contracts = [
        CDS(VALUE_DT, tenor, cpn)
        for tenor, cpn in (("1Y", 0.01), ("5Y", 0.03), ("10Y", 0.04))
    ]
    issuer_curve = CDSCurve(
        VALUE_DT, contracts, libor_curve, 0.40, cds_model=cds_model
    )
    cds = CDS(VALUE_DT, "10Y", 0.01)
    prot_pv = cds.prot_leg_pv(VALUE_DT, issuer_curve, 0.40) / cds.notional
    return np.append(cds.rpv01(VALUE_DT, issuer_curve), prot_pv)


@pytest.mark.parametrize(
    "cds_model", [CDSModelTypes.OKANE_TURNBULL, CDSModelTypes.ISDA]
)
@pytest.mark.parametrize("name", CURVES)
def test_cds_legs_use_the_curve_discount_factors(name, cds_model):
    curve = CURVES[name]()
    expected = _legs(_daily_curve(curve), cds_model)
    np.testing.assert_allclose(_legs(curve, cds_model), expected, rtol=1e-9)
