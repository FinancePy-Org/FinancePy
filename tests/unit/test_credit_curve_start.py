# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

"""CDS, CDS options and CDS baskets with curves that start before the valuation date."""

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.products.credit.cds_basket import CDSBasket
from financepy.products.credit.cds_index_option import CDSIndexOption
from financepy.products.credit.cds_option import CDSOption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import CDSModelTypes

ANCHOR_DT = Date(20, 6, 2025)
VALUE_DT = Date(5, 1, 2026)
EXPIRY_DT = Date(20, 12, 2026)
MATURITY_DT = Date(20, 12, 2030)
RECOVERY = 0.4
SPREADS = {1: 0.005, 3: 0.010, 5: 0.015, 7: 0.017}

# Spreads and interest rates rise with maturity. If they were flat, reading a
# curve from ANCHOR_DT instead of VALUE_DT would hardly change the value of the CDS legs.
NODE_DTS = [ANCHOR_DT.add_years(n) for n in (1, 3, 5, 7)]
ZERO_RATES = np.array([0.01, 0.025, 0.035, 0.04])


########################################################################################


def curve_at_anchor(
    cds_model=CDSModelTypes.OKANE_TURNBULL, scale=1.0, dc_type=DayCountTypes.ACT_365F
):
    """A credit curve built from CDS quotes on ANCHOR_DT, about six months before the
    valuation date. scale multiplies the quotes, to give credits different curves."""

    times = np.array([(dt - ANCHOR_DT) / 365.0 for dt in NODE_DTS])
    libor = DiscountCurve(ANCHOR_DT, NODE_DTS, np.exp(-ZERO_RATES * times))
    contracts = [
        CDS(ANCHOR_DT, ANCHOR_DT.add_years(n), scale * s) for n, s in SPREADS.items()
    ]
    return CDSCurve(ANCHOR_DT, contracts, libor, RECOVERY, cds_model=cds_model, dc_type=dc_type)


def curve_at_valuation(curve):
    """Rebuild a curve that starts before VALUE_DT so that it starts on VALUE_DT. The
    interest rates and default risk after VALUE_DT do not change. Discount factors and
    survival probabilities are divided by their values on VALUE_DT, so they start at 1.
    A product must therefore have equal values on the original and the rebuilt curve."""

    libor = curve.libor_curve
    dfs = np.array([libor.df(dt) / libor.df(VALUE_DT) for dt in NODE_DTS])
    t0 = (VALUE_DT - ANCHOR_DT) / 365.0

    rebuilt = CDSCurve(
        VALUE_DT, [], DiscountCurve(VALUE_DT, NODE_DTS, dfs), RECOVERY,
        cds_model=curve.cds_model,
    )
    rebuilt.set_times(np.append(0.0, curve._times[1:] - t0))
    rebuilt.set_qs(np.append(1.0, curve._qs[1:] / curve.survival_prob(t0)))
    return rebuilt


########################################################################################


# Values a CDS on a curve that starts before the valuation date, and on that curve rebuilt
# to start on it. Every result of the CDS must agree. Each CDS model has its own pricing
# code, so both models are tested.
@pytest.mark.parametrize("cds_model", list(CDSModelTypes))
def test_cds_does_not_depend_on_the_curve_start(cds_model):

    curve = curve_at_anchor(cds_model)
    rebuilt = curve_at_valuation(curve)
    cds = CDS(VALUE_DT, MATURITY_DT, 0.01)

    for value in (
        lambda c: cds.prot_leg_pv(VALUE_DT, c, RECOVERY),
        lambda c: cds.rpv01(VALUE_DT, c),
        lambda c: cds.value(VALUE_DT, c, RECOVERY),
        lambda c: cds.upfront(VALUE_DT, c, RECOVERY),
        lambda c: cds.cash_settlement_amount(VALUE_DT, c, RECOVERY),
        lambda c: cds.clean_price(VALUE_DT, c, RECOVERY),
    ):
        assert value(curve) == pytest.approx(value(rebuilt), rel=1e-9)


# Prints the payments of a CDS on a curve that starts before the valuation date, and on
# that curve rebuilt to start on it. The printed tables must be identical.
def test_cds_print_payments_does_not_depend_on_the_curve_start(capsys):

    curve = curve_at_anchor()
    cds = CDS(VALUE_DT, MATURITY_DT, 0.01)

    cds.print_payments(VALUE_DT, curve)
    printed = capsys.readouterr().out
    cds.print_payments(VALUE_DT, curve_at_valuation(curve))
    assert printed == capsys.readouterr().out


########################################################################################


# Values an option to buy protection on a curve that starts before the valuation date, and
# on that curve rebuilt to start on it. Without knockout, the option also pays if the credit
# defaults before expiry. CDSOption works out that part itself outside the CDS code, and
# must read the curve like the CDS code for every day count of the curve.
@pytest.mark.parametrize("dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360])
def test_cds_option_does_not_depend_on_the_curve_start(dc_type):

    curve = curve_at_anchor(dc_type=dc_type)
    rebuilt = curve_at_valuation(curve)
    option = CDSOption(EXPIRY_DT, MATURITY_DT, 0.015, knockout_flag=False)

    v = option.value(VALUE_DT, curve, 0.3)
    assert v == pytest.approx(option.value(VALUE_DT, rebuilt, 0.3), rel=1e-9)


# Values an option on two discount curves with equal discount factors on every date. One
# measures time with ACT/365F and the other with ACT/360. The option values must agree.
def test_cds_option_does_not_depend_on_the_discount_curve_day_count():

    option = CDSOption(EXPIRY_DT, MATURITY_DT, 0.015, knockout_flag=False)
    values = []
    for rate, dc_type in (
        (0.03 * 365.0 / 360.0, DayCountTypes.ACT_365F),
        (0.03, DayCountTypes.ACT_360),
    ):
        libor = FlatDiscountCurve(VALUE_DT, rate, FrequencyTypes.CONTINUOUS, dc_type)
        contracts = [CDS(VALUE_DT, VALUE_DT.add_years(n), s) for n, s in SPREADS.items()]
        curve = CDSCurve(VALUE_DT, contracts, libor, RECOVERY)
        values.append(option.value(VALUE_DT, curve, 0.3))

    assert values[0] == pytest.approx(values[1], rel=1e-9)


# Values an index option on an index curve that starts before the valuation date, and on
# that curve rebuilt to start on it. value_adjusted_black also takes a separate discount
# curve, and requires a discount curve that starts on the valuation date. The index curve
# must be read like in the CDS code for every day count of the curve.
@pytest.mark.parametrize("dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360])
def test_cds_index_option_does_not_depend_on_the_curve_start(dc_type):

    curve = curve_at_anchor(dc_type=dc_type)
    rebuilt = curve_at_valuation(curve)
    option = CDSIndexOption(EXPIRY_DT, MATURITY_DT, 0.01, 0.015)

    v, ref = (
        option.value_adjusted_black(VALUE_DT, c, RECOVERY, rebuilt.libor_curve, 0.3)
        for c in (curve, rebuilt)
    )
    assert v == pytest.approx(ref, rel=1e-9)


########################################################################################


# Values a basket of three credits on curves that start before the valuation date, and on
# those curves rebuilt to start on it, with the Gaussian and the Student-t copula. The
# curves are used twice, so this also fails if the first valuation changes them.
def test_basket_mc_does_not_depend_on_the_curve_start():

    curves = [curve_at_anchor(scale=s) for s in (0.8, 1.0, 1.5)]
    rebuilt = [curve_at_valuation(curve) for curve in curves]
    basket = CDSBasket(VALUE_DT, MATURITY_DT, 3, 2, running_cpn=100.0)
    corr = np.full((3, 3), 0.3) + 0.7 * np.eye(3)

    # The draws are the same, so the values agree to rounding
    v = basket.value_gaussian_mc(VALUE_DT, curves, corr, 2000, 42)
    assert v == pytest.approx(basket.value_gaussian_mc(VALUE_DT, rebuilt, corr, 2000, 42), rel=1e-9)

    v = basket.value_student_t_mc(VALUE_DT, curves, corr, 5, 2000, 42)
    assert v == pytest.approx(basket.value_student_t_mc(VALUE_DT, rebuilt, corr, 5, 2000, 42), rel=1e-9)


########################################################################################


# Reads a curve that has no more nodes after the valuation date. The last hazard rate (0.03 here)
# must continue, or the default risk would be lost.
# "before": the last node is before the valuation date.
# "just after": the last node is on the valuation date, but later by a rounding error.
@pytest.mark.parametrize("last", ["before", "just after"])
def test_survival_nodes_without_a_later_node(last):

    t0 = (VALUE_DT - ANCHOR_DT) / 365.0
    end = {"before": 0.5 * t0, "just after": np.nextafter(t0, 1.0)}[last]
    curve = CDSCurve(ANCHOR_DT, [], curve_at_anchor().libor_curve, RECOVERY)
    curve.set_times(np.array([0.0, 0.5 * end, end]))
    curve.set_qs(np.exp(-end * np.array([0.0, 0.005, 0.02])))

    times, qs = curve.survival_nodes(VALUE_DT)

    assert (times[0], qs[0]) == (0.0, 1.0)
    assert times[-1] > 0.0
    assert -np.log(qs[-1]) / times[-1] == pytest.approx(0.03, rel=1e-9)
