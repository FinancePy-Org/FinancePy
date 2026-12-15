"""Survival probabilities bootstrapped by CDSCurve must not increase (#533)."""

import numpy as np
import pytest

from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.products.credit.cds import CDS
from financepy.utils.date import Date
from financepy.utils.error import FinError


ANCHOR_DT = Date(15, 1, 2026)
RECOVERY_RATE = 0.40
LIBOR_CURVE = FlatDiscountCurve(ANCHOR_DT, 0.03)
PV_TOL = 1e-5  # on the default notional of one million


def _curve(quotes):
    contracts = [
        CDS(ANCHOR_DT, ANCHOR_DT.add_years(years), spread)
        for years, spread in quotes
    ]
    return CDSCurve(ANCHOR_DT, contracts, LIBOR_CURVE, RECOVERY_RATE)


def _assert_admissible(curve):
    qs = curve._qs
    assert np.all(qs > 0.0)
    assert np.all(np.diff(qs) <= 0.0)

    fwd_hazards = -np.diff(np.log(qs)) / np.diff(curve._times)
    assert np.all(fwd_hazards >= 0.0)

    # Flat forward interpolation keeps the curve non-increasing between pillars
    grid = np.linspace(0.0, curve._times[-1], 1000)
    assert np.all(np.diff(curve.survival_prob(grid)) <= 1e-15)

    # Every calibration CDS still reprices exactly
    for cds in curve.cds_contracts:
        clean_pv = cds.value(ANCHOR_DT, curve, RECOVERY_RATE)[1]
        assert abs(clean_pv) < PV_TOL


@pytest.mark.parametrize(
    "quotes",
    [
        ((1, 0.010), (3, 0.015), (5, 0.020)),
        ((1, 0.050), (3, 0.030), (5, 0.025)),
    ],
    ids=["upward", "inverted"],
)
def test_survival_probabilities_are_non_increasing(quotes):
    _assert_admissible(_curve(quotes))


def _zero_hazard_spread():
    """2Y par spread when no default risk is added after the 1Y pillar."""
    curve = _curve(((1, 0.020), (2, 0.020)))
    q_1y = curve._qs[1]
    curve.set_qs(np.array([1.0, q_1y, q_1y]))
    two_year = curve.cds_contracts[1]
    return two_year.par_spread(ANCHOR_DT, curve, RECOVERY_RATE)


def test_zero_forward_hazard_rate():
    spread = _zero_hazard_spread()

    curve = _curve(((1, 0.020), (2, spread)))
    assert curve._qs[2] == pytest.approx(curve._qs[1], abs=1e-9)
    _assert_admissible(curve)

    curve = _curve(((1, 0.020), (2, spread + 0.0001)))
    assert curve._qs[2] < curve._qs[1]
    _assert_admissible(curve)


def test_spread_needing_negative_hazard_rate_raises():
    # These used to calibrate silently with Q(2Y) > Q(1Y)
    with pytest.raises(FinError, match="negative forward hazard rate"):
        _curve(((1, 0.100), (2, 0.040)))

    with pytest.raises(FinError, match="negative forward hazard rate"):
        _curve(((1, 0.020), (2, _zero_hazard_spread() - 0.0001)))


def test_spread_too_high_for_any_survival_probability_raises():
    # This used to fail with a ZeroDivisionError
    with pytest.raises(FinError, match="too high"):
        _curve(((1, 5.0),))
