import numpy as np
import pytest

from financepy.market.volatility.equity_vol_surface import EquityVolSurface
from financepy.models.option_implied_dbn import option_implied_dbn
from financepy.utils.date import Date
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.math import normcdf

S, T, R, Q, VOL = 100.0, 1.0, 0.05, 0.02, 0.20


@pytest.mark.parametrize("dk", [0.25, 1.0, 4.0])
def test_masses_match_lognormal_distribution(dk):
    """With a flat volatility the masses f(K) * dK have to add up to one, and
    those below a strike to N(-d2), whatever the spacing of the strikes."""

    strikes = np.arange(1, int(400 / dk) + 1) * dk
    masses = option_implied_dbn(S, T, R, Q, strikes, np.full(len(strikes), VOL))

    assert masses.sum() == pytest.approx(1.0, abs=1e-6)

    # The mass at a strike stands for the interval of width dk around it
    k = 80.0 + dk / 2.0
    d2 = (np.log(S / k) + (R - Q - VOL**2 / 2.0) * T) / (VOL * np.sqrt(T))
    assert masses[strikes < k].sum() == pytest.approx(normcdf(-d2), abs=1e-3)


def test_equity_surface_distributions_sum_to_one():
    """FinDistribution.sum() should equal 1.0 for the entire distribution."""

    value_dt = Date(11, 1, 2021)
    expiry_dts = [Date(11, 7, 2021), Date(11, 1, 2022)]
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    vols = np.full((len(expiry_dts), len(strikes)), VOL)

    surface = EquityVolSurface(
        value_dt,
        S,
        FlatDiscountCurve(value_dt, R),
        FlatDiscountCurve(value_dt, Q),
        expiry_dts,
        strikes,
        vols,
    )

    for dbn in surface.implied_dbns(1.0, 401.0, 800):
        assert dbn.sum() == pytest.approx(1.0, abs=1e-4)
