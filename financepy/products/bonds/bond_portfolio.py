########################################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
########################################################################################

from math import fsum, isfinite
from numbers import Real

import numpy as np

from ...market.curves.discount_curve import DiscountCurve
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.global_vars import G_BASIS_POINT, G_SMALL
from ...utils.helpers import check_argument_types
from .bond import Bond

########################################################################################


class BondPortfolio:
    """Fixed coupon bonds in one currency, valued on a common discount curve.

    Holdings are signed face amounts, with negative amounts for short positions.
    The caller must ensure all amounts are in the same currency. Risk measures
    reprice the portfolio with the curve's bump_parallel method at +/- 1 bp.
    Both raise FinError when the absolute value is at most G_SMALL times the
    sum of absolute face amounts, since normalising by it is unstable.
    """

    def __init__(self, bonds: list, face_amounts: list | np.ndarray) -> None:
        """Pair each Bond with its face amount, in the same order."""

        check_argument_types(BondPortfolio.__init__, locals())

        if not bonds:
            raise FinError("A bond portfolio cannot be empty.")

        # BondInflation also inherits from Bond but needs inflation data.
        if any(type(bond) is not Bond for bond in bonds):
            raise FinError("Portfolio members must be fixed coupon Bond objects.")

        if isinstance(face_amounts, np.ndarray) and face_amounts.ndim != 1:
            raise FinError("Face amounts must be one-dimensional.")

        if len(bonds) != len(face_amounts):
            raise FinError("Each bond must have a face amount.")

        for face in face_amounts:
            if isinstance(face, bool) or not isinstance(face, Real) or not isfinite(face):
                raise FinError("Face amounts must be finite real numbers.")

        self.bonds = tuple(bonds)
        self.face_amounts = tuple(float(face) for face in face_amounts)

    ####################################################################################

    def dirty_price_from_discount_curve(
        self, settle_dt: Date, discount_curve: DiscountCurve
    ) -> float:
        """Return the total dirty value in currency units at settlement.

        Each bond discounts its payments to settlement and quotes a price
        per 100 of face. Scale that quote by the holding divided by par.
        """

        check_argument_types(self.dirty_price_from_discount_curve, locals())

        return fsum(
            face / bond.par * bond.dirty_price_from_discount_curve(settle_dt, discount_curve)
            for bond, face in zip(self.bonds, self.face_amounts)
        )

    ####################################################################################

    def _bumped_prices(self, settle_dt, discount_curve):
        """Reprice all holdings on the same down and up curves."""

        price = self.dirty_price_from_discount_curve(settle_dt, discount_curve)
        gross_face = fsum(abs(face) for face in self.face_amounts)
        if abs(price) <= G_SMALL * gross_face:
            raise FinError("Cannot normalise risk for a portfolio with zero value.")

        down = discount_curve.bump_parallel(-G_BASIS_POINT)
        up = discount_curve.bump_parallel(G_BASIS_POINT)
        price_down = self.dirty_price_from_discount_curve(settle_dt, down)
        price_up = self.dirty_price_from_discount_curve(settle_dt, up)
        return price_down, price, price_up

    ####################################################################################

    def effective_duration(self, settle_dt: Date, discount_curve: DiscountCurve) -> float:
        """Effective duration in years, estimated as -P'(0)/P(0) for a parallel shift."""

        price_down, price, price_up = self._bumped_prices(settle_dt, discount_curve)
        return (price_down - price_up) / (2.0 * G_BASIS_POINT * price)

    ####################################################################################

    def convexity(self, settle_dt: Date, discount_curve: DiscountCurve) -> float:
        """Effective convexity in years squared, estimated as P''(0)/P(0) for a parallel shift."""

        price_down, price, price_up = self._bumped_prices(settle_dt, discount_curve)
        return (price_down - 2.0 * price + price_up) / (G_BASIS_POINT**2 * price)
