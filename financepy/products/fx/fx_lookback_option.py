##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

from ...market.curves.discount_curve import DiscountCurve
from ...products.equity.equity_lookback_greeks import lookback_delta, lookback_gamma
from ...products.fx.fx_option import FXOption
from ...utils.date import Date

##########################################################################


class FXLookbackOption(FXOption):
    """Greeks of the fixed and floating strike FX lookback options. Their
    value() takes a volatility and not a model, and the running minimum or
    maximum. Theta and rho are inherited from FXOption."""

    def _spot_side(self):
        """1 if the spot must be at or above the running extreme, -1 if below."""

        raise NotImplementedError()

    ##########################################################################

    def delta(
        self,
        value_dt: Date,
        stock_price: float,
        domestic_curve: DiscountCurve,
        foreign_curve: DiscountCurve,
        volatility: float,
        stock_min_max: float,
    ):
        """Option delta, also defined when the spot is at the running extreme."""

        def value(s):
            return self.value(
                value_dt, s, domestic_curve, foreign_curve, volatility, stock_min_max
            )

        return lookback_delta(value, stock_price, stock_min_max, self._spot_side())

    ##########################################################################

    def gamma(
        self,
        value_dt: Date,
        stock_price: float,
        domestic_curve: DiscountCurve,
        foreign_curve: DiscountCurve,
        volatility: float,
        stock_min_max: float,
    ):
        """Option gamma, also defined when the spot is at the running extreme."""

        def value(s):
            return self.value(
                value_dt, s, domestic_curve, foreign_curve, volatility, stock_min_max
            )

        return lookback_gamma(value, stock_price, stock_min_max, self._spot_side())

    ##########################################################################

    def vega(
        self,
        value_dt: Date,
        stock_price: float,
        domestic_curve: DiscountCurve,
        foreign_curve: DiscountCurve,
        volatility: float,
        stock_min_max: float,
    ):
        """Change in value for a one point rise in volatility, as in FXOption.
        It is redefined because value() takes a volatility and not a model."""

        bump = 0.01

        v = self.value(value_dt, stock_price, domestic_curve, foreign_curve,
                       volatility, stock_min_max)

        v_bumped = self.value(value_dt, stock_price, domestic_curve, foreign_curve,
                              volatility + bump, stock_min_max)

        return v_bumped - v
