##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################


from ...models.black_scholes import BlackScholes
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.date import Date
from ...utils.check_values import check_curve_dt
from ...market.curves.discount_curve import DiscountCurve
from ...models.model import Model

##########################################################################

BUMP = 1e-4

##########################################################################


class FXOption:
    """Class that is used to perform perturbation risk for FX options."""

    def value(
        self,
        value_dt: Date,
        spot_fx_rate: float,
        domestic_curve: DiscountCurve,
        foreign_curve: DiscountCurve,
        model: Model,
        **kwargs,
    ):
        """Calculate the option value."""

        print("You should not be here!")
        return 0.0

    ###########################################################################

    def delta(self, value_dt: Date, spot_fx_rate: float, domestic_curve: DiscountCurve, foreign_curve: DiscountCurve, model: Model, **kwargs):
        """Calculate the option delta (FX rate sensitivity) by adding on a
        small bump and calculating the change in the option price."""

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        v = self.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model, **kwargs)

        v_bumped = self.value(value_dt, spot_fx_rate + BUMP, domestic_curve, foreign_curve, model, **kwargs)

        if isinstance(v_bumped, dict):
            delta = (v_bumped["value"] - v["value"]) / BUMP
        else:
            delta = (v_bumped - v) / BUMP

        return delta

    ###########################################################################

    def gamma(self, value_dt: Date, spot_fx_rate: float, domestic_curve: DiscountCurve, foreign_curve: DiscountCurve, model: Model, **kwargs):
        """Calculate spot gamma by a centred difference of the option delta."""

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        bump = BUMP * spot_fx_rate
        delta_dn = self.delta(
            value_dt, spot_fx_rate - bump, domestic_curve, foreign_curve, model, **kwargs
        )
        delta_up = self.delta(
            value_dt, spot_fx_rate + bump, domestic_curve, foreign_curve, model, **kwargs
        )

        if isinstance(delta_up, dict):
            return (delta_up["value"] - delta_dn["value"]) / (2.0 * bump)

        return (delta_up - delta_dn) / (2.0 * bump)

    ###########################################################################

    def vega(self, value_dt: Date, spot_fx_rate: float, domestic_curve: DiscountCurve, foreign_curve: DiscountCurve, model: Model, **kwargs):
        """Calculate the option vega (volatility sensitivity) by adding on a
        small bump and calculating the change in the option price."""

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        bump = 0.01

        v = self.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model, **kwargs)

        vp = self.value(
            value_dt,
            spot_fx_rate,
            domestic_curve,
            foreign_curve,
            BlackScholes(model.volatility + bump),
            **kwargs,
        )

        if isinstance(v, dict):
            vega = vp["value"] - v["value"]  # / bump
        else:
            vega = vp - v  # / bump

        return vega

    ###########################################################################

    def theta(self, value_dt: Date, spot_fx_rate: float, domestic_curve: DiscountCurve, foreign_curve: DiscountCurve, model: Model, **kwargs):
        """Calculate the option theta (calendar time sensitivity) by moving
        forward one day and calculating the change in the option price."""

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        v = self.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model, **kwargs)

        next_dt = value_dt.add_days(1)

        old_domestic_anchor_dt = domestic_curve.anchor_dt
        old_foreign_anchor_dt = foreign_curve.anchor_dt

        # The curves move with the valuation date, also if they start before it.
        domestic_curve.anchor_dt = old_domestic_anchor_dt.add_days(1)
        foreign_curve.anchor_dt = old_foreign_anchor_dt.add_days(1)

        try:
            v_bumped = self.value(next_dt, spot_fx_rate, domestic_curve, foreign_curve, model, **kwargs)
        finally:
            # Always restore the curves, even if the valuation raises
            domestic_curve.anchor_dt = old_domestic_anchor_dt
            foreign_curve.anchor_dt = old_foreign_anchor_dt

        # Careful the bump here is not BUMP
        bump = 1.0 / G_DAYS_IN_YEAR

        if isinstance(v, dict):
            theta = (v_bumped["value"] - v["value"]) / bump
        else:
            theta = (v_bumped - v) / bump

        return theta

    ###########################################################################

    def rho(self, value_dt: Date, spot_fx_rate: float, domestic_curve: DiscountCurve, foreign_curve: DiscountCurve, model: Model, **kwargs):
        """Calculate the option rho (interest rate sensitivity) by perturbing
        the discount curve and revaluing."""

        check_curve_dt(value_dt, domestic_curve)
        check_curve_dt(value_dt, foreign_curve)

        v = self.value(value_dt, spot_fx_rate, domestic_curve, foreign_curve, model, **kwargs)
        v_bumped = self.value(
            value_dt,
            spot_fx_rate,
            domestic_curve.bump_parallel(BUMP),
            foreign_curve,
            model,
            **kwargs,
        )

        if isinstance(v, dict):
            rho = (v_bumped["value"] - v["value"]) / BUMP
        else:
            rho = (v_bumped - v) / BUMP

        return rho


##########################################################################
##########################################################################
