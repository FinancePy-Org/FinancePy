##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

from typing import Union

import numpy as np

from ...utils.date import Date
from ...utils.error import FinError
from ...utils.global_types import OptionTypes
from ...utils.helpers import check_argument_types, label_to_string
from ...market.curves.discount_curve import DiscountCurve
from ...products.equity.equity_option import EquityOption
from ...utils.check_values import check_curve_dt
from ...utils.check_values import check_stock_price
from ...utils.helpers import option_years

# from ...models.bs_european_analytic import baw_value
from ...models.model import Model
from ...models.bs_american_analytic import american_value, crr_tree_greeks

########################################################################################
# TODO: Implement some analytical approximations
# TODO: Tree with discrete dividends
# TODO: Other dynamics such as SABR
########################################################################################


class EquityAmericanOption(EquityOption):
    """Class for American (and European) style options on simple vanilla
    calls and puts - a tree valuation model is used that can handle both."""

    def __init__(
        self,
        expiry_dt: Date,
        strike_price: float,
        opt_type: OptionTypes,
        num_options: float = 1.0,
    ) -> None:
        """Class for American style options on simple vanilla calls and puts.
        Specify the expiry date, strike price, whether the option is a call or
        put and the number of options."""

        check_argument_types(self.__init__, locals())

        if (
            opt_type != OptionTypes.EUROPEAN_CALL
            and opt_type != OptionTypes.EUROPEAN_PUT
            and opt_type != OptionTypes.AMERICAN_CALL
            and opt_type != OptionTypes.AMERICAN_PUT
        ):
            raise FinError("Unknown OPTION_TYPE" + str(opt_type))

        self.expiry_dt = expiry_dt
        self.strike_price = strike_price
        self.opt_type = opt_type
        self.num_options = num_options

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        stock_price: Union[np.ndarray, float],
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        **kwargs
    ):
        """Valuation of an American option using a CRR tree to take into
        account the value of early exercise."""

        args = self._model_inputs(
            value_dt, stock_price, discount_curve, dividend_curve, model
        )

        s = np.asarray(stock_price, dtype=float)

        if s.ndim == 0:
            v = american_value(float(s), *args, **kwargs)
        else:
            n = len(s)
            v = np.empty_like(s)
            for i in range(n):
                v[i] = american_value(s[i], *args, **kwargs)

        return v * self.num_options

    ###########################################################################

    def _model_inputs(
        self, value_dt, stock_price, discount_curve, dividend_curve, model
    ):
        """Check the inputs and return the arguments that follow the spot in
        american_value and crr_tree_greeks."""

        t_exp = option_years(value_dt, self.expiry_dt)

        check_curve_dt(value_dt, discount_curve)
        check_curve_dt(value_dt, dividend_curve)
        check_stock_price(stock_price)

        r = discount_curve.fwd_zero_rate_cc(value_dt, self.expiry_dt)
        q = dividend_curve.fwd_zero_rate_cc(value_dt, self.expiry_dt)

        # The pricers accept a negative q because it is the foreign rate for FX
        # options, but the dividend yield of a stock cannot be negative.
        if q < 0.0:
            raise FinError("Dividend yield cannot be negative for an equity option.")

        return (
            t_exp, self.strike_price, r, q, model.volatility, self.opt_type
        )

    ###########################################################################

    def _tree_greek(
        self,
        name: str,
        value_dt: Date,
        stock_price: Union[np.ndarray, float],
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        **kwargs
    ):
        """Greek from the nodes of the CRR tree that value() uses, or None if
        value() does not use a CRR tree."""

        args = self._model_inputs(
            value_dt, stock_price, discount_curve, dividend_curve, model
        )

        s = np.asarray(stock_price, dtype=float)
        greeks = [crr_tree_greeks(float(x), *args, **kwargs) for x in s.flat]

        if any(g is None for g in greeks):
            return None

        g = np.array([g[name] for g in greeks]).reshape(s.shape)
        return g[()] * self.num_options

    ###########################################################################

    def delta(
        self,
        value_dt: Date,
        stock_price: Union[np.ndarray, float],
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        **kwargs
    ):
        """Delta with respect to the stock price. CRR_TREE (the default for
        American exercise) and CRR_RICHARDSON read it from the tree nodes. The
        other algorithms bump the stock price, see EquityOption.delta."""

        args = (value_dt, stock_price, discount_curve, dividend_curve, model)
        greek = self._tree_greek("delta", *args, **kwargs)

        if greek is None:
            return super().delta(*args, **kwargs)

        return greek

    ###########################################################################

    def gamma(
        self,
        value_dt: Date,
        stock_price: Union[np.ndarray, float],
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        **kwargs
    ):
        """Gamma with respect to the stock price. CRR_TREE (the default for
        American exercise) and CRR_RICHARDSON read it from the tree nodes. The
        other algorithms bump the stock price, see EquityOption.gamma. That is
        not reliable for LSMC, whose value is not smooth in the stock price, or
        next to the exercise boundary, where gamma jumps."""

        args = (value_dt, stock_price, discount_curve, dividend_curve, model)
        greek = self._tree_greek("gamma", *args, **kwargs)

        if greek is None:
            return super().gamma(*args, **kwargs)

        return greek

    ###########################################################################

    def theta(
        self,
        value_dt: Date,
        stock_price: Union[np.ndarray, float],
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        **kwargs
    ):
        """Theta, the change in value per year as time passes. CRR_TREE (the
        default for American exercise) and CRR_RICHARDSON read it from the tree
        nodes. The other algorithms move the valuation date by one day, see
        EquityOption.theta. That is not reliable for LSMC."""

        args = (value_dt, stock_price, discount_curve, dividend_curve, model)
        greek = self._tree_greek("theta", *args, **kwargs)

        if greek is None:
            return super().theta(*args, **kwargs)

        return greek

    ###########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("EXPIRY DATE", self.expiry_dt)
        s += label_to_string("STRIKE PRICE", self.strike_price)
        s += label_to_string("OPTION TYPE", self.opt_type)
        s += label_to_string("NUMBER", self.num_options, "")
        return s

    ###########################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
