##############################################################################
# Copyright (C) 2026 Dominic O'Kane
##############################################################################

from typing import Union

import numpy as np

from ..product import Product
from ...market.curves.discount_curve import DiscountCurve
from ...models.black_scholes import BlackScholes
from ...models.cppi_mc import cppi_mc, cppi_value_no_limit
from ...models.model import Model
from ...utils.check_values import check_curve_dt
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.helpers import check_argument_types, label_to_string, option_years
from ...utils.mc_result import MCResult
from ...utils.stats import std_err

########################################################################################


class EquityCPPINote(Product):
    """A note on a portfolio of a stock and a riskless bond that follows
    constant proportion portfolio insurance (CPPI). On each rebalancing date

        floor    = guarantee x notional x discount factor to maturity
        cushion  = portfolio value - floor
        exposure = multiplier x cushion

    and the exposure is the value of the stock that is held until the next
    date. It is at most max_exposure x portfolio value, and zero if there is no
    cushion.

    At maturity the note pays the portfolio value, or guarantee x notional if
    that is higher. The portfolio falls below the floor if the stock loses too
    much between two dates: without a limit on the exposure, more than
    1 / multiplier against the bond. From then on it is all in the bond, and
    the issuer pays what is missing at maturity. This is the gap risk."""

    def __init__(
        self,
        rebalancing_dts: list,
        multiplier: float,
        guarantee: float = 1.0,
        max_exposure: Union[float, None] = 1.0,
        notional: float = 1.0,
    ) -> None:
        """Create the note from its rebalancing dates, which can come from a
        Schedule or from date_range. The first is the start date and the last is
        the maturity date, on which the note pays.

        guarantee is a fraction of the notional. max_exposure is a fraction of
        the portfolio value: 1.0 means no borrowing, a higher number allows
        borrowing at the riskless rate, and None means no limit."""

        check_argument_types(self.__init__, locals())

        if len(rebalancing_dts) < 2:
            raise FinError("CPPI note needs a start date and a maturity date.")

        if any(d2 <= d1 for d1, d2 in zip(rebalancing_dts, rebalancing_dts[1:])):
            raise FinError("Rebalancing dates must be in increasing order.")

        if not 0.0 <= multiplier < np.inf:
            raise FinError("Multiplier must be non-negative and finite.")

        if not 0.0 <= guarantee < np.inf:
            raise FinError("Guarantee must be non-negative and finite.")

        if max_exposure is not None and not 0.0 <= max_exposure < np.inf:
            raise FinError("Maximum exposure must be non-negative and finite. Use None for no limit.")

        if not 0.0 < notional < np.inf:
            raise FinError("Notional must be positive and finite.")

        self.rebalancing_dts = rebalancing_dts
        self.multiplier = multiplier
        self.guarantee = guarantee
        self.max_exposure = max_exposure
        self.notional = notional

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        portfolio_value: float,
        discount_curve: DiscountCurve,
        model: Model,
        stock_value: Union[float, None] = None,
        num_paths: int = 50_000,
        seed: int = 4242,
    ) -> float:
        """Value of the note under the Black-Scholes model. See value_mc for the
        inputs.

        This is the exact value if max_exposure is None or not below the
        multiplier, and num_paths and seed are not used. Otherwise it is the
        value of value_mc, which can be far too low if the limit is high."""

        # The exposure is at most multiplier x portfolio value, so a limit that
        # is not below the multiplier is never reached
        if self.max_exposure is not None and self.max_exposure < self.multiplier:
            return self.value_mc(
                value_dt, portfolio_value, discount_curve, model, stock_value, num_paths, seed
            ).value

        times, dfs, stock_value = self._model_inputs(
            value_dt, portfolio_value, discount_curve, model, stock_value
        )

        value = cppi_value_no_limit(
            times,
            dfs,
            portfolio_value,
            stock_value,
            self.guarantee * self.notional,
            self.multiplier,
            model.volatility,
        )

        return float(value)

    ###########################################################################

    def value_mc(
        self,
        value_dt: Date,
        portfolio_value: float,
        discount_curve: DiscountCurve,
        model: Model,
        stock_value: Union[float, None] = None,
        num_paths: int = 50_000,
        seed: int = 4242,
    ) -> MCResult:
        """Value the note by Monte Carlo under the Black-Scholes model.

        The payoff is the portfolio value plus the shortfall below the
        guarantee. The portfolio is self-financing, so its payoff is worth
        portfolio_value today and only the shortfall is simulated:

            value = portfolio_value + E[discount factor x max(guarantee - V, 0)]

        The second term is what the guarantee of the issuer is worth. See
        cppi_mc for how it is simulated. If the multiplier x volatility is high
        and the exposure has no limit or a high one, a few paths on which the
        portfolio grows very large dominate it. The result can then be far too
        low, and so can the standard error. Without a limit value() is exact.

        The portfolio receives the dividends of the stock, so neither the stock
        price nor the dividend yield is needed.

        portfolio_value is an amount in the units of the notional. On the start
        date it is the part of the issue price that is invested. Between two
        rebalancing dates stock_value is also needed, the part of
        portfolio_value that is held in the stock. On a rebalancing date it is
        not used, since the rule sets it."""

        if num_paths < 2:
            raise FinError("Number of paths must be at least 2")

        times, dfs, stock_value = self._model_inputs(
            value_dt, portfolio_value, discount_curve, model, stock_value
        )

        _, shortfall = cppi_mc(
            times,
            dfs,
            portfolio_value,
            stock_value,
            self.guarantee * self.notional,
            self.multiplier,
            self.max_exposure,
            model.volatility,
            num_paths,
            seed,
        )

        return MCResult(float(portfolio_value + np.mean(shortfall)), float(std_err(shortfall)))

    ###########################################################################

    def _model_inputs(self, value_dt, portfolio_value, discount_curve, model, stock_value):
        """Check the inputs. Returns the times and discount factors of the dates
        that are left, and stock_value, which is None on a rebalancing date."""

        if not isinstance(value_dt, Date):
            raise FinError("Valuation date is not a Date")

        if value_dt < self.rebalancing_dts[0]:
            raise FinError("Value date before start date.")

        if value_dt > self.rebalancing_dts[-1]:
            raise FinError("Value date after maturity date.")

        if not isinstance(model, BlackScholes):
            raise FinError("Unknown Model Type")

        if np.ndim(portfolio_value) != 0 or np.ndim(model.volatility) != 0:
            raise FinError("Portfolio value and volatility must be scalars.")

        if not np.isfinite(portfolio_value):
            raise FinError("Portfolio value must be finite.")

        if not 0.0 <= model.volatility < np.inf:
            raise FinError("Volatility must be non-negative and finite.")

        check_curve_dt(value_dt, discount_curve)

        if value_dt in self.rebalancing_dts:
            stock_value = None
        elif stock_value is None or not 0.0 <= stock_value < np.inf:
            raise FinError("Between rebalancing dates stock_value is required and cannot be negative.")

        future_dts = [dt for dt in self.rebalancing_dts if dt > value_dt]

        if len(future_dts) == 0:
            future_dts = [value_dt]  # the payoff at maturity

        dfs = discount_curve.df(future_dts) / discount_curve.df(value_dt)

        return option_years(value_dt, future_dts), dfs, stock_value

    ###########################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("START DATE", self.rebalancing_dts[0])
        s += label_to_string("MATURITY DATE", self.rebalancing_dts[-1])
        s += label_to_string("NUMBER OF PERIODS", len(self.rebalancing_dts) - 1)
        s += label_to_string("MULTIPLIER", self.multiplier)
        s += label_to_string("GUARANTEE", self.guarantee)
        s += label_to_string("MAX EXPOSURE", self.max_exposure)
        s += label_to_string("NOTIONAL", self.notional, "")
        return s


########################################################################################
