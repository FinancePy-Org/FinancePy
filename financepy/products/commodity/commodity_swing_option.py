##############################################################################
# Copyright (C) 2026 Dominic O'Kane
##############################################################################

from ..product import Product
from ...market.curves.discount_curve import DiscountCurve
from ...models.model import Model
from ...models.swing_lsmc import swing_lsmc
from ...utils.check_values import check_curve_dt, check_stock_price
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.global_types import OptionTypes
from ...utils.helpers import check_argument_types, label_to_string, option_years

########################################################################################


class CommoditySwingOption(Product):
    """The right to buy (call) or sell (put) a fixed volume of a commodity at
    the strike price on up to max_exercises of a list of dates, at most once on
    each date. If min_exercises is positive the holder must exercise at least
    that many times, even at a loss, as in a take-or-pay contract."""

    def __init__(
        self,
        exercise_dts: list,
        strike_price: float,
        opt_type: OptionTypes,
        max_exercises: int,
        min_exercises: int = 0,
        volume: float = 1.0,
    ) -> None:
        """Create the option from its exercise dates, the strike price, whether
        it is a EUROPEAN_CALL or a EUROPEAN_PUT on each date, the maximum and
        minimum number of exercises and the volume bought or sold each time."""

        check_argument_types(self.__init__, locals())

        if opt_type not in (OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT):
            raise FinError("Swing option must be a EUROPEAN_CALL or EUROPEAN_PUT.")

        if len(exercise_dts) == 0:
            raise FinError("Swing option needs at least one exercise date.")

        if any(d2 <= d1 for d1, d2 in zip(exercise_dts, exercise_dts[1:])):
            raise FinError("Exercise dates must be in increasing order.")

        if not 1 <= max_exercises <= len(exercise_dts):
            raise FinError("max_exercises must be from 1 to the number of dates.")

        if not 0 <= min_exercises <= max_exercises:
            raise FinError("min_exercises must be from 0 to max_exercises.")

        self.exercise_dts = exercise_dts
        self.strike_price = strike_price
        self.opt_type = opt_type
        self.max_exercises = max_exercises
        self.min_exercises = min_exercises
        self.volume = volume

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        spot_price: float,
        discount_curve: DiscountCurve,
        convenience_curve: DiscountCurve,
        model: Model,
        mean_reversion: float = 0.0,
        num_exercised: int = 0,
        num_paths: int = 20000,
        poly_degree: int = 5,
        seed: int = 4242,
    ) -> float:
        """Value by the least squares Monte Carlo of swing_lsmc.

        The forward price is spot_price * D_convenience / D_discount, so
        convenience_curve holds the convenience yield net of storage costs. The
        volatility is that of the model. With a positive mean_reversion it is
        the volatility of the spot price, and forward prices move less the
        later they expire.

        num_exercised is the number of rights used before value_dt. An exercise
        date on value_dt is still open."""

        check_curve_dt(value_dt, discount_curve, convenience_curve)
        check_stock_price(spot_price)

        if mean_reversion < 0.0:
            raise FinError("Mean reversion cannot be negative.")

        num_past_dts = sum(dt < value_dt for dt in self.exercise_dts)

        if not 0 <= num_exercised <= min(num_past_dts, self.max_exercises):
            raise FinError("num_exercised is not possible on the past dates.")

        open_dts = self.exercise_dts[num_past_dts:]
        max_exercises = min(self.max_exercises - num_exercised, len(open_dts))
        min_exercises = max(self.min_exercises - num_exercised, 0)

        if min_exercises > len(open_dts):
            raise FinError("Too few dates are left to reach min_exercises.")

        if max_exercises == 0:
            return 0.0

        dfs = discount_curve.df(open_dts) / discount_curve.df(value_dt)
        dqs = convenience_curve.df(open_dts) / convenience_curve.df(value_dt)

        value = swing_lsmc(
            option_years(value_dt, open_dts),
            spot_price * dqs / dfs,
            dfs,
            self.strike_price,
            1 if self.opt_type == OptionTypes.EUROPEAN_CALL else -1,
            min_exercises,
            max_exercises,
            model.volatility,
            mean_reversion,
            num_paths,
            poly_degree,
            seed,
        )

        return value * self.volume

    ###########################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("FIRST EXERCISE DATE", self.exercise_dts[0])
        s += label_to_string("LAST EXERCISE DATE", self.exercise_dts[-1])
        s += label_to_string("NUMBER OF DATES", len(self.exercise_dts))
        s += label_to_string("STRIKE PRICE", self.strike_price)
        s += label_to_string("OPTION TYPE", self.opt_type)
        s += label_to_string("MAX EXERCISES", self.max_exercises)
        s += label_to_string("MIN EXERCISES", self.min_exercises)
        s += label_to_string("VOLUME", self.volume, "")
        return s


########################################################################################
