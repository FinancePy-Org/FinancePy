##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from typing import Union

import numpy as np

from ...utils.frequency import FrequencyTypes
from ...utils.error import FinError
from ...utils.global_types import DigitalOptionTypes, OptionTypes
from ...utils.helpers import label_to_string, check_argument_types
from ...utils.helpers import option_years
from ...utils.date import Date
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.calendar import BusDayAdjustTypes
from ...utils.calendar import Calendar, CalendarTypes, DateGenRuleTypes
from ...utils.schedule import Schedule
from ...utils.check_values import check_curve_dt, check_stock_price
from ...products.equity.equity_option import EquityOption
from ...market.curves.discount_curve import DiscountCurve
from ...models.black_scholes import BlackScholes
from ...models.bs_digital_option import bs_digital_option_value
from ...models.model import Model

########################################################################################


class EquityRangeNote(EquityOption):
    """An equity range note (range accrual) on a single stock. The coupon of
    each period accrues only for the observation dates on which the stock is
    inside a range. The coupon paid at the end of a period is

        notional x coupon x year fraction x (dates in range / dates observed)

    and the notional is repaid in full with the last coupon.

    The conventions are:

    - The range bounds are stock prices and both are inside the range. A bound
      of None leaves that side open.
    - The observation dates of a period are the business days of the calendar
      after the period start, up to and including the period end. With
      CalendarTypes.NONE they are all calendar days.
    - A coupon is paid on the period end date, whichever dates it accrued on."""

    def __init__(
        self,
        start_dt: Date,
        maturity_dt: Date,
        freq_type: FrequencyTypes,
        coupon: float,
        lower_bound: Union[float, None],
        upper_bound: Union[float, None],
        day_count_type: DayCountTypes = DayCountTypes.ACT_365F,
        notional: float = 1.0,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create the range note. Coupon periods are generated from the start
        date to the maturity date with the given frequency.

        coupon is the annualised rate earned if the stock is in the range on
        every observation date. lower_bound and upper_bound are stock prices,
        not fractions of the initial price."""

        check_argument_types(self.__init__, locals())

        if maturity_dt <= start_dt:
            raise FinError("Maturity date must be after the start date.")

        if notional <= 0.0:
            raise FinError("Notional must be positive.")

        for bound in (lower_bound, upper_bound):
            if bound is not None and not 0.0 < bound < np.inf:
                raise FinError("Range bounds must be positive and finite. Use None for an open side.")

        if lower_bound is not None and upper_bound is not None and lower_bound >= upper_bound:
            raise FinError("Lower bound must be below the upper bound.")

        self.start_dt = start_dt
        self.maturity_dt = maturity_dt
        self.freq_type = freq_type
        self.coupon = coupon
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.day_count_type = day_count_type
        self.notional = notional
        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type

        schedule_dts = Schedule(
            start_dt,
            maturity_dt,
            freq_type,
            calendar_type,
            bus_day_adjust_type,
            date_gen_rule_type,
        ).generate()

        calendar = Calendar(calendar_type)
        day_count = DayCount(day_count_type)

        # One entry per coupon period. observation_dts is a list of lists.
        self.payment_dts = schedule_dts[1:]
        self.year_fracs = []
        self.observation_dts = []

        for prev_dt, next_dt in zip(schedule_dts[:-1], schedule_dts[1:]):

            is_termination_dt = next_dt == schedule_dts[-1]
            year_frac = day_count.year_frac(prev_dt, next_dt, is_termination_date=is_termination_dt)[0]

            days = [prev_dt.add_days(i) for i in range(1, int(next_dt - prev_dt) + 1)]
            observation_dts = [dt for dt in days if calendar.is_business_day(dt)]

            if len(observation_dts) == 0:
                raise FinError(f"No observation dates in the period from {prev_dt} to {next_dt}.")

            self.year_fracs.append(year_frac)
            self.observation_dts.append(observation_dts)

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        stock_price: float,
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        past_fixings: Union[dict, None] = None,
    ):
        """Value the note under the Black-Scholes model. Each future
        observation adds the probability that the stock is in the range on that
        date, which is the undiscounted difference of two cash-or-nothing calls
        struck at the bounds. The expected coupon is then discounted from the
        payment date of its period. One flat volatility is used for all dates
        and both bounds, so the volatility skew is ignored.

        An observation on value_dt uses stock_price. Observations before
        value_dt in the current coupon period need the stock prices that were
        fixed, passed as past_fixings, a dictionary from Date to stock price.
        Payments on or before value_dt are not included."""

        if not isinstance(value_dt, Date):
            raise FinError("Valuation date is not a Date")

        if value_dt < self.start_dt:
            raise FinError("Value date before start date.")

        if value_dt > self.payment_dts[-1]:
            raise FinError("Value date after final payment date.")

        if not isinstance(model, BlackScholes):
            raise FinError("Unknown Model Type")

        if np.ndim(stock_price) != 0 or np.ndim(model.volatility) != 0:
            raise FinError("Stock price and volatility must be scalars.")

        if not 0.0 <= model.volatility < np.inf:
            raise FinError("Volatility must be non-negative and finite.")

        check_stock_price(stock_price)
        check_curve_dt(value_dt, discount_curve)
        check_curve_dt(value_dt, dividend_curve)

        df_value = discount_curve.df(value_dt)
        pv = 0.0

        periods = zip(self.payment_dts, self.year_fracs, self.observation_dts)

        for payment_dt, year_frac, observation_dts in periods:

            if payment_dt <= value_dt:
                continue

            num_in_range = 0.0

            for dt in observation_dts:
                if dt < value_dt:
                    num_in_range += self._in_range(self._past_fixing(dt, past_fixings))
                elif dt == value_dt:
                    num_in_range += self._in_range(stock_price)

            # Empty if the payment date is not a business day and value_dt is
            # on or after the last observation date.
            future_dts = [dt for dt in observation_dts if dt > value_dt]

            if len(future_dts) > 0:
                num_in_range += np.sum(
                    self._prob_in_range(
                        value_dt, stock_price, discount_curve, dividend_curve, model.volatility, future_dts
                    )
                )

            expected_coupon = self.coupon * year_frac * num_in_range / len(observation_dts)
            pv += expected_coupon * discount_curve.df(payment_dt) / df_value

        if self.payment_dts[-1] > value_dt:
            pv += discount_curve.df(self.payment_dts[-1]) / df_value

        return float(pv * self.notional)

    ###########################################################################

    def theta(
        self,
        value_dt: Date,
        stock_price: float,
        discount_curve: DiscountCurve,
        dividend_curve: DiscountCurve,
        model: Model,
        **kwargs,
    ):
        """Calculate theta by moving the valuation date one calendar day. An
        observation today is a past fixing one day later, so today's stock
        price is added to the fixings. If a payment falls on the next day, it
        leaves the value and theta includes that fall."""

        past_fixings = dict(kwargs.pop("past_fixings", None) or {})
        past_fixings[value_dt] = stock_price

        return super().theta(
            value_dt, stock_price, discount_curve, dividend_curve, model, past_fixings=past_fixings, **kwargs
        )

    ###########################################################################

    def _in_range(self, stock_price):
        """True if an observed stock price is in the range, bounds included."""

        above_lower = self.lower_bound is None or stock_price >= self.lower_bound
        below_upper = self.upper_bound is None or stock_price <= self.upper_bound
        return above_lower and below_upper

    ###########################################################################

    def _past_fixing(self, dt, past_fixings):
        """Stock price fixed on a past observation date."""

        if past_fixings is None or dt not in past_fixings:
            raise FinError(f"Past fixing required for observation date {dt}.")

        check_stock_price(past_fixings[dt])
        return past_fixings[dt]

    ###########################################################################

    def _prob_in_range(self, value_dt, stock_price, discount_curve, dividend_curve, volatility, dts):
        """Risk-neutral probability of being in the range on each future date."""

        t = option_years(value_dt, dts)
        df = discount_curve.df(dts) / discount_curve.df(value_dt)
        dq = dividend_curve.df(dts) / dividend_curve.df(value_dt)
        r = -np.log(df) / t
        q = -np.log(dq) / t

        def prob_above(bound):
            digital = bs_digital_option_value(
                stock_price,
                t,
                bound,
                r,
                q,
                volatility,
                OptionTypes.EUROPEAN_CALL.value,
                DigitalOptionTypes.CASH_OR_NOTHING.value,
            )
            return digital / df

        prob_above_lower = np.ones(len(dts)) if self.lower_bound is None else prob_above(self.lower_bound)
        prob_above_upper = np.zeros(len(dts)) if self.upper_bound is None else prob_above(self.upper_bound)

        return prob_above_lower - prob_above_upper

    ###########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("START DATE", self.start_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("FREQUENCY TYPE", self.freq_type)
        s += label_to_string("COUPON", self.coupon)
        s += label_to_string("LOWER BOUND", self.lower_bound)
        s += label_to_string("UPPER BOUND", self.upper_bound)
        s += label_to_string("DAY COUNT TYPE", self.day_count_type)
        s += label_to_string("NOTIONAL", self.notional)
        s += label_to_string("CALENDAR", self.calendar_type)
        s += label_to_string("BUS DAY ADJUST", self.bus_day_adjust_type)
        s += label_to_string("DATE GEN RULE", self.date_gen_rule_type)
        return s

    ###########################################################################

    def _print(self):
        print(self)


########################################################################################
