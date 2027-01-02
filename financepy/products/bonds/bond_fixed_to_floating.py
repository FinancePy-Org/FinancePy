##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from typing import List
import numpy as np

from ...market.curves.discount_curve import DiscountCurve
from ...models.bdt_tree import BDTTree
from ...models.bk_tree import BKTree
from ...models.fixed_to_floating_tree import value_fixed_to_floating_tree
from ...models.hw_tree import HWTree
from ...models.model import Model
from ...utils.calendar import BusDayAdjustTypes, Calendar, CalendarTypes, DateGenRuleTypes
from ...utils.date import Date
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.error import FinError
from ...utils.frequency import FrequencyTypes, annual_frequency
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.helpers import check_argument_types, label_to_string
from ...utils.schedule import Schedule

########################################################################################


class BondFixedToFloating:
    """Class for callable/puttable fixed-to-floating (Tier 1 / hybrid-style)
    bonds that pay a fixed coupon from issue_dt to switch_dt and then pay a
    floating reference rate plus a quoted margin from switch_dt to maturity_dt,
    with optional embedded call and put schedules."""

    def __init__(
        self,
        issue_dt: Date,
        switch_dt: Date,
        maturity_dt: Date,
        fixed_cpn: float,
        fixed_freq_type: FrequencyTypes,
        fixed_dc_type: DayCountTypes,
        float_margin: float,
        float_freq_type: FrequencyTypes,
        float_dc_type: DayCountTypes,
        call_dts: List[Date] | None = None,
        call_prices: np.ndarray | List[float] | None = None,
        put_dts: List[Date] | None = None,
        put_prices: np.ndarray | List[float] | None = None,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
    ) -> None:
        """Create a BondFixedToFloating object.

        Parameters
        ----------
        issue_dt : Date
            Bond issue date.
        switch_dt : Date
            Date on which the bond switches from fixed to floating coupons.
            Must satisfy issue_dt <= switch_dt <= maturity_dt.
        maturity_dt : Date
            Final maturity date (strictly after issue_dt).
        fixed_cpn : float
            Annualised fixed coupon rate (e.g. 0.055 for 5.50%).
        fixed_freq_type : FrequencyTypes
            Coupon frequency during the fixed-rate period.
        fixed_dc_type : DayCountTypes
            Accrual day count convention during the fixed-rate period.
        float_margin : float
            Quoted margin / spread over the floating reference rate
            (e.g. 0.025 for +250 bp).
        float_freq_type : FrequencyTypes
            Coupon frequency during the floating-rate period.
        float_dc_type : DayCountTypes
            Accrual day count convention during the floating-rate period.
        call_dts : list[Date] | None
            Increasing list of call dates on or before maturity_dt. A call
            date after switch_dt must be a floating coupon date (its accrual
            date or its payment date), because exercise inside a floating
            coupon period is not supported.
        call_prices : np.ndarray | list[float] | None
            Clean call prices per 100 par corresponding to call_dts. The
            contractual accrued interest on the call date is added to give
            the amount paid on exercise.
        put_dts : list[Date] | None
            Increasing list of put dates on or before maturity_dt, with the
            same restriction as call_dts.
        put_prices : np.ndarray | list[float] | None
            Clean put prices per 100 par corresponding to put_dts.
        calendar_type : CalendarTypes
            Holiday calendar for payment date adjustment.
        bus_day_adjust_type : BusDayAdjustTypes
            Business day adjustment convention for payment dates.
        """

        check_argument_types(self.__init__, locals())

        if issue_dt >= maturity_dt:
            raise FinError("Issue date must be before maturity date.")
        if switch_dt < issue_dt or switch_dt > maturity_dt:
            raise FinError("Switch date must lie between issue date and maturity date.")

        call_dts = [] if call_dts is None else list(call_dts)
        put_dts = [] if put_dts is None else list(put_dts)
        call_prices_arr = (
            np.array([], dtype=float)
            if call_prices is None
            else np.asarray(call_prices, dtype=float)
        )
        put_prices_arr = (
            np.array([], dtype=float)
            if put_prices is None
            else np.asarray(put_prices, dtype=float)
        )

        self._validate_option_schedule(call_dts, call_prices_arr, maturity_dt, "Call")
        self._validate_option_schedule(put_dts, put_prices_arr, maturity_dt, "Put")

        self.issue_dt = issue_dt
        self.switch_dt = switch_dt
        self.maturity_dt = maturity_dt

        self.fixed_cpn = float(fixed_cpn)
        self.fixed_freq_type = fixed_freq_type
        self.fixed_freq = annual_frequency(fixed_freq_type)
        self.fixed_dc_type = fixed_dc_type

        self.float_margin = float(float_margin)
        self.float_freq_type = float_freq_type
        self.float_freq = annual_frequency(float_freq_type)
        self.float_dc_type = float_dc_type

        self.call_dts = call_dts
        self.call_prices = call_prices_arr
        self.put_dts = put_dts
        self.put_prices = put_prices_arr

        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.par = 100.0

        self.fixed_cpn_dts: List[Date] = []
        self.fixed_payment_dts: List[Date] = []
        self.float_cpn_dts: List[Date] = []
        self.float_payment_dts: List[Date] = []
        self.cpn_dts: List[Date] = []
        self.payment_dts: List[Date] = []

        self._build_schedules()

        self._check_floating_exercise_dates(self.call_dts, "Call")
        self._check_floating_exercise_dates(self.put_dts, "Put")

    ####################################################################################

    @staticmethod
    def _validate_option_schedule(
        dts: List[Date],
        prices: np.ndarray,
        maturity_dt: Date,
        label: str,
    ) -> None:
        if len(dts) != len(prices):
            raise FinError(f"Number of {label.lower()} dates and {label.lower()} prices not the same")

        for i, dt in enumerate(dts):
            if dt > maturity_dt:
                raise FinError(f"{label} date after bond maturity date")
            if i > 0 and dt <= dts[i - 1]:
                raise FinError(f"{label} dates not increasing")

        for px in prices:
            if px < 0.0:
                raise FinError(f"{label} price must be positive.")

    ####################################################################################

    def _build_schedules(self) -> None:
        """Build unadjusted accrual schedules and business-day-adjusted payment
        schedules for both the fixed and floating legs."""

        cal = Calendar(self.calendar_type)

        if self.switch_dt > self.issue_dt:
            self.fixed_cpn_dts = Schedule(
                self.issue_dt,
                self.switch_dt,
                self.fixed_freq_type,
                CalendarTypes.NONE,
                BusDayAdjustTypes.NONE,
                DateGenRuleTypes.BACKWARD,
                end_of_month=self.switch_dt.is_eom(),
            ).generate()
            self.fixed_payment_dts = [self.fixed_cpn_dts[0]] + [
                cal.adjust(dt, self.bus_day_adjust_type) for dt in self.fixed_cpn_dts[1:]
            ]

        if self.maturity_dt > self.switch_dt:
            self.float_cpn_dts = Schedule(
                self.switch_dt,
                self.maturity_dt,
                self.float_freq_type,
                CalendarTypes.NONE,
                BusDayAdjustTypes.NONE,
                DateGenRuleTypes.BACKWARD,
                end_of_month=self.maturity_dt.is_eom(),
            ).generate()
            self.float_payment_dts = [self.float_cpn_dts[0]] + [
                cal.adjust(dt, self.bus_day_adjust_type) for dt in self.float_cpn_dts[1:]
            ]

        if self.fixed_cpn_dts and self.float_cpn_dts:
            self.cpn_dts = self.fixed_cpn_dts + self.float_cpn_dts[1:]
            self.payment_dts = self.fixed_payment_dts + self.float_payment_dts[1:]
        elif self.fixed_cpn_dts:
            self.cpn_dts = list(self.fixed_cpn_dts)
            self.payment_dts = list(self.fixed_payment_dts)
        else:
            self.cpn_dts = list(self.float_cpn_dts)
            self.payment_dts = list(self.float_payment_dts)

    ####################################################################################

    def _check_floating_exercise_dates(self, dts: List[Date], label: str) -> None:
        """The whole floating coupon of a period is valued at its reset in
        the tree, so exercise after the switch date is only supported on a
        floating coupon date."""

        float_dts = set(self.float_cpn_dts[1:]) | set(self.float_payment_dts[1:])
        for dt in dts:
            if dt > self.switch_dt and dt not in float_dts:
                raise FinError(
                    f"{label} date {dt} falls inside a floating coupon period. "
                    "Exercise after the switch date must be on a floating coupon date."
                )

    ####################################################################################

    def _exercise_times_and_dirty_prices(
        self,
        settle_dt: Date,
        dts: List[Date],
        clean_prices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the tree times and dirty exercise prices of the exercise
        dates after settle_dt.

        An exercise date on a coupon date (unadjusted, or its adjusted payment
        date in the floating period) is placed at the coupon's payment date,
        where the tree pays the coupon and where the next floating period
        starts, with no accrued interest. Other exercise dates, which are in
        the fixed period, keep their date and add the contractual accrued
        interest from accrued_interest."""

        times: List[float] = []
        dirty_prices: List[float] = []

        for dt, clean in zip(dts, clean_prices):
            if dt <= settle_dt:
                continue

            exercise_dt = dt
            accrued = None

            if dt > self.switch_dt:
                for i in range(1, len(self.float_cpn_dts)):
                    if dt in (self.float_cpn_dts[i], self.float_payment_dts[i]):
                        exercise_dt = self.float_payment_dts[i]
                        accrued = 0.0
                        break
            else:
                for i in range(1, len(self.fixed_cpn_dts)):
                    if dt == self.fixed_cpn_dts[i]:
                        exercise_dt = self.fixed_payment_dts[i]
                        accrued = 0.0
                        break

            if accrued is None:
                accrued = self.accrued_interest(dt, self.par)

            times.append(max(0.0, (exercise_dt - settle_dt) / G_DAYS_IN_YEAR))
            dirty_prices.append(float(clean) + accrued)

        return np.array(times, dtype=float), np.array(dirty_prices, dtype=float)

    ####################################################################################

    def _project_current_float_rate(
        self,
        settle_dt: Date,
        pcd: Date,
        ncd: Date,
        index_curve: DiscountCurve,
    ) -> float:
        """Estimate the current floating coupon rate (including margin) from the
        index curve when next_float_cpn is not supplied explicitly."""

        dc = DayCount(self.float_dc_type)
        start_dt = pcd if pcd >= index_curve.anchor_dt else settle_dt
        alpha, _, _ = dc.year_frac(start_dt, ncd, ncd, self.float_freq_type)
        if alpha <= 0.0:
            return self.float_margin
        df_start = index_curve.df(start_dt)
        df_end = index_curve.df(ncd)
        fwd_rate = (df_start / df_end - 1.0) / alpha
        return float(fwd_rate + self.float_margin)

    ####################################################################################

    def accrued_interest(
        self,
        settle_dt: Date,
        face: float = 100.0,
        next_float_cpn: float | None = None,
    ) -> float:
        """Calculate accrued interest for the coupon period containing settle_dt.

        During the floating period, supply next_float_cpn (total annualised
        coupon rate including margin) when settle_dt falls strictly between
        coupon dates.
        """

        if settle_dt < self.issue_dt:
            raise FinError("Settlement date falls before issue date.")
        if settle_dt > self.maturity_dt:
            raise FinError("Settlement date falls after maturity date.")
        if settle_dt == self.maturity_dt:
            return 0.0

        if settle_dt < self.switch_dt:
            dc = DayCount(self.fixed_dc_type)
            for i in range(1, len(self.fixed_cpn_dts)):
                if self.fixed_cpn_dts[i] > settle_dt:
                    pcd = self.fixed_cpn_dts[i - 1]
                    ncd = self.fixed_cpn_dts[i]
                    acc_factor, _, _ = dc.year_frac(pcd, settle_dt, ncd, self.fixed_freq_type)
                    return float(acc_factor * self.fixed_cpn * face)
        else:
            dc = DayCount(self.float_dc_type)
            for i in range(1, len(self.float_cpn_dts)):
                if self.float_cpn_dts[i] > settle_dt:
                    pcd = self.float_cpn_dts[i - 1]
                    ncd = self.float_cpn_dts[i]
                    if settle_dt == pcd:
                        return 0.0
                    if next_float_cpn is None:
                        raise FinError(
                            "next_float_cpn must be provided for accrued interest "
                            "between floating coupon dates."
                        )
                    acc_factor, _, _ = dc.year_frac(pcd, settle_dt, ncd, self.float_freq_type)
                    return float(acc_factor * next_float_cpn * face)

        return 0.0

    ####################################################################################

    def dirty_price_from_curves(
        self,
        settle_dt: Date,
        discount_curve: DiscountCurve,
        index_curve: DiscountCurve | None = None,
        next_float_cpn: float | None = None,
    ) -> float:
        """Calculate the pure (non-callable) dirty price of the fixed-to-floating
        bond using discount_curve for discounting and index_curve (defaults to
        discount_curve) for projecting forward floating rates."""

        if settle_dt < self.issue_dt:
            raise FinError("Settlement date falls before issue date.")
        if settle_dt > self.maturity_dt:
            raise FinError("Settlement date falls after maturity date.")
        if settle_dt < discount_curve.anchor_dt:
            raise FinError("Bond settles before discount curve anchor date.")

        idx_curve = discount_curve if index_curve is None else index_curve
        df_settle = float(discount_curve.df(settle_dt))
        pv = 0.0

        # Fixed leg coupons
        if self.fixed_cpn_dts:
            fixed_flow = self.fixed_cpn / self.fixed_freq
            for cpn_dt, pmt_dt in zip(self.fixed_cpn_dts[1:], self.fixed_payment_dts[1:]):
                if cpn_dt > settle_dt:
                    pv += fixed_flow * float(discount_curve.df(pmt_dt))

        # Floating leg coupons
        if self.float_cpn_dts:
            dc_float = DayCount(self.float_dc_type)
            for i in range(1, len(self.float_cpn_dts)):
                pcd = self.float_cpn_dts[i - 1]
                ncd = self.float_cpn_dts[i]
                pmt_dt = self.float_payment_dts[i]
                if ncd <= settle_dt:
                    continue

                alpha, _, _ = dc_float.year_frac(pcd, ncd, ncd, self.float_freq_type)
                if pcd <= settle_dt:
                    if next_float_cpn is not None:
                        cpn_rate = next_float_cpn
                    else:
                        cpn_rate = self._project_current_float_rate(
                            settle_dt, pcd, ncd, idx_curve
                        )
                else:
                    df_start = float(idx_curve.df(pcd))
                    df_end = float(idx_curve.df(ncd))
                    fwd_rate = (df_start / df_end - 1.0) / alpha
                    cpn_rate = fwd_rate + self.float_margin

                pv += cpn_rate * alpha * float(discount_curve.df(pmt_dt))

        # Principal repayment at maturity
        if self.maturity_dt > settle_dt:
            pv += float(discount_curve.df(self.payment_dts[-1]))

        return (pv / df_settle) * self.par

    ####################################################################################

    def clean_price_from_curves(
        self,
        settle_dt: Date,
        discount_curve: DiscountCurve,
        index_curve: DiscountCurve | None = None,
        next_float_cpn: float | None = None,
    ) -> float:
        """Calculate the pure (non-callable) clean price of the fixed-to-floating
        bond from discount and index curves."""

        dirty = self.dirty_price_from_curves(
            settle_dt, discount_curve, index_curve, next_float_cpn
        )

        # If in a floating period with no explicit fixing, use the same projected rate
        eff_next_cpn = next_float_cpn
        if eff_next_cpn is None and settle_dt >= self.switch_dt and settle_dt < self.maturity_dt:
            idx_curve = discount_curve if index_curve is None else index_curve
            for i in range(1, len(self.float_cpn_dts)):
                if self.float_cpn_dts[i] > settle_dt:
                    pcd = self.float_cpn_dts[i - 1]
                    ncd = self.float_cpn_dts[i]
                    if settle_dt > pcd:
                        eff_next_cpn = self._project_current_float_rate(
                            settle_dt, pcd, ncd, idx_curve
                        )
                    break

        accrued = self.accrued_interest(settle_dt, self.par, eff_next_cpn)
        return dirty - accrued

    ####################################################################################

    def value(
        self,
        settle_dt: Date,
        discount_curve: DiscountCurve,
        model: Model,
        credit_spread: float = 0.0,
        next_float_cpn: float | None = None,
    ) -> tuple[float, float]:
        """Value the callable/puttable fixed-to-floating bond on a short-rate
        tree (HWTree, BKTree, or BDTTree).

        This method turns the schedules into times, cash flows and dirty
        exercise prices, and the tree rollback is done by
        value_fixed_to_floating_tree in financepy.models.fixed_to_floating_tree.
        Floating periods run on the tree between coupon payment dates, and
        their reference rate accrues over the unadjusted accrual dates, as in
        dirty_price_from_curves, so with no options and no credit spread the
        pure value agrees with dirty_price_from_curves on any calibrated tree.
        A FinError asks for more tree time steps if the tree cannot separate
        the dates of the schedule.

        Parameters
        ----------
        settle_dt : Date
            Bond settlement date.
        discount_curve : DiscountCurve
            Risk-free discount curve used to calibrate the short-rate tree and
            project floating reference rates.
        model : Model
            Short-rate tree model (HWTree, BKTree, or BDTTree).
        credit_spread : float
            Flat continuously compounded credit spread added to the tree short
            rate when discounting bond cash flows (default 0.0).
        next_float_cpn : float | None
            Known annualised coupon rate (including margin) for the current
            floating period when settle_dt is on or after switch_dt.

        Returns
        -------
        tuple[float, float]
            (dirty_price_with_option, dirty_price_pure) per 100 par.
        """

        if settle_dt < self.issue_dt:
            raise FinError("Settlement date falls before issue date.")
        if settle_dt >= self.maturity_dt:
            raise FinError("Settlement date must be before maturity date.")

        fixed_cpn_times_list: List[float] = []
        fixed_cpn_flows_list: List[float] = []

        if self.fixed_cpn_dts:
            fixed_flow = self.fixed_cpn / self.fixed_freq
            for cpn_dt, pmt_dt in zip(self.fixed_cpn_dts[1:], self.fixed_payment_dts[1:]):
                if cpn_dt > settle_dt:
                    fixed_cpn_times_list.append((pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    fixed_cpn_flows_list.append(fixed_flow)

        float_start_times_list: List[float] = []
        float_end_times_list: List[float] = []
        float_index_start_times_list: List[float] = []
        float_index_end_times_list: List[float] = []
        float_alphas_list: List[float] = []

        if self.float_cpn_dts:
            dc_float = DayCount(self.float_dc_type)
            for i in range(1, len(self.float_cpn_dts)):
                pcd = self.float_cpn_dts[i - 1]
                ncd = self.float_cpn_dts[i]
                pmt_dt = self.float_payment_dts[i]
                if ncd <= settle_dt:
                    continue

                alpha, _, _ = dc_float.year_frac(pcd, ncd, ncd, self.float_freq_type)
                if pcd < settle_dt or (pcd == settle_dt and next_float_cpn is not None):
                    if next_float_cpn is not None:
                        cpn_rate = next_float_cpn
                    else:
                        cpn_rate = self._project_current_float_rate(
                            settle_dt, pcd, ncd, discount_curve
                        )
                    fixed_cpn_times_list.append((pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    fixed_cpn_flows_list.append(cpn_rate * alpha)
                else:
                    # On the tree the period runs from the payment date of the
                    # previous coupon to its own payment date, so that periods
                    # and exercise dates meet on payment dates. The reference
                    # rate accrues over the unadjusted accrual dates, as in
                    # dirty_price_from_curves.
                    if i > 1:
                        reset_pmt_dt = self.float_payment_dts[i - 1]
                    elif self.fixed_payment_dts:
                        reset_pmt_dt = self.fixed_payment_dts[-1]
                    else:
                        reset_pmt_dt = pcd
                    float_start_times_list.append(
                        max(0.0, (reset_pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    )
                    float_end_times_list.append((pmt_dt - settle_dt) / G_DAYS_IN_YEAR)
                    float_index_start_times_list.append(
                        max(0.0, (pcd - settle_dt) / G_DAYS_IN_YEAR)
                    )
                    float_index_end_times_list.append((ncd - settle_dt) / G_DAYS_IN_YEAR)
                    float_alphas_list.append(alpha)

        fixed_cpn_times = np.array(fixed_cpn_times_list, dtype=float)
        fixed_cpn_flows = np.array(fixed_cpn_flows_list, dtype=float)
        float_start_times = np.array(float_start_times_list, dtype=float)
        float_end_times = np.array(float_end_times_list, dtype=float)
        float_index_start_times = np.array(float_index_start_times_list, dtype=float)
        float_index_end_times = np.array(float_index_end_times_list, dtype=float)
        float_alphas = np.array(float_alphas_list, dtype=float)

        call_times, call_dirty_prices = self._exercise_times_and_dirty_prices(
            settle_dt, self.call_dts, self.call_prices
        )
        put_times, put_dirty_prices = self._exercise_times_and_dirty_prices(
            settle_dt, self.put_dts, self.put_prices
        )

        t_mat = (self.payment_dts[-1] - settle_dt) / G_DAYS_IN_YEAR
        df_times, df_values = discount_curve.tree_dfs(t_mat, settle_dt)

        if not isinstance(model, (HWTree, BKTree, BDTTree)):
            raise FinError("Unknown model type. Expected HWTree, BKTree, or BDTTree.")

        return value_fixed_to_floating_tree(
            model,
            t_mat,
            df_times,
            df_values,
            fixed_cpn_times,
            fixed_cpn_flows,
            float_start_times,
            float_end_times,
            float_alphas,
            self.float_margin,
            call_times,
            call_dirty_prices,
            put_times,
            put_dirty_prices,
            self.par,
            float(credit_spread),
            float_index_start_times,
            float_index_end_times,
        )

    ####################################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("ISSUE DATE", self.issue_dt)
        s += label_to_string("SWITCH DATE", self.switch_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("FIXED COUPON", self.fixed_cpn)
        s += label_to_string("FIXED FREQUENCY", self.fixed_freq_type)
        s += label_to_string("FIXED DAY COUNT", self.fixed_dc_type)
        s += label_to_string("FLOAT MARGIN", self.float_margin * 10000.0, " bp\n")
        s += label_to_string("FLOAT FREQUENCY", self.float_freq_type)
        s += label_to_string("FLOAT DAY COUNT", self.float_dc_type)

        s += label_to_string("NUM CALL DATES", len(self.call_dts))
        for dt, px in zip(self.call_dts, self.call_prices):
            s += f"{str(dt):>12s} {px:12.6f}\n"

        s += label_to_string("NUM PUT DATES", len(self.put_dts))
        for dt, px in zip(self.put_dts, self.put_prices):
            s += f"{str(dt):>12s} {px:12.6f}\n"

        return s

    ####################################################################################

    def _print(self) -> None:
        print(self)


########################################################################################
