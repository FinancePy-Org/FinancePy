##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

from scipy import optimize

from ...utils.date import Date
from ...utils.error import FinError
from ...utils.frequency import annual_frequency, FrequencyTypes
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.schedule import Schedule
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes
from ...utils.calendar import DateGenRuleTypes
from ...utils.helpers import label_to_string, check_argument_types


########################################################################################
# TODO: Need to complete and verify the risk sensitivity calculations.
########################################################################################


def _f(dm, *args):
    """Function used to do solve root search in DM calculation"""

    self = args[0]
    settle_dt = args[1]
    next_cpn = args[2]
    current_ibor = args[3]
    future_ibor = args[4]
    dirty_price = args[5]

    px = self.dirty_price_from_dm(
        settle_dt, next_cpn, current_ibor, future_ibor, dm
    )

    obj_fn = px - dirty_price
    return obj_fn


########################################################################################


class BondFRN:
    """Class for managing floating rate notes that pay a floating index plus a
    quoted margin."""

    def __init__(
        self,
        issue_dt: Date,
        maturity_dt: Date,
        quoted_margin: float,  # Fixed spread paid on top of index
        freq_type: FrequencyTypes,
        accrual_dc_type: DayCountTypes,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
    ) -> None:
        """Create FinFloatingRateNote object given its maturity date, its
        quoted margin, coupon frequency, DAY COUNT TYPE. Face is the size of
        the position and par is the notional on which price is quoted."""

        check_argument_types(self.__init__, locals())

        self.issue_dt = issue_dt
        self.maturity_dt = maturity_dt
        self.quoted_margin = quoted_margin
        self.freq_type = freq_type
        self.accrual_dc_type = accrual_dc_type
        self.freq = annual_frequency(freq_type)
        self.calendar_type = calendar_type

        self.settle_dt = Date(1, 1, 1900)
        self.accrued = None
        self.accrued_days = 0.0
        self.accrual_factor = 0.0
        self.accrued_int = 0.0

        self.cpn_dts = []
        self.flow_amounts = []
        self.par = 100.0  # This is how price is quoted

        self._pcd = None
        self._ncd = None
        self._ref_dt = None  # Start of the regular period that ends on _ncd
        self.alpha = 0.0  # This is the fraction of the coupon that has accrued
        self._calculate_cpn_dts()

    ###########################################################################

    def _calculate_cpn_dts(self):
        """Determine the bond cashflow payment dates."""

        # This should only be called once from init

        bus_day_adjust_type = BusDayAdjustTypes.NONE
        date_gen_rule_type = DateGenRuleTypes.BACKWARD

        # If the maturity date falls on the last day of the month we assume
        # that earlier flows also fall on month ends, as Bond does
        self.cpn_dts = Schedule(
            self.issue_dt,
            self.maturity_dt,
            self.freq_type,
            self.calendar_type,
            bus_day_adjust_type,
            date_gen_rule_type,
            end_of_month=self.maturity_dt.is_eom(),
        ).generate()

    ###########################################################################

    def dirty_price_from_dm(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the full price of the bond from its discount margin (DM)
        using standard model based on assumptions about future Ibor rates. The
        next Ibor payment which has reset is entered, so to is the current
        Ibor rate from settlement to the next coupon date (NCD). Finally, there
        is the level of subsequent future Ibor payments and the discount
        margin."""

        dc_counter = DayCount(self.accrual_dc_type)

        q = self.quoted_margin
        num_flows = len(self.cpn_dts)

        self._set_cpn_period(settle_dt)

        # Full coupon period fraction anchored at [_pcd, _ncd]
        (full_alpha, _, _) = self._year_frac(self._pcd, self._ncd)

        # We discount using Libor over the period from settlement to the ncd
        if self.accrual_dc_type == DayCountTypes.ACT_ACT_ICMA:
            (acc_alpha, _, _) = self._year_frac(self._pcd, settle_dt)
            alpha = full_alpha - acc_alpha
        else:
            (alpha, _, _) = self._year_frac(settle_dt, self._ncd)

        df = 1.0 / (1.0 + alpha * (current_ibor + dm))

        # A full coupon is paid
        pv = next_cpn * full_alpha * df

        # Now do all subsequent coupons that fall after the ncd
        for i_flow in range(1, num_flows):

            if self.cpn_dts[i_flow] > self._ncd:

                pcd = self.cpn_dts[i_flow - 1]
                ncd = self.cpn_dts[i_flow]
                (alpha, _, _) = dc_counter.year_frac(
                    pcd, ncd, ncd, self.freq_type
                )

                df = df / (1.0 + alpha * (future_ibor + dm))
                c = future_ibor + q
                pv = pv + c * alpha * df

        pv += df
        pv = pv * self.par
        return pv

    ###########################################################################

    def principal(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
        face: float = 100.0,
    ):
        """Calculate the clean trade price of the bond based on the face
        amount from its discount margin and making assumptions about the
        future Ibor rates."""

        accrued = self.accrued_interest(settle_dt, next_cpn) * face
        dirty_price = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        self.accrued = accrued
        principal = dirty_price * face / self.par - accrued
        return principal

    ###########################################################################

    def dollar_duration(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the risk or dP/dy of the bond by bumping. This is also
        known as the DV01 in Bloomberg."""

        dy = 0.0001  # 1 basis point

        p0 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor + dy, future_ibor, dm
        )

        p2 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor - dy, future_ibor, dm
        )

        durn = (p2 - p0) / dy / 2.0
        return durn

    ###########################################################################

    def dollar_credit_duration(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the risk or dP/dy of the bond by bumping."""

        if dm > 10.0:
            raise FinError("Discount margin exceeds 100000bp")

        dy = 0.0001

        p0 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm + dy
        )

        p2 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        durn = (p2 - p0) / dy
        return durn

    ###########################################################################

    def macaulay_duration(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the Macaulay duration of the FRN on a settlement date
        given its yield to maturity."""

        dd = self.dollar_duration(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        fp = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        md = dd * (1.0 + (next_cpn + dm) / self.freq) / fp
        return md

    ###########################################################################

    def modified_duration(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the modified duration of the bond on a settlement date
        using standard model based on assumptions about future Ibor rates. The
        next Ibor payment which has reset is entered, so to is the current
        Ibor rate from settlement to the next coupon date (NCD). Finally, there
        is the level of subsequent future Ibor payments and the discount
        margin."""

        dd = self.dollar_duration(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        fp = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )
        md = dd / fp
        return md

    ###########################################################################

    def modified_credit_duration(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the modified duration of the bond on a settlement date
        using standard model based on assumptions about future Ibor rates. The
        next Ibor payment which has reset is entered, so to is the current
        Ibor rate from settlement to the next coupon date (NCD). Finally, there
        is the level of subsequent future Ibor payments and the discount
        margin."""

        dd = self.dollar_credit_duration(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        fp = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )
        md = dd / fp
        return md

    ###########################################################################

    def convexity_from_dm(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the bond convexity from the discount margin (DM) using a
        standard model based on assumptions about future Ibor rates. The
        next Ibor payment which has reset is entered, so to is the current
        Ibor rate from settlement to the next coupon date (NCD). Finally, there
        is the level of subsequent future Ibor payments and the discount
        margin. This is defined as 1/P partial 2 P / partial DM 2, so it is the
        credit convexity that pairs with the credit duration, and not the rate
        convexity obtained by bumping the Ibor fixing."""

        dy = 0.0001  # 1 basis point

        p0 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm - dy
        )

        p1 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        p2 = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm + dy
        )

        conv = ((p2 + p0) - 2.0 * p1) / dy / dy / p1
        return conv

    ###########################################################################

    def clean_price_from_dm(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        dm: float,
    ):
        """Calculate the bond clean price from the discount margin
        using standard model based on assumptions about future Ibor rates. The
        next Ibor payment which has reset is entered, so to is the current
        Ibor rate from settlement to the next coupon date (NCD). Finally, there
        is the level of subsequent future Ibor payments and the discount
        margin."""

        if dm > 10.0:
            raise FinError("Discount margin exceeds 100000bp")

        self.accrued_interest(settle_dt, next_cpn)
        dirty_price = self.dirty_price_from_dm(
            settle_dt, next_cpn, current_ibor, future_ibor, dm
        )

        self.accrued = self.accrual_factor * next_cpn * self.par

        clean_price = dirty_price - self.accrued
        return clean_price

    ###########################################################################

    def discount_margin(
        self,
        settle_dt: Date,
        next_cpn: float,
        current_ibor: float,
        future_ibor: float,
        clean_price: float,
    ):
        """Calculate the bond's yield to maturity by solving the price
        yield relationship using a one-dimensional root solver."""

        self.accrued_interest(settle_dt, next_cpn)

        # Accrued needs to be adjusted to par notional
        self.accrued = self.accrual_factor * next_cpn * self.par

        dirty_price = clean_price + self.accrued

        argtuple = (
            self,
            settle_dt,
            next_cpn,
            current_ibor,
            future_ibor,
            dirty_price,
        )

        dm = optimize.newton(
            _f,
            x0=0.01,  # initial value of 10%
            fprime=None,
            args=argtuple,
            tol=1e-12,
            maxiter=50,
            fprime2=None,
        )

        return dm

    ###########################################################################

    def _set_cpn_period(self, settle_dt: Date):
        """Set the previous and next coupon dates that bracket the settlement
        date so that the pricing and accrued interest methods can be called in
        any order."""

        num_flows = len(self.cpn_dts)

        if num_flows == 0:
            raise FinError("Not enough flow dates.")

        for i in range(1, num_flows):
            if self.cpn_dts[i] > settle_dt:
                self._pcd = self.cpn_dts[i - 1]
                self._ncd = self.cpn_dts[i]
                self._ref_dt = self._first_ref_dt() if i == 1 else self._pcd
                return

        raise FinError("Settlement date is after the final coupon date.")

    ###########################################################################

    def _first_ref_dt(self):
        """Start of the regular coupon period that ends on the first coupon
        date. It precedes the issue date when the first period is short."""

        num_months = int(12 / self.freq) * (len(self.cpn_dts) - 1)
        ref_dt = self.maturity_dt.add_months(-num_months)

        if self.maturity_dt.is_eom():
            ref_dt = ref_dt.eom()

        return ref_dt

    ###########################################################################

    def _year_frac(self, dt1: Date, dt2: Date):
        """DayCount.year_frac for two dates in the current coupon period.

        ACT/ACT ICMA measures against the regular coupon period, so a short
        first period earns only a fraction of a coupon (ICMA Rule 251)."""

        if self.accrual_dc_type == DayCountTypes.ACT_ACT_ICMA:
            num = dt2 - dt1
            den = self.freq * (self._ncd - self._ref_dt)
            return num / den, num, den

        dc = DayCount(self.accrual_dc_type)
        return dc.year_frac(dt1, dt2, self._ncd, self.freq_type)

    ###########################################################################

    def accrued_interest(self, settle_dt: Date, next_cpn: float):
        """Calculate the amount of coupon that has accrued between the
        previous coupon date and the settlement date. Ex-dividend dates are
        not handled. Contact me if you need this functionality."""

        num_flows = len(self.cpn_dts)

        if num_flows == 0:
            raise FinError("Accrued interest - not enough flow dates.")

        self._set_cpn_period(settle_dt)

        (acc_factor, num, _) = self._year_frac(self._pcd, settle_dt)

        self.alpha = 1.0 - acc_factor * self.freq

        if self.accrual_dc_type == DayCountTypes.ACT_ACT_ICMA:
            # Count from the start of the regular period, as Bond does
            (ref_factor, _, _) = self._year_frac(self._ref_dt, settle_dt)
            self.alpha = 1.0 - ref_factor * self.freq

        self.accrual_factor = acc_factor
        self.accrued_days = num
        self.accrued_int = acc_factor * next_cpn * 1.0

        return self.accrued_int

    ###########################################################################

    def print_payments(self, settle_dt: Date):
        """Print a list of the unadjusted coupon payment dates used in
        analytic calculations for the bond."""
        self._calculate_cpn_dts()
        for dt in self.cpn_dts[1:-1]:
            print(dt)

        print(self.cpn_dts[-1])

    ###########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("ISSUE DATE", self.issue_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string(
            "QUOTED MARGIN", self.quoted_margin * 10000.0, " bp"
        )
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("DAY COUNT", self.accrual_dc_type)
        return s

    ###########################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
