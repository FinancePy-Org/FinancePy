##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from copy import deepcopy

from ...utils.date import Date
from ...utils.error import FinError
from ...utils.frequency import FrequencyTypes
from ...utils.schedule import Schedule
from ...utils.global_types import SwapTypes
from ...utils.helpers import check_argument_types, label_to_string
from ...utils.check_values import check_curve_dt
from ...market.curves.discount_curve import DiscountCurve
from ...market.curves.cds_curve import CDSCurve
from ...models.black import Black
from ...models.model import Model
from ...models.sabr import SABR

from .ibor_swap import IborSwap
from .ibor_swaption import IborSwaption

########################################################################################


class IborSwapCVA:
    """The credit valuation adjustment (CVA) of one interest rate swap: the
    value today of what its holder loses if the counterparty defaults. The
    value of the swap with counterparty risk is its value without it less the
    CVA.

    If the counterparty defaults, the holder loses a fraction (1 - recovery) of
    the value of the remaining swap if that is positive, and nothing if it is
    negative. The exposure on a future date is therefore a European swaption on
    the remaining swap. With grid dates t_1 < ... < t_n and t_0 the valuation
    date

        CVA = (1 - recovery) x sum_i (Q(t_{i-1}) - Q(t_i)) x swaption(t_i)

    where Q is the survival probability of the counterparty and swaption(t_i)
    is the value today of the option to enter the remaining swap on t_i. A
    default inside a period is moved to the end of the period, after the
    payments of that date have been made. See equations (5.1) to (5.3) of

        J. Cerny and J. Witzany, Interest Rate Swap Credit Valuation
        Adjustment, IES Working Paper 16/2014, Charles University in Prague

    which attributes the swaption formula to Sorensen and Bollier (1994).

    By default the grid is the payment dates of the fixed leg. If the legs pay
    at different frequencies then one side has a coupon outstanding between
    those dates, which can be most of the exposure. A finer grid captures it.

    The limits are:

    - One swap, with no netting against other trades and no collateral.
    - Unilateral: the holder of the swap does not default.
    - Default is independent of interest rates, so no wrong-way risk.
    - The discount curve is also the index curve."""

    def __init__(
        self,
        swap: IborSwap,
        recovery_rate: float,
        freq_type: FrequencyTypes | None = None,
    ) -> None:
        """Create the CVA from the swap, seen from its holder, and the recovery
        rate of the counterparty. freq_type is the frequency of the grid on
        which a default is recognised. If it is None then the grid has the
        frequency of the fixed leg."""

        check_argument_types(self.__init__, locals())

        if not 0.0 <= recovery_rate <= 1.0:
            raise FinError("Recovery rate must lie in [0.0, 1.0].")

        if swap.fixed_leg.notional <= 0.0:
            raise FinError("Notional must be positive.")

        self.swap = swap
        self.recovery_rate = recovery_rate
        self.freq_type = swap.fixed_leg.freq_type if freq_type is None else freq_type

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        model: Model,
        first_fixing_rate: float = None,
    ) -> float:
        """Value the CVA as a positive amount. The survival curve is the one of
        the counterparty and the model is any model that IborSwaption takes.
        Both curves must be anchored on the valuation date, on which the
        counterparty has not defaulted. See expected_exposures for
        first_fixing_rate."""

        self._check_curve(value_dt, survival_curve)

        exposure_dts, exposures = self.expected_exposures(value_dt, discount_curve, model, first_fixing_rate)

        prev_q = survival_curve.survival_prob(value_dt)
        expected_loss = 0.0

        for dt, exposure in zip(exposure_dts, exposures):
            q = survival_curve.survival_prob(dt)
            expected_loss += (prev_q - q) * exposure
            prev_q = q

        return float((1.0 - self.recovery_rate) * expected_loss)

    ###########################################################################

    def expected_exposures(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        model: Model,
        first_fixing_rate: float = None,
    ) -> tuple:
        """Return the grid dates after the valuation date and, for each of
        them, the value today of the option to enter the remaining swap. The
        last grid date is left out as nothing remains to be paid after it. For
        a swap that starts in the future the first grid date is its start date.

        first_fixing_rate is only used on grid dates inside the floating rate
        period that began before the valuation date, whose rate is known."""

        self._check_curve(value_dt, discount_curve)

        fixed_leg = self.swap.fixed_leg

        if value_dt >= fixed_leg.payment_dts[-1]:
            raise FinError("Swap has matured: last payment date is on or before the valuation date.")

        grid_dts = Schedule(
            fixed_leg.effective_dt,
            fixed_leg.termination_dt,
            self.freq_type,
            fixed_leg.calendar_type,
            fixed_leg.bus_day_adjust_type,
            fixed_leg.date_gen_rule_type,
            end_of_month=fixed_leg.end_of_month,
        ).schedule_dts()

        exposure_dts = [dt for dt in grid_dts[:-1] if dt > value_dt]

        # The legs store their last valuation, so the swap itself is not used
        swap = deepcopy(self.swap)
        exposures = []

        for dt in exposure_dts:
            swaption = self._swaption(swap, value_dt, dt, discount_curve, first_fixing_rate)

            if swaption.fixed_cpn < 0.0 and isinstance(model, (Black, SABR)):
                raise FinError(
                    f"The swaption for the exposure on {dt} has a negative fixed rate. "
                    "Use a model that allows it, such as Bachelier."
                )

            exposures.append(float(swaption.value(value_dt, discount_curve, model)))

        return exposure_dts, exposures

    ###########################################################################

    @staticmethod
    def _check_curve(value_dt, curve):
        """Survival and option expiry are both measured from the curve date."""

        check_curve_dt(value_dt, curve)

        if value_dt != curve.anchor_dt:
            raise FinError("Valuation date must be the anchor date of the curves.")

    ###########################################################################

    @staticmethod
    def _swaption(swap, value_dt, exercise_dt, discount_curve, first_fixing_rate):
        """The swaption that replaces the swap on the exercise date.

        The swap underlying an IborSwaption starts to accrue on the exercise
        date. On a payment date of both legs that is the remaining swap. On
        other dates the remaining swap also pays the coupons that have accrued
        since the last payments, and it can have a floating spread. The fixed
        rate of the swaption is moved so that the forward values of the two
        swaps are the same. It can become negative if the floating leg pays
        less often than the fixed leg."""

        fixed_leg = swap.fixed_leg
        float_leg = swap.float_leg

        for start_dt, payment_dt in zip(float_leg.start_accrued_dts, float_leg.payment_dts):
            if start_dt < value_dt and payment_dt > exercise_dt:
                if first_fixing_rate is None:
                    raise FinError(f"First fixing rate required for the exposure on {exercise_dt}.")
                break
        else:
            first_fixing_rate = None

        terms = {
            "notional": fixed_leg.notional,
            "float_freq_type": float_leg.freq_type,
            "float_dc_type": float_leg.accrual_dc_type,
            "calendar_type": fixed_leg.calendar_type,
            "bus_day_adjust_type": fixed_leg.bus_day_adjust_type,
            "date_gen_rule_type": fixed_leg.date_gen_rule_type,
        }

        new_swap = IborSwap(
            exercise_dt,
            fixed_leg.termination_dt,
            fixed_leg.leg_type,
            fixed_leg.cpn,
            fixed_leg.freq_type,
            fixed_leg.accrual_dc_type,
            **terms,
        )

        # Forward values on the exercise date
        remaining_value = swap.value(exercise_dt, discount_curve, first_fixing_rate=first_fixing_rate)
        value_gap = remaining_value - new_swap.value(exercise_dt, discount_curve)
        rate_gap = value_gap / new_swap.pv01(exercise_dt, discount_curve) / fixed_leg.notional

        if fixed_leg.leg_type == SwapTypes.PAY:
            rate_gap = -rate_gap

        return IborSwaption(
            value_dt,
            exercise_dt,
            fixed_leg.termination_dt,
            fixed_leg.leg_type,
            fixed_leg.cpn + rate_gap,
            fixed_leg.freq_type,
            fixed_leg.accrual_dc_type,
            **terms,
        )

    ###########################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("RECOVERY RATE", self.recovery_rate)
        s += label_to_string("GRID FREQUENCY", self.freq_type)
        s += repr(self.swap)
        return s

    ###########################################################################

    def _print(self):
        print(self)


########################################################################################
