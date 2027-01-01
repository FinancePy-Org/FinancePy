############################################################################
# # Copyright (C) 2018, 2019, 2020 Dominic O'Kane
############################################################################

import numpy as np

from ...utils.date import Date
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes
from ...utils.calendar import DateGenRuleTypes
from ...utils.day_count import DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.global_vars import ONE_MILLION
from ...utils.global_types import ExerciseTypes
from ...utils.global_types import SwapTypes
from ...utils.error import FinError
from ...utils.helpers import label_to_string, check_argument_types
from ...utils.check_values import check_curve_dt
from ...market.curves.discount_curve import DiscountCurve
from ...utils.valuation_log import log_value, log_table, log_row
from ...utils.mc_result import MCResult
from ...utils.stats import std_err


from .ibor_swap import IborSwap

from ...models.bdt_tree import BDTTree
from ...models.bk_tree import BKTree
from ...models.hw_tree import HWTree
from ...models.g2pp import G2PlusPlus
from ...models.bermudan_swaption_lsmc import bermudan_swaption_lsmc

#########################################################################


class IborBermudanSwaption:
    """This is the class for the Bermudan-style swaption, an option to
    enter into a swap (payer or receiver of the fixed coupon), that
    starts in the future and with a fixed maturity, at a swap rate
    fixed today. This swaption can be exercised on any of the fixed
    coupon payment dates after the first exercise date."""

    def __init__(
        self,
        settle_dt: Date,
        exercise_dt: Date,
        maturity_dt: Date,
        fixed_leg_type: SwapTypes,
        exercise_type: ExerciseTypes,
        fixed_cpn: float,
        fixed_freq_type: FrequencyTypes,
        fixed_dc_type: DayCountTypes,
        notional=ONE_MILLION,
        float_freq_type=FrequencyTypes.QUARTERLY,
        float_dc_type=DayCountTypes.THIRTY_E_360,
        calendar_type=CalendarTypes.WEEKEND,
        bus_day_adjust_type=BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type=DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create a Bermudan swaption contract. This is an option to enter
        into a payer or receiver swap at a fixed coupon on all the fixed
        # leg coupon dates until the exercise date inclusive."""

        check_argument_types(self.__init__, locals())

        if settle_dt > exercise_dt:
            raise FinError("Settlement date must be before expiry date")

        if exercise_dt > maturity_dt:
            raise FinError("Exercise date must be before swap maturity date")

        if exercise_type == ExerciseTypes.AMERICAN:
            raise FinError("American optionality not supported.")

        self.settle_dt = settle_dt
        self.exercise_dt = exercise_dt
        self.maturity_dt = maturity_dt
        self.fixed_leg_type = fixed_leg_type
        self.exercise_type = exercise_type

        self.notional = notional

        self.fixed_cpn = fixed_cpn
        self.fixed_freq_type = fixed_freq_type
        self.fixed_dc_type = fixed_dc_type

        self.float_freq_type = float_freq_type
        self.float_dc_type = float_dc_type

        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type

        self.pv01 = None
        self.fwd_swap_rate = None
        self.forward_df = None
        self.underlying_swap = None
        self.cpn_times = None
        self.cpn_flows = None
        self.call_times = None

    ###################################################################

    def _build_flows(self, value_dt: Date, discount_curve: DiscountCurve):
        """Create the underlying swap and the times and amounts of its fixed
        coupons. The first time is the first exercise date, with no flow."""

        float_spread = 0.0

        check_curve_dt(value_dt, discount_curve)

        # The underlying is a swap in which we pay the fixed amount
        self.underlying_swap = IborSwap(
            self.exercise_dt,
            self.maturity_dt,
            self.fixed_leg_type,
            self.fixed_cpn,
            self.fixed_freq_type,
            self.fixed_dc_type,
            self.notional,
            float_spread,
            self.float_freq_type,
            self.float_dc_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        )

        #  I need to do this to generate the fixed leg flows
        self.pv01 = self.underlying_swap.pv01(value_dt, discount_curve)
        t_exp = (self.exercise_dt - value_dt) / G_DAYS_IN_YEAR

        cpn_times = [t_exp]
        cpn_flows = [0.0]

        # The first flow is the expiry date
        num_flows = len(self.underlying_swap.fixed_leg.payment_dts)

        swap = self.underlying_swap

        for i_flow in range(0, num_flows):

            flow_dt = self.underlying_swap.fixed_leg.payment_dts[i_flow]

            if flow_dt > self.exercise_dt:
                cpn_time = (flow_dt - value_dt) / G_DAYS_IN_YEAR
                cpn_flow = swap.fixed_leg.payments[i_flow] / self.notional
                cpn_times.append(cpn_time)
                cpn_flows.append(cpn_flow)

        cpn_times = np.array(cpn_times)
        cpn_flows = np.array(cpn_flows)

        self.cpn_times = cpn_times
        self.cpn_flows = cpn_flows

        # Allow exercise on coupon dates but control this later for europeans
        self.call_times = cpn_times

    ###################################################################

    def value(self, value_dt: Date, discount_curve: DiscountCurve, model):
        """Value the Bermudan swaption using the specified model and a
        discount curve. The choices of model are the Hull-White model,
        the Black-Karasinski model and the Black-Derman-Toy model."""

        self._build_flows(value_dt, discount_curve)

        cpn_times = self.cpn_times
        cpn_flows = self.cpn_flows
        t_exp = cpn_times[0]

        # The tree ends on the last payment date, which is the maturity date
        # moved to a business day, so it can differ from the maturity date
        t_mat = cpn_times[-1]

        df_times, df_values = discount_curve.tree_dfs(t_mat, value_dt)

        face_amount = 1.0
        strike_price = 1.0  # Floating leg is assumed to price at par

        ##################################################################
        # For both models, the tree needs to extend out to maturity
        # because of the multi-callable nature of the Bermudan Swaption
        ##################################################################

        if isinstance(model, (BDTTree, BKTree, HWTree)):

            model.build_tree(t_mat, df_times, df_values)
            v = model.bermudan_swaption(
                t_exp,
                t_mat,
                strike_price,
                face_amount,
                cpn_times,
                cpn_flows,
                self.exercise_type,
            )
        else:

            raise FinError("Invalid model choice for Bermudan Swaption")

        if self.fixed_leg_type == SwapTypes.RECEIVE:
            v = self.notional * v[1]
        elif self.fixed_leg_type == SwapTypes.PAY:
            v = self.notional * v[0]

        return v

    ######################################################################

    def value_mc(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        model: G2PlusPlus,
        num_paths: int = 50000,
        poly_degree: int = 4,
        seed: int = 4242,
    ) -> MCResult:
        """Value the Bermudan swaption by least squares Monte Carlo in the
        two-factor Gaussian model G2++. With eta = 0 this is the Hull-White
        model with mean reversion a and volatility sigma.

        The exercise rule is estimated on num_paths paths with polynomials up
        to poly_degree in the two factors, and the value on as many new paths.
        The rule is not quite the best one, so the expected value is slightly
        below the true value. The degree is lower at dates with few paths on
        which exercise pays.

        The standard error is that of the antithetic pairs for the estimated
        rule. It includes neither this difference nor the variability of the
        rule from the paths it is estimated on, so values for different seeds
        can vary by slightly more."""

        if not isinstance(model, G2PlusPlus):
            raise FinError("The Monte Carlo valuation needs the G2PlusPlus model.")

        if num_paths < 4:
            raise FinError("Number of Monte Carlo paths must be at least 4.")

        if poly_degree < 0:
            raise FinError("The polynomial degree cannot be negative.")

        self._build_flows(value_dt, discount_curve)

        if self.cpn_times[0] < 0.0:
            raise FinError("Option expiry time negative.")

        # The coupon dates after the first exercise date, which is flow zero
        fixed_leg = self.underlying_swap.fixed_leg
        cpn_dts = [dt for dt in fixed_leg.payment_dts if dt > self.exercise_dt]
        dfs = np.array([discount_curve.df(dt) for dt in [self.exercise_dt] + cpn_dts])
        dfs /= discount_curve.df(value_dt)

        # Nothing is left to exercise into on the last payment date
        num_exercises = 1 if self.exercise_type == ExerciseTypes.EUROPEAN else len(cpn_dts)

        values = bermudan_swaption_lsmc(
            model,
            self.call_times[:num_exercises],
            dfs[:num_exercises],
            self.cpn_times[1:],
            self.cpn_flows[1:],
            dfs[1:],
            1 if self.fixed_leg_type == SwapTypes.PAY else -1,
            num_paths,
            poly_degree,
            seed,
        )

        values = values * self.notional
        return MCResult(float(np.mean(values)), float(std_err(values)))

    ######################################################################

    def print_swaption_value(self):
        """Print the swaption value and the underlying swap details."""

        print("SWAP PV01:", self.pv01)

        n = len(self.cpn_times)
        for i in range(0, n):
            print("CPN TIME: ", self.cpn_times[i], "PAYMENT", self.cpn_flows[i])

        n = len(self.call_times)
        for i in range(0, n):
            print("CALL TIME: ", self.call_times[i])

    ######################################################################

    def __repr__(self):
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("EXERCISE DATE", self.exercise_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("SWAP FIXED LEG TYPE", self.fixed_leg_type)
        s += label_to_string("EXERCISE TYPE", self.exercise_type)
        s += label_to_string("FIXED COUPON", self.fixed_cpn)
        s += label_to_string("FIXED FREQUENCY", self.fixed_freq_type)
        s += label_to_string("FIXED DAYCOUNT", self.fixed_dc_type)
        s += label_to_string("FLOAT FREQUENCY", self.float_freq_type)
        s += label_to_string("FLOAT DAYCOUNT TYPE", self.float_dc_type)
        s += label_to_string("NOTIONAL", self.notional)
        return s

    #####################################################################

    def _print(self):
        print(self)


#########################################################################
