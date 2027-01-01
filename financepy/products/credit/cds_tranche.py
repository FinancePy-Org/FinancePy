##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################


from math import sqrt
from enum import Enum

import numpy as np
from scipy.special import roots_hermitenorm

from ...models.gauss_copula_onefactor import gauss_tranch_surv_prob_gauss_fit
from ...models.gauss_copula_onefactor import gauss_tranche_surv_prob_adj_binomial
from ...models.gauss_copula_onefactor import gauss_tranche_surv_prob_recursion
from ...models.gauss_copula_lhp import tranche_surv_prob_lhp
from ...models.gauss_copula_saddlepoint import gauss_tranche_surv_prob_saddlepoint

from ...utils.day_count import DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes, DateGenRuleTypes
from ...utils.error import FinError
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.global_vars import ONE_MILLION
from ...utils.helpers import check_argument_types, label_to_string
from ...utils.date import Date
from ...utils.check_values import check_curve_dt

from ...utils.global_vars import CLEAN

from ...products.credit.cds import CDS
from ...market.curves.cds_curve import CDSCurve

from ...market.curves.interpolator import InterpTypes, interpolate

from ...utils.valuation_log import (
    log_section,
    log_value,
    log_table,
    log_row,
    log_amount,
    log_percentage,
)

########################################################################################


class DefaultLossDbnAlgoTypes(Enum):
    RECURSION = 1
    ADJUSTED_BINOMIAL = 2
    GAUSSIAN = 3
    LHP = 4
    SADDLEPOINT = 5


########################################################################################


class CDSTranche:

    def __init__(
        self,
        step_in_dt: Date,
        maturity_dt: Date,
        k1: float,
        k2: float,
        notional: float = ONE_MILLION,
        running_cpn: float = 0.0,
        long_protect: bool = True,
        freq_type: FrequencyTypes = FrequencyTypes.QUARTERLY,
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes | list | tuple = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
    ) -> None:

        check_argument_types(self.__init__, locals())

        if not 0.0 <= k1 < k2 <= 1.0:
            raise FinError("Require 0 <= k_1 < k_2 <= 1")

        self.k1 = k1
        self.k2 = k2

        self.step_in_dt = step_in_dt
        self.maturity_dt = maturity_dt
        self.notional = notional
        self.running_cpn = running_cpn
        self.long_protect = long_protect
        self.accrual_dc_type = accrual_dc_type
        self.date_gen_rule_type = date_gen_rule_type
        self.calendar_type = calendar_type
        self.freq_type = freq_type
        self.bus_day_adjust_type = bus_day_adjust_type

        notional = 1.0

        self.cds_contract = CDS(
            self.step_in_dt,
            self.maturity_dt,
            self.running_cpn,
            notional,
            self.long_protect,
            self.freq_type,
            self.accrual_dc_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        )

    ####################################################################################

    def value_bc(
        self,
        value_dt: Date,
        issuer_curves: list[CDSCurve],
        upfront,
        running_cpn: float,
        corr1,
        corr2=None,
        num_points: int = 32,
        algorithm: DefaultLossDbnAlgoTypes = DefaultLossDbnAlgoTypes.RECURSION,
    ):

        check_curve_dt(value_dt, *issuer_curves)

        num_credits = len(issuer_curves)
        k1 = self.k1
        k2 = self.k2
        t_mat = (self.maturity_dt - value_dt) / G_DAYS_IN_YEAR

        if t_mat < 0.0:
            raise FinError("Value date is after maturity date")

        if abs(k1 - k2) < 0.00000001:
            output = np.zeros(4)
            output[0] = 0.0
            output[1] = 0.0
            output[2] = 0.0
            output[3] = 0.0
            return output

        if k1 > k2:
            raise FinError("k_1 > k_2")

        kappa = k2 / (k2 - k1)

        # Coupons paid on or before the valuation date are no longer valued
        payment_dts = [dt for dt in self.cds_contract.payment_dts if dt > value_dt]
        num_payments = len(payment_dts)
        num_times = num_payments + 1

        # Equal-weight surviving names, with attachment points already adjusted.
        top = k2 == 1.0
        if not num_credits:
            raise FinError("At least one issuer curve is required")
        beta_1 = sqrt(corr1)
        beta_2 = None if top else sqrt(corr2)
        beta_vector1 = np.full(num_credits, beta_1)
        beta_vector2 = None if top else np.full(num_credits, beta_2)

        def tranche_survival(attachment, strike, q, beta, loadings):
            if strike == 0.0:
                return 1.0
            if algorithm == DefaultLossDbnAlgoTypes.LHP:
                return tranche_surv_prob_lhp(
                    attachment, strike, num_credits, q, recovery_rates, beta
                )
            methods = {
                DefaultLossDbnAlgoTypes.RECURSION: gauss_tranche_surv_prob_recursion,
                DefaultLossDbnAlgoTypes.ADJUSTED_BINOMIAL: gauss_tranche_surv_prob_adj_binomial,
                DefaultLossDbnAlgoTypes.GAUSSIAN: gauss_tranch_surv_prob_gauss_fit,
                DefaultLossDbnAlgoTypes.SADDLEPOINT: gauss_tranche_surv_prob_saddlepoint,
            }
            if algorithm not in methods:
                raise FinError("Unknown loss distribution algorithm")
            return methods[algorithm](
                attachment, strike, num_credits, q, recovery_rates, loadings, num_points
            )

        # Initialise the tranche survival curves.
        qt1 = np.ones(num_times)
        qt2 = np.ones(num_times)

        tranche_times = np.zeros(num_times)
        tranche_surv_curve = np.ones(num_times)

        # Construct the valuation time grid.
        # The first point is the valuation date.
        for i in range(num_payments):
            tranche_times[i + 1] = (
                payment_dts[i] - value_dt
            ) / G_DAYS_IN_YEAR

        # Precalculate recovery rates and issuer survival probabilities.
        recovery_rates = np.zeros(num_credits)
        q_matrix = np.ones((num_times, num_credits))

        interp_type = InterpTypes.FLAT_FWD_RATES.value

        for j in range(num_credits):

            issuer_curve = issuer_curves[j]

            recovery_rates[j] = issuer_curve.recovery_rate

            q_matrix[1:, j] = interpolate(
                tranche_times[1:],
                issuer_curve._times,
                issuer_curve._qs,
                interp_type,
            )

        premium_q = np.ones(num_times)
        width = k2 - k1
        # Top-down recovery amortisation is linear only if recoveries
        # cannot exhaust this tranche. Otherwise a capped expectation is needed.
        if top and np.mean(recovery_rates) > width + 1e-12:
            raise FinError("Top tranche requires capped recovery modelling")

        for i in range(1, num_times):
            q_vector = q_matrix[i, :]
            if top:
                # The full portfolio has no correlation parameter. Integrate
                # the top payoff directly at the attachment correlation.
                defaults = 1.0 - q_vector
                if k1 == 0.0:
                    remaining = 1.0 - np.mean(defaults * (1.0 - recovery_rates))
                else:
                    remaining = tranche_survival(k1, k2, q_vector, beta_1, beta_vector1)
                previous = tranche_surv_curve[i - 1]
                tol = 1e-9
                if not np.isfinite(remaining) or not -tol <= remaining <= previous + tol:
                    raise FinError(
                        f"Invalid direct survival for [{k1}, {k2}] at {payment_dts[i-1]}, "
                        f"algorithm={algorithm}, points={num_points}, corr1={corr1}, "
                        f"previous={previous:.14g}, current={remaining:.14g}"
                    )
                tranche_surv_curve[i] = np.clip(remaining, 0.0, previous)
                outstanding = tranche_surv_curve[i] - np.mean(defaults * recovery_rates) / width
                if not np.isfinite(outstanding) or not -tol <= outstanding <= premium_q[i-1] + tol:
                    raise FinError(
                        f"Invalid outstanding at {payment_dts[i-1]}, algorithm={algorithm}, "
                        f"previous={premium_q[i-1]:.14g}, current={outstanding:.14g}"
                    )
                premium_q[i] = np.clip(outstanding, 0.0, premium_q[i-1])
                continue

            qt1[i] = tranche_survival(0.0, k1, q_vector, beta_1, beta_vector1)
            qt2[i] = tranche_survival(0.0, k2, q_vector, beta_2, beta_vector2)
            if qt1[i] > qt1[i - 1]:
                raise FinError("Tranche k_1 survival probabilities not decreasing.")

            if qt2[i] > qt2[i - 1]:
                raise FinError("Tranche k_2 survival probabilities not decreasing.")

            tranche_surv_curve[i] = kappa * qt2[i] + (1.0 - kappa) * qt1[i]

        curve_recovery = 0.0  # For tranches only
        libor_curve = issuer_curves[0].libor_curve
        tranche_curve = CDSCurve(value_dt, [], libor_curve, curve_recovery)
        tranche_curve.set_times(tranche_times)
        tranche_curve.set_qs(tranche_surv_curve)

        prot_leg_pv = self.cds_contract.prot_leg_pv(
            value_dt, tranche_curve, curve_recovery
        )
        premium_curve = tranche_curve
        if top:
            premium_curve = CDSCurve(value_dt, [], libor_curve, curve_recovery)
            premium_curve.set_times(tranche_times)
            premium_curve.set_qs(premium_q)
        rpv01 = self.cds_contract.rpv01(value_dt, premium_curve)[CLEAN]

        mtm = self.notional * (prot_leg_pv - upfront - rpv01 * running_cpn)

        if not self.long_protect:
            mtm *= -1.0

        tranche_output = np.zeros(4)
        tranche_output[0] = mtm
        tranche_output[1] = rpv01 * self.notional * running_cpn
        tranche_output[2] = prot_leg_pv * self.notional
        tranche_output[3] = prot_leg_pv / rpv01

        return tranche_output

    ########################################################################################

    def scenario_analysis(
        self,
        num_credits: int,
        annual_default_rate: float,
        recovery_rate: float,
        upfront: float = 0.0,
        amortise: bool = True,
    ):
        """Generate deterministic tranche cash flows assuming a
        constant annual default fraction (linear cumulative defaults)
        and recovery rate.

        Positive cash flows are receipts by the holder.
        Negative cash flows are payments by the holder.

        Credit events are grouped into coupon periods.
        Premium accrual on reductions in tranche notional is
        approximated using the midpoint of the coupon period.

        Results are reported using ValuationLog.
        """

        from ...utils.day_count import DayCount

        if num_credits <= 0 or int(num_credits) != num_credits:
            raise FinError("Number of credits must be a positive integer")

        if annual_default_rate < 0.0:
            raise FinError("Default rate cannot be negative")

        if not 0.0 <= recovery_rate <= 1.0:
            raise FinError("Recovery rate must be between zero and one")

        num_credits = int(num_credits)

        k1 = self.k1
        k2 = self.k2
        width = k2 - k1

        notional = self.notional
        coupon = self.running_cpn

        sign = 1.0 if self.long_protect else -1.0

        dc = DayCount(self.accrual_dc_type)

        def fmt(value, decimals=2):
            if round(value, decimals) == 0:
                return ""
            return f"{value:,.{decimals}f}"

        # Log scenario inputs.

#        log_section("CDS Index Tranche Scenario Analysis")

        # log_value(
        #     "Protection Start Date", self.step_in_dt,
        #     "Maturity Date", self.maturity_dt,
        #     "Number of Credits", num_credits,
        #     level=1,
        # )

        # log_percentage("Attachment Point", k1)
        # log_percentage("Detachment Point", k2)
        # log_percentage("Annual Default Intensity", annual_default_rate)
        # log_percentage("Recovery Rate", recovery_rate)
        # log_percentage("Running Coupon", coupon)
        # log_percentage("Upfront", upfront)
        # log_amount("Tranche Notional", notional)

        # log_value(
        #     "Recovery Amortisation", amortise,
        #     "Long Protection", self.long_protect,
        #     level=1,
        # )

        # log_section("Tranche Cash Flows")

        log_table(
            "Payment Date",
            "Defaults",
            "$L(T)$ (%)",
            "$L(T,K_1,K_2)$ (%)",
            "$N(T)$",
            "Prem",
            "Prot",
            "Upfront",
            level=1,
        )

        # Initialise scenario.

        previous_dt = self.step_in_dt
        previous_loss = 0.0
        previous_notional = notional

        # Upfront payment at inception.

        upfront_cf = -sign * upfront * notional

        log_row(
            self.step_in_dt,
            "",
            "",
            "",
            fmt(notional, 3),
            "",
            "",
            fmt(upfront_cf, 3),
        )

        # Calculate cash flows for each coupon period.

        for payment_dt in self.cds_contract.payment_dts:

            if payment_dt <= previous_dt:
                continue

            event_dt = min(payment_dt, self.maturity_dt)

            t = (event_dt - self.step_in_dt) / G_DAYS_IN_YEAR

            # Cumulative number of defaults.

            default_fraction = annual_default_rate * t

            total_defaults = min(
                num_credits,
                np.floor(num_credits * default_fraction)
            )

            # Cumulative portfolio losses and recoveries.

            portfolio_loss = (
                total_defaults * (1.0 - recovery_rate)
                / num_credits
            )

            portfolio_recovery = (
                total_defaults * recovery_rate
                / num_credits
            )

            # Cumulative tranche loss fraction.

            tranche_loss = np.clip(
                (portfolio_loss - k1) / width,
                0.0,
                1.0
            )

            # Cumulative tranche amortisation fraction.

            if amortise:

                tranche_amort = np.clip(
                    (k2 - 1.0 + portfolio_recovery) / width,
                    0.0,
                    1.0
                )

            else:

                tranche_amort = 0.0

            # Outstanding tranche notional.

            outstanding_fraction = max(
                1.0 - tranche_loss - tranche_amort,
                0.0
            )

            outstanding_notional = (
                notional * outstanding_fraction
            )

            # Protection payment on incremental tranche loss.

            protection_cf = sign * notional * (
                tranche_loss - previous_loss
            )

            # Coupon accrual fraction.

            accrual = dc.year_frac(
                previous_dt,
                event_dt
            )[0]

            # Midpoint approximation for premium accrual.

            average_notional = 0.5 * (
                previous_notional + outstanding_notional
            )

            premium_cf = (
                -sign * coupon * accrual * average_notional
            )

            # Log the cash flows directly.

            log_row(
                payment_dt,
                fmt(total_defaults, 0),
                fmt(100.0 * portfolio_loss, 2),
                fmt(100.0 * tranche_loss, 3),
                fmt(outstanding_notional, 3),
                fmt(premium_cf, 3),
                fmt(protection_cf, 3),
                "",
            )

            # Update scenario state.

            previous_dt = event_dt
            previous_loss = tranche_loss
            previous_notional = outstanding_notional

            if event_dt >= self.maturity_dt:
                break

    ########################################################################################

    @staticmethod
    def adjusted_tranche_points(k1: float,
                                k2: float,
                                portfolio_loss: float,
                                portfolio_recovery: float):
        """Return adjusted attachment and detachment points
        and the remaining fraction of original tranche notional.

        All inputs are relative to original portfolio notional.
        """

        index_factor = 1.0 - portfolio_loss - portfolio_recovery

        if index_factor <= 0.0:
            return 0.0, 0.0, 0.0

        k1_adj = np.clip(
            (k1 - portfolio_loss) / index_factor,
            0.0, 1.0
        )

        k2_adj = np.clip(
            (k2 - portfolio_loss) / index_factor,
            0.0, 1.0
        )

        tranche_factor = (
            index_factor * (k2_adj - k1_adj) / (k2 - k1)
        )

        return k1_adj, k2_adj, tranche_factor

    ########################################################################################

    def __repr__(self):
        """Print out details of the CDSTranche contract."""
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("STEP-IN DATE", self.step_in_dt)
        s += label_to_string("MATURITY_DATE", self.maturity_dt)
        s += label_to_string("ATTACHMENT POINT (K1)", self.k1)
        s += label_to_string("DETACHMENT POINT (K2)", self.k2)
        s += label_to_string("NOTIONAL", self.notional)
        s += label_to_string("RUNNING COUPON", self.running_cpn * 10000, "bp\n")
        s += label_to_string("LONG PROTECTION", self.long_protect)
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("DAYCOUNT", self.accrual_dc_type)
        s += label_to_string("CALENDAR", self.calendar_type)
        s += label_to_string("BUS_DAY_ADJUST", self.bus_day_adjust_type)
        s += label_to_string("DATE_GEN_RULE", self.date_gen_rule_type)
        return s

    ####################################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)

    ########################################################################################
