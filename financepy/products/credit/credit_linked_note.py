##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from copy import deepcopy

import numpy as np

from ...utils.date import Date
from ...utils.error import FinError
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes, DateGenRuleTypes
from ...utils.day_count import DayCount, DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.global_vars import ONE_MILLION
from ...utils.global_vars import CLEAN, DIRTY
from ...utils.helpers import check_argument_types
from ...utils.helpers import label_to_string, table_to_string
from ...utils.check_values import check_curve_dt
from ...utils.schedule import Schedule
from ...utils.stats import std_err
from ...utils.mc_result import MCResult

from ...models.gauss_copula import gauss_default_times
from ...models.gauss_copula_bivariate import gauss_first_default_dbn, EQUAL_TOL

from ...market.curves.interpolator import interpolate, InterpTypes
from ...market.curves.cds_curve import CDSCurve
from .cds import ONE_BP, ONE_PCT

# Bump of the correlation used for the correlation sensitivity
CORR_BUMP = 1.0e-4

########################################################################################


class CreditLinkedNote:
    """A single-name credit linked note. The note is issued by one entity and
    its payments are linked to the credit of a second one, the reference
    entity. It pays a fixed coupon and repays the notional at maturity unless
    the issuer or the reference entity suffers a credit event before then.

    The note terminates at the first credit event. If the issuer defaults
    first the holder receives the issuer recovery rate times the notional. If
    the reference entity defaults first the holder receives the reference
    recovery rate times the notional. Settlement is in cash at the time of
    the credit event, with or without the coupon that has accrued since the
    last coupon date.

    The default times of the two entities are joined by a Gaussian copula
    with a single correlation. The value is calculated from the joint
    survival probability on the coupon dates and from the two first-default
    densities, see financepy.models.gauss_copula_bivariate. A Monte Carlo
    valuation that simulates the default times is also provided."""

    def __init__(
        self,
        issue_dt: Date,
        maturity_dt: Date,
        cpn: float,  # Annualised fixed coupon
        notional: float = ONE_MILLION,
        freq_type: FrequencyTypes = FrequencyTypes.QUARTERLY,
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes | list | tuple = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
        pay_accrued_on_default: bool = True,
    ) -> None:
        """Create a credit linked note from its issue date, maturity date
        and annualised fixed coupon. Coupons accrue from the issue date and
        are paid on the schedule dates with the accrual day count."""

        check_argument_types(self.__init__, locals())

        if issue_dt >= maturity_dt:
            raise FinError("Issue date must precede maturity date.")

        if notional <= 0.0:
            raise FinError("Notional must be positive.")

        self.issue_dt = issue_dt
        self.maturity_dt = maturity_dt
        self.cpn = cpn
        self.notional = notional
        self.freq_type = freq_type
        self.accrual_dc_type = accrual_dc_type
        self.calendar_type = calendar_type
        self.bus_day_adjust_type = bus_day_adjust_type
        self.date_gen_rule_type = date_gen_rule_type
        self.pay_accrued_on_default = pay_accrued_on_default

        self._generate_payments()

    ###########################################################################

    def _generate_payments(self):
        """Generate the coupon payment dates, accrual factors and flows."""

        schedule_dts = Schedule(
            self.issue_dt,
            self.maturity_dt,
            self.freq_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        ).schedule_dts()

        day_count = DayCount(self.accrual_dc_type)

        self.accrual_start_dts = schedule_dts[:-1]
        self.payment_dts = schedule_dts[1:]
        self.accrual_factors = []
        self.flows = []

        for start_dt, end_dt in zip(self.accrual_start_dts, self.payment_dts):
            accrual_factor = day_count.year_frac(start_dt, end_dt, end_dt, self.freq_type)[0]
            self.accrual_factors.append(accrual_factor)
            self.flows.append(accrual_factor * self.cpn * self.notional)

    ###########################################################################

    def value(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> tuple:
        """Valuation of the note on a valuation date given the survival
        curves of the issuer and of the reference entity, their recovery
        rates and the correlation of the Gaussian copula. Cash flows are
        discounted on the discount curve of the issuer curve.

        Returns the dirty value and the clean value, which is the dirty
        value less the accrued interest."""

        _check_recovery_rates(issuer_recovery_rate, ref_recovery_rate)

        legs = self._value_legs(value_dt, issuer_curve, ref_curve, corr)

        dirty_pv = self.notional * (
            self.cpn * legs["cpn_pv01"]
            + legs["principal_pv"]
            + issuer_recovery_rate * legs["issuer_default_pv"]
            + ref_recovery_rate * legs["ref_default_pv"]
        )

        clean_pv = dirty_pv - self.accrued_interest(value_dt)

        return (dirty_pv, clean_pv)

    ###########################################################################

    def _value_legs(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        corr: float,
    ):
        """Present values per unit of notional of the parts of the note.

        cpn_pv01 is the value of a coupon of one, paid until the first
        credit event, with the coupon accrued at that event if the note
        pays it. principal_pv is the value of one paid at maturity if there
        is no credit event. issuer_default_pv and ref_default_pv are the
        values of one paid at the first credit event if it is a default of
        the issuer or of the reference entity."""

        self._check_valuation(value_dt, issuer_curve, ref_curve, corr)

        libor_curve = issuer_curve.libor_curve
        pay_times, start_times, accrual_factors = self._future_payments(value_dt)

        # Between the times of the three curves the hazard rates are flat and
        # the discount factors are smooth, and so are the first-default densities
        t_mat = pay_times[-1]
        curve_times = np.concatenate(
            (issuer_curve._times, ref_curve._times, libor_curve._times)
        )
        curve_times = curve_times[(curve_times > 0.0) & (curve_times < t_mat)]
        times = np.unique(np.concatenate(([0.0], pay_times, curve_times)))

        issuer_qs = self._survival_probs(issuer_curve, times)
        ref_qs = self._survival_probs(ref_curve, times)

        t, issuer_probs, ref_probs, joint_qs = gauss_first_default_dbn(
            times, issuer_qs, ref_qs, corr
        )

        default_dfs = libor_curve.df_t(t)

        issuer_default_pv = np.sum(issuer_probs * default_dfs)
        ref_default_pv = np.sum(ref_probs * default_dfs)

        # Survival of both names to each coupon payment
        joint_qs = joint_qs[np.isin(times, pay_times)]
        pay_dfs = libor_curve.df_t(pay_times)

        cpn_pv01 = np.sum(accrual_factors * pay_dfs * joint_qs)

        if self.pay_accrued_on_default:
            accrued = self._default_accrual_factors(t, pay_times, start_times, accrual_factors)
            cpn_pv01 += np.sum((issuer_probs + ref_probs) * default_dfs * accrued)

        principal_pv = pay_dfs[-1] * joint_qs[-1]

        return {
            "cpn_pv01": cpn_pv01,
            "principal_pv": principal_pv,
            "issuer_default_pv": issuer_default_pv,
            "ref_default_pv": ref_default_pv,
        }

    ###########################################################################

    def _check_valuation(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        corr: float,
    ):
        """Check the valuation date, the curves and the correlation."""

        check_curve_dt(value_dt, issuer_curve.libor_curve, issuer_curve, ref_curve)

        # Times to default are measured from the curve date
        if value_dt != issuer_curve.anchor_dt:
            raise FinError("Valuation date must be the anchor date of the curves.")

        if value_dt < self.issue_dt:
            raise FinError("Valuation date is before the issue date.")

        if value_dt >= self.payment_dts[-1]:
            raise FinError(
                "Note has matured: last payment date is on or before the valuation date."
            )

        if not -1.0 <= corr <= 1.0:
            raise FinError("Correlation must lie in [-1.0, 1.0].")

    ###########################################################################

    def _future_payments(self, value_dt: Date):
        """Payment times, accrual start times and accrual factors of the
        coupons paid after the valuation date. Times are in years from the
        valuation date."""

        pay_times = []
        start_times = []
        accrual_factors = []

        for start_dt, payment_dt, accrual_factor in zip(
            self.accrual_start_dts, self.payment_dts, self.accrual_factors
        ):
            if payment_dt > value_dt:
                pay_times.append((payment_dt - value_dt) / G_DAYS_IN_YEAR)
                start_times.append((start_dt - value_dt) / G_DAYS_IN_YEAR)
                accrual_factors.append(accrual_factor)

        return np.array(pay_times), np.array(start_times), np.array(accrual_factors)

    ###########################################################################

    @staticmethod
    def _survival_probs(curve: CDSCurve, times: np.ndarray):
        """Survival probabilities of a curve with flat forward hazard rates."""

        return interpolate(times, curve._times, curve._qs, InterpTypes.FLAT_FWD_RATES.value)

    ###########################################################################

    @staticmethod
    def _default_accrual_factors(t, pay_times, start_times, accrual_factors):
        """Accrual factors of the coupon that has accrued at the default
        times t. The coupon accrues in a straight line over its period."""

        period = np.minimum(np.searchsorted(pay_times, t), len(pay_times) - 1)
        period_start = start_times[period]
        elapsed = (t - period_start) / (pay_times[period] - period_start)

        return accrual_factors[period] * elapsed

    ###########################################################################

    def value_mc(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
        num_trials: int,
        seed: int,
    ) -> MCResult:
        """Dirty value of the note by Monte Carlo simulation of the default
        times of the issuer and of the reference entity in the Gaussian
        copula. Each trial is used with its antithetic and the standard error
        is estimated from the averages of the pairs.

        If both names default at the same instant, which happens at a
        correlation of one when their curves are equal, the note pays the
        average of the two recovery rates."""

        _check_recovery_rates(issuer_recovery_rate, ref_recovery_rate)

        self._check_valuation(value_dt, issuer_curve, ref_curve, corr)

        if num_trials < 2:
            raise FinError("Number of Monte Carlo trials must be at least 2.")

        if len(issuer_curve._times) == 0 or len(ref_curve._times) == 0:
            raise FinError("Monte Carlo valuation needs calibrated survival curves.")

        corr_matrix = np.array([[1.0, corr], [corr, 1.0]])

        default_times = gauss_default_times(
            [issuer_curve, ref_curve], corr_matrix, num_trials, seed, False, False
        )

        issuer_times, ref_times = default_times
        first_times = np.minimum(issuer_times, ref_times)

        libor_curve = issuer_curve.libor_curve
        pay_times, start_times, accrual_factors = self._future_payments(value_dt)

        # A coupon is paid if it falls before the first default
        cpn_pvs = accrual_factors * libor_curve.df_t(pay_times)
        cum_cpn_pvs = np.concatenate(([0.0], np.cumsum(cpn_pvs)))
        num_paid = np.searchsorted(pay_times, first_times)

        t_mat = pay_times[-1]
        survived = first_times > t_mat

        path_pvs = self.cpn * cum_cpn_pvs[num_paid]
        path_pvs[survived] += libor_curve.df_t(t_mat)

        defaulted = ~survived
        t = first_times[defaulted]

        recovery = np.where(
            issuer_times[defaulted] < ref_times[defaulted],
            issuer_recovery_rate,
            ref_recovery_rate,
        )

        # At a correlation of one equal curves give equal default times
        is_tie = np.isclose(issuer_times[defaulted], ref_times[defaulted], rtol=EQUAL_TOL, atol=0.0)
        recovery[is_tie] = 0.5 * (issuer_recovery_rate + ref_recovery_rate)

        if self.pay_accrued_on_default:
            accrued = self._default_accrual_factors(t, pay_times, start_times, accrual_factors)
            recovery = recovery + self.cpn * accrued

        path_pvs[defaulted] += recovery * libor_curve.df_t(t)

        # Trial i and trial i + num_trials are an antithetic pair
        pair_pvs = 0.5 * (path_pvs[:num_trials] + path_pvs[num_trials:]) * self.notional

        return MCResult(float(np.mean(pair_pvs)), float(std_err(pair_pvs)))

    ###########################################################################

    def accrued_interest(self, value_dt: Date) -> float:
        """Coupon that has accrued from the last coupon date, or the issue
        date, to the valuation date."""

        return self._accrued_factor(value_dt) * self.cpn * self.notional

    ###########################################################################

    def _accrued_factor(self, value_dt: Date):
        """Accrual factor from the start of the coupon period that contains
        the valuation date to the valuation date."""

        for start_dt, payment_dt in zip(self.accrual_start_dts, self.payment_dts):
            if start_dt <= value_dt < payment_dt:
                day_count = DayCount(self.accrual_dc_type)
                return day_count.year_frac(start_dt, value_dt, payment_dt, self.freq_type)[0]

        return 0.0

    ###########################################################################

    def dirty_price(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Dirty price of the note per 100 of notional."""

        v = self.value(
            value_dt, issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr
        )

        return 100.0 * v[DIRTY] / self.notional

    ###########################################################################

    def clean_price(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Clean price of the note per 100 of notional. This is the dirty
        price less the accrued interest."""

        v = self.value(
            value_dt, issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr
        )

        return 100.0 * v[CLEAN] / self.notional

    ###########################################################################

    def par_coupon(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Coupon that would make the clean price of the note equal to 100."""

        _check_recovery_rates(issuer_recovery_rate, ref_recovery_rate)

        legs = self._value_legs(value_dt, issuer_curve, ref_curve, corr)

        # The value is linear in the coupon and so is the accrued interest
        clean_cpn_pv01 = legs["cpn_pv01"] - self._accrued_factor(value_dt)

        if clean_cpn_pv01 <= 0.0:
            raise FinError("Cannot compute par coupon: coupon PV01 is non-positive.")

        par_cpn = (
            1.0
            - legs["principal_pv"]
            - issuer_recovery_rate * legs["issuer_default_pv"]
            - ref_recovery_rate * legs["ref_default_pv"]
        ) / clean_cpn_pv01

        return par_cpn

    ###########################################################################

    def credit_spread(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Par coupon of the note less the par coupon of a note with the same
        schedule that has no credit risk. This is the spread that the note
        pays for the risk of a credit event of the issuer or of the reference
        entity."""

        par_cpn = self.par_coupon(
            value_dt, issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr
        )

        libor_curve = issuer_curve.libor_curve
        pay_times, _, accrual_factors = self._future_payments(value_dt)
        pay_dfs = libor_curve.df_t(pay_times)

        risk_free_cpn_pv01 = np.sum(accrual_factors * pay_dfs)
        risk_free_cpn_pv01 -= self._accrued_factor(value_dt)

        risk_free_par_cpn = (1.0 - pay_dfs[-1]) / risk_free_cpn_pv01

        return par_cpn - risk_free_par_cpn

    ###########################################################################

    def ir_dv01(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Change in the dirty value of the note for a one basis point
        parallel bump of the discount curve. Both survival curves are rebuilt
        from their CDS quotes on the bumped discount curve."""

        market = (issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr)

        bumped_issuer_curve = _bump_curve(issuer_curve, interest_rate_bump=ONE_BP)
        bumped_ref_curve = _bump_curve(ref_curve, interest_rate_bump=ONE_BP)
        bumped_market = (bumped_issuer_curve, bumped_ref_curve) + market[2:]

        return self._value_change(value_dt, market, bumped_market)

    ###########################################################################

    def issuer_cs01(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Change in the dirty value of the note for a one basis point
        increase in the CDS spreads of the issuer curve."""

        market = (issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr)

        bumped_issuer_curve = _bump_curve(issuer_curve, spread_bump=ONE_BP)
        bumped_market = (bumped_issuer_curve,) + market[1:]

        return self._value_change(value_dt, market, bumped_market)

    ###########################################################################

    def ref_cs01(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Change in the dirty value of the note for a one basis point
        increase in the CDS spreads of the reference entity curve."""

        market = (issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr)

        bumped_ref_curve = _bump_curve(ref_curve, spread_bump=ONE_BP)
        bumped_market = (issuer_curve, bumped_ref_curve) + market[2:]

        return self._value_change(value_dt, market, bumped_market)

    ###########################################################################

    def issuer_recovery_dv01(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Change in the dirty value of the note when the issuer recovery
        rate and the recovery rate of the issuer curve both increase by 1%.
        The CDS quotes of the curve and the discount curve are held fixed."""

        if issuer_recovery_rate + ONE_PCT > 1.0:
            raise FinError("Bumped issuer recovery rate cannot exceed 1.0.")

        if issuer_curve.recovery_rate + ONE_PCT >= 1.0:
            raise FinError("Bumped issuer curve recovery rate must be less than 1.0.")

        market = (issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr)

        bumped_issuer_curve = _bump_curve(issuer_curve, recovery_bump=ONE_PCT)
        bumped_market = (
            bumped_issuer_curve,
            ref_curve,
            issuer_recovery_rate + ONE_PCT,
            ref_recovery_rate,
            corr,
        )

        return self._value_change(value_dt, market, bumped_market)

    ###########################################################################

    def ref_recovery_dv01(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Change in the dirty value of the note when the reference recovery
        rate and the recovery rate of the reference entity curve both
        increase by 1%. The CDS quotes of the curve and the discount curve
        are held fixed."""

        if ref_recovery_rate + ONE_PCT > 1.0:
            raise FinError("Bumped reference recovery rate cannot exceed 1.0.")

        if ref_curve.recovery_rate + ONE_PCT >= 1.0:
            raise FinError("Bumped reference curve recovery rate must be less than 1.0.")

        market = (issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate, corr)

        bumped_ref_curve = _bump_curve(ref_curve, recovery_bump=ONE_PCT)
        bumped_market = (
            issuer_curve,
            bumped_ref_curve,
            issuer_recovery_rate,
            ref_recovery_rate + ONE_PCT,
            corr,
        )

        return self._value_change(value_dt, market, bumped_market)

    ###########################################################################

    def corr_sensitivity(
        self,
        value_dt: Date,
        issuer_curve: CDSCurve,
        ref_curve: CDSCurve,
        issuer_recovery_rate: float,
        ref_recovery_rate: float,
        corr: float,
    ) -> float:
        """Derivative of the dirty value of the note with respect to the
        correlation. It is a central difference, which becomes one-sided
        where the bumped correlation would leave the range from -1 to 1."""

        corr_up = min(corr + CORR_BUMP, 1.0)
        corr_down = max(corr - CORR_BUMP, -1.0)

        market = (issuer_curve, ref_curve, issuer_recovery_rate, ref_recovery_rate)

        dv = self._value_change(value_dt, market + (corr_down,), market + (corr_up,))

        return dv / (corr_up - corr_down)

    ###########################################################################

    def _value_change(self, value_dt: Date, market: tuple, bumped_market: tuple):
        """Change in the dirty value of the note when the valuation inputs
        after the valuation date are replaced by bumped ones."""

        v0 = self.value(value_dt, *market)
        v1 = self.value(value_dt, *bumped_market)

        return v1[DIRTY] - v0[DIRTY]

    ###########################################################################

    def __repr__(self):
        """print out details of the note and all of its coupon payments"""
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("ISSUE DATE", self.issue_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("NOTIONAL", self.notional)
        s += label_to_string("COUPON", self.cpn * 100, "%\n")
        s += label_to_string("DAY COUNT", self.accrual_dc_type)
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("CALENDAR", self.calendar_type)
        s += label_to_string("BUS DAY RULE", self.bus_day_adjust_type)
        s += label_to_string("DATE GEN RULE", self.date_gen_rule_type)
        s += label_to_string("ACCRUED ON DEFAULT", self.pay_accrued_on_default)

        header = "PAYMENT_DT, YEAR_FRAC, ACCRUAL_START, PAYMENT"
        value_table = [
            self.payment_dts,
            self.accrual_factors,
            self.accrual_start_dts,
            self.flows,
        ]
        precision = "12.6f"

        s += table_to_string(header, value_table, precision)

        return s

    ###########################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################


def _check_recovery_rates(issuer_recovery_rate: float, ref_recovery_rate: float):
    """Check that the two recovery rates of the note are valid."""

    if not 0.0 <= issuer_recovery_rate <= 1.0:
        raise FinError("Issuer recovery rate must lie in [0.0, 1.0].")

    if not 0.0 <= ref_recovery_rate <= 1.0:
        raise FinError("Reference recovery rate must lie in [0.0, 1.0].")


########################################################################################


def _bump_curve(
    curve: CDSCurve,
    spread_bump: float = 0.0,
    recovery_bump: float = 0.0,
    interest_rate_bump: float = 0.0,
):
    """Rebuild a copy of a survival curve after a bump of its CDS spreads,
    of its recovery rate or of its discount curve."""

    # we create a deep copy to avoid state issues
    bumped_curve = deepcopy(curve)

    for cds in bumped_curve.cds_contracts:
        cds.running_cpn += spread_bump

    bumped_curve.recovery_rate += recovery_bump

    if interest_rate_bump != 0.0:
        bumped_curve.libor_curve = curve.libor_curve.bump_parallel(interest_rate_bump)

    bumped_curve.build_curve()

    return bumped_curve
