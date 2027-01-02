##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################


from copy import copy
from numba import njit
from math import isfinite
from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq

from ...utils.date import Date
from ...market.curves.discount_curve import DiscountCurve
from ...utils.global_types import CDSModelTypes
from ...utils.helpers import times_from_dates
from ...models.cds_midpoint_model import prot_leg_pv_midpoint_numba, rpv01_midpoint_numba
from ...models.cds_isda_model import prot_leg_pv_isda_numba, rpv01_isda_numba
from ...utils.calendar import CalendarTypes
from ...utils.calendar import BusDayAdjustTypes, DateGenRuleTypes
from ...utils.day_count import DayCountTypes
from ...utils.frequency import FrequencyTypes
from ...utils.error import FinError
from ...products.credit.cds import CDS
from ...market.curves.cds_curve import CDSCurve
from ...utils.helpers import check_argument_types
from ...utils.helpers import label_to_string
from ...utils.check_values import check_curve_dt
from ...utils.global_vars import CLEAN, DIRTY, G_DAYS_IN_YEAR

###########################################################################


@njit(cache=True)
def _spread_legs(isda, schedule, discount_times, dfs, times, qs, recovery):

    eff, mat, accrued, pay, fracs, starts, ends, settlement = schedule

    if isda:

        prot = prot_leg_pv_isda_numba(eff, 
                                      mat, 
                                      discount_times, 
                                      dfs, 
                                      times, 
                                      qs, 
                                      recovery)

        pv, _ = rpv01_isda_numba(
            eff,
            accrued,
            pay,
            fracs,
            discount_times,
            dfs,
            times,
            qs,
            starts,
            ends,
            settlement,
            True,
        )
    else:
        prot = prot_leg_pv_midpoint_numba(eff, 
                                          mat, 
                                          discount_times, 
                                          dfs, 
                                          times, 
                                          qs, 
                                          recovery)

        pv, _ = rpv01_midpoint_numba(
            eff,
            accrued,
            pay,
            fracs,
            discount_times,
            dfs,
            times,
            qs,
            starts,
            ends,
            settlement,
            True,
        )
    return prot, pv[CLEAN]


###############################################################################

@njit(cache=True)
def _solve_spread_node(
    isda,
    schedule,
    discount_times,
    dfs,
    times,
    qs,
    recovery,
    coupon,
):
    """Determine the survival probability at the final curve
    node using the secant method.

    The survival probability is adjusted until the clean
    present value of the CDS is zero. All earlier survival
    probabilities are held fixed.

    The survival probability array is updated in place.
    Returns True if the algorithm converges.
    """

    max_iterations = 24
    tolerance = 1.0e-12
    initial_bump = 1.0e-4

    # Use the existing survival probability as the initial guess.

    q = qs[-1]

    previous_q = 0.0
    previous_error = 0.0

    for iteration in range(max_iterations):

        qs[-1] = q

        # Calculate the protection leg and risky PV01.

        prot_pv, rpv01 = _spread_legs(
            isda,
            schedule,
            discount_times,
            dfs,
            times,
            qs,
            recovery,
        )

        # The clean CDS value must be zero at the par spread.

        error = prot_pv - coupon * rpv01

        if abs(error) < tolerance:
            return True

        # Generate a second starting point for the secant method.

        if iteration == 0:

            next_q = q * (1.0 - initial_bump)

        else:

            # Calculate the secant approximation to the derivative.

            error_change = error - previous_error
            q_change = q - previous_q

            if error_change == 0.0:
                return False

            # Update the survival probability.

            next_q = q - error * q_change / error_change

        # Reject invalid trial survival probabilities.

        if not (0.0 < next_q < 1.0001):
            return False

        previous_q = q
        previous_error = error

        q = next_q

    return False

###############################################################################
###############################################################################

class CDSPortfolio:
    """This class manages the calculations associated with an equally weighted
    portfolio of CDS contracts with the same maturity date."""

    def __init__(
        self,
        freq_type: FrequencyTypes = FrequencyTypes.QUARTERLY,
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
    ) -> None:
        """Create an equally weighted CDS index portfolio. Note that all of the inputs
        have a default value which reflects the CDS market standard."""

        check_argument_types(self.__init__, locals())

        self.accrual_dc_type = accrual_dc_type
        self.date_gen_rule_type = date_gen_rule_type
        self.calendar_type = calendar_type
        self.freq_type = freq_type
        self.bus_day_adjust_type = bus_day_adjust_type

    ####################################################################################

    def _validate_issuer_curves(
        self, value_dt: Date, issuer_curves: list[CDSCurve]
    ) -> None:
        """Validate the portfolio of issuer credit curves."""

        if len(issuer_curves) == 0:
            raise FinError("At least one issuer curve is required")

        check_curve_dt(value_dt, *issuer_curves)

    ####################################################################################

    def _cds(self, step_in_dt: Date, maturity_dt: Date):
        """Create a CDS with the conventions of this portfolio."""
        return CDS(
            step_in_dt,
            maturity_dt,
            0.0,
            1.0,
            True,
            self.freq_type,
            self.accrual_dc_type,
            self.calendar_type,
            self.bus_day_adjust_type,
            self.date_gen_rule_type,
        )

    ####################################################################################

    def intrinsic_rpv01(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ):
        """Calculation of the risky PV01 of the CDS portfolio by taking the
        average of the risky PV01s of each contract."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        num_credits = len(issuer_curves)

        cds_contract = self._cds(step_in_dt, maturity_dt)

        intrinsic_rpv01 = 0.0

        for m in range(0, num_credits):

            ret_value = cds_contract.rpv01(value_dt, issuer_curves[m])
            clean_rpv01 = ret_value[CLEAN]
            intrinsic_rpv01 += clean_rpv01

        intrinsic_rpv01 /= num_credits
        return intrinsic_rpv01

    ####################################################################################

    def intrinsic_prot_leg_pv(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ):
        """Calculation of intrinsic protection leg value of the CDS portfolio
        by taking the average sum the protection legs of each contract."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        num_credits = len(issuer_curves)

        intrinsic_prot_pv = 0.0

        # All contracts have same flows so only need one object
        cds_contract = self._cds(step_in_dt, maturity_dt)

        for m in range(0, num_credits):

            prot_pv = cds_contract.prot_leg_pv(value_dt, 
                                               issuer_curves[m], 
                                               issuer_curves[m].recovery_rate)

            intrinsic_prot_pv += prot_pv

        intrinsic_prot_pv /= num_credits
        return intrinsic_prot_pv

    ####################################################################################

    def intrinsic_value(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
        index_coupon: float,
    ):
        """Average dirty and clean buyer PVs per unit of outstanding notional."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        contract = self._cds(step_in_dt, maturity_dt)
        num_issuers = len(issuer_curves)

        dirty_pv = 0.0
        clean_pv = 0.0

        for curve in issuer_curves:

            protection = contract.prot_leg_pv(value_dt, curve, curve.recovery_rate)
            annuity = contract.rpv01(value_dt, curve)

            dirty_pv += protection - index_coupon * annuity[DIRTY]
            clean_pv += protection - index_coupon * annuity[CLEAN]

        dirty_pv /= num_issuers
        clean_pv /= num_issuers

        return dirty_pv, clean_pv

    ###########################################################################

    def intrinsic_upfront(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
        index_coupon: float,
    ) -> float:
        """Calculate the intrinsic clean upfront payment
        from the perspective of the protection buyer.
        """

        values = self.intrinsic_value(
            value_dt, step_in_dt, maturity_dt, issuer_curves, index_coupon
        )

        upfront = values[CLEAN]

        return upfront

    ###########################################################################

    def intrinsic_spread(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ) -> float:
        """
        This is the common contractual coupon which makes
        the intrinsic value of the CDS portfolio equal to
        zero. It is the risky-PV01-weighted average of the
        constituent par CDS spreads.
        """

        self._validate_issuer_curves(value_dt, issuer_curves)

        prot_pv = self.intrinsic_prot_leg_pv(value_dt, 
                                             step_in_dt, 
                                             maturity_dt, 
                                             issuer_curves)

        rpv01 = self.intrinsic_rpv01(value_dt, 
                                     step_in_dt, 
                                     maturity_dt, 
                                     issuer_curves)

        if rpv01 <= 0.0:
            raise FinError("Portfolio risky PV01 must be positive")

        return prot_pv / rpv01

    ####################################################################################

    def intrinsic_implied_spread(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
        index_coupon: float,
        index_recovery_rate: float = 0.40,
        discount_curve: DiscountCurve | None = None,
        cds_model: CDSModelTypes | None = None,
    ) -> float:
        """Calculate the flat spread reproducing the intrinsic clean upfront.

        Use a common discount curve and pricing model across all issuers.
        Coupon, recovery rate and returned spread are in decimal units.
        """

        self._validate_issuer_curves(value_dt, issuer_curves)

        if maturity_dt <= value_dt:
            raise FinError("Maturity date must be after valuation date.")

        if not isfinite(index_coupon) or index_coupon < 0.0:
            raise FinError("Index coupon must be non-negative and finite.")

        if not 0.0 <= index_recovery_rate < 1.0:
            raise FinError("Index recovery rate must be in [0, 1).")

        intrinsic_upfront = self.intrinsic_upfront(
            value_dt, step_in_dt, maturity_dt, issuer_curves, index_coupon
        )

        if discount_curve is None:
            discount_curve = issuer_curves[0].libor_curve

        if cds_model is None:
            cds_model = issuer_curves[0].cds_model

        implied_spread = self.spread_from_upfront(
            value_dt, step_in_dt, maturity_dt, discount_curve, index_coupon,
            intrinsic_upfront, index_recovery_rate, cds_model
        )

        return implied_spread

    ###########################################################################

    def spread_from_upfront(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        discount_curve: DiscountCurve,
        index_coupon: float,
        intrinsic_upfront: float,
        index_recovery_rate: float,
        cds_model: CDSModelTypes,
    ):
        """Invert the buyer's valuation-date clean PV per unit of notional."""

        cds_contract = self._cds(step_in_dt, maturity_dt)

        index_curve = CDSCurve(
            value_dt, [], discount_curve, index_recovery_rate, cds_model=cds_model
        )

        t_mat = times_from_dates(value_dt, maturity_dt, index_curve.dc_type)

        times = np.array([0.0, t_mat])
        survival_probs = np.array([1.0, 1.0])

        index_curve.set_times(times)
        index_curve.set_qs(survival_probs)

        # Match the protection buyer's clean PV per unit of notional.

        def objective(q):

            index_curve.set_last_q(q)

            prot_pv = cds_contract.prot_leg_pv(
                value_dt, index_curve, index_recovery_rate
            )

            rpv01 = cds_contract.rpv01(value_dt, index_curve)
            clean_rpv01 = rpv01[CLEAN]

            index_upfront = prot_pv - index_coupon * clean_rpv01
            error = index_upfront - intrinsic_upfront

            return error

        # A lower bound above zero avoids taking the logarithm of zero.

        q_lower = 1.0e-14
        q_upper = 1.0

        error_lower = objective(q_lower)
        error_upper = objective(q_upper)

        if abs(error_upper) < 1.0e-13:
            implied_spread = 0.0

            return implied_spread

        if error_lower * error_upper > 0.0:
            raise FinError("Cannot bracket the index survival probability.")

        q = brentq(objective, q_lower, q_upper, xtol=1.0e-16)

        # Quote the calibrated curve using its par spread.

        index_curve.set_last_q(q)

        implied_spread = cds_contract.par_spread(
            value_dt, index_curve, index_recovery_rate
        )

        return implied_spread

    ####################################################################################

    def average_spread(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ):
        """Calculates the average par CDS spd of the CDS portfolio."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        num_credits = len(issuer_curves)

        cds_contract = self._cds(step_in_dt, maturity_dt)

        average_spd = 0.0

        for m in range(0, num_credits):

            spd = cds_contract.par_spread(value_dt, 
                                          issuer_curves[m], 
                                          issuer_curves[m].recovery_rate)

            average_spd += spd

        average_spd /= num_credits
        return average_spd

    ####################################################################################

    def total_spread(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ):
        """Calculates the total CDS spd of the CDS portfolio by summing
        over all of the issuers and adding the spd with no weights."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        num_credits = len(issuer_curves)

        cds_contract = self._cds(step_in_dt, maturity_dt)

        total_spd = 0.0

        for m in range(0, num_credits):

            spd = cds_contract.par_spread(value_dt, 
                                          issuer_curves[m], 
                                          issuer_curves[m].recovery_rate)

            total_spd += spd

        return total_spd

    ####################################################################################

    def min_spread(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ):
        """Calculates the minimum par CDS spd across all of the issuers in
        the CDS portfolio."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        num_credits = len(issuer_curves)

        if num_credits < 1:
            raise FinError(
                "Number of credits in index must be > 1 and not" + str(num_credits)
            )

        cds_contract = self._cds(step_in_dt, maturity_dt)

        min_spd = cds_contract.par_spread(
            value_dt, issuer_curves[0], issuer_curves[0].recovery_rate
        )

        for m in range(1, num_credits):

            spd = cds_contract.par_spread(value_dt, 
                                          issuer_curves[m], 
                                          issuer_curves[m].recovery_rate)

            if spd < min_spd:
                min_spd = spd

        return min_spd

    ####################################################################################

    def max_spread(
        self,
        value_dt: Date,
        step_in_dt: Date,
        maturity_dt: Date,
        issuer_curves: list[CDSCurve],
    ):
        """Calculates the maximum par CDS spd across all of the issuers in
        the CDS portfolio."""

        self._validate_issuer_curves(value_dt, issuer_curves)

        num_credits = len(issuer_curves)

        if num_credits < 1:
            raise FinError(
                "Number of credits in index must be > 1 and not " + str(num_credits)
            )

        cds_contract = self._cds(step_in_dt, maturity_dt)

        max_spd = cds_contract.par_spread(
            value_dt, issuer_curves[0], issuer_curves[0].recovery_rate
        )

        for m in range(1, num_credits):
            spd = cds_contract.par_spread(
                value_dt, issuer_curves[m], issuer_curves[m].recovery_rate
            )
            if spd > max_spd:
                max_spd = spd

        return max_spd

    ####################################################################################

    def spread_adjust_intrinsic(
        self,
        value_dt: Date,
        issuer_curves: list[CDSCurve],
        index_cpns: Sequence[float],
        index_upfronts: Sequence[float],
        index_maturity_dts: Sequence[Date],
        tolerance=1e-7,
        return_multipliers: bool = False,
    ):
        """Fit a common par-spread multiplier at each index maturity.

        Reprice the original issuer curves on the union of their own and
        the index dates. Interpolate multipliers linearly in calendar time,
        holding the nearest multiplier constant outside the quoted range.
        Upfronts are clean PVs per unit notional, positive for a buyer payment.
        Return new issuer curves and optionally the index-date multipliers.
        """

        self._validate_issuer_curves(value_dt, issuer_curves)

        if not 0.0 < tolerance <= 1e-3:
            raise FinError(
                "Calibration tolerance must be positive and no "
                "greater than 1e-3. Check that you have removed "
                "the obsolete index_recovery_rate argument."
            )

        dates = list(index_maturity_dts)
        num_dates = len(dates)
        coupons = np.asarray(index_cpns, dtype=float)
        upfronts = np.asarray(index_upfronts, dtype=float)
        if (
            num_dates == 0
            or coupons.shape != (num_dates,)
            or upfronts.shape != (num_dates,)
        ):
            raise FinError("Require one coupon and upfront per index maturity")
        if not np.isfinite(coupons).all() or not np.isfinite(upfronts).all():
            raise FinError("Nonfinite index quote")
        # Store each index maturity as a day offset from the valuation date.
        index_days = np.zeros(num_dates, dtype=np.int64)
        previous_dt = value_dt

        for j in range(num_dates):
            dt = dates[j]
            if dt <= previous_dt:
                raise FinError("Require increasing future index maturities")
            index_days[j] = dt - value_dt
            previous_dt = dt

        # Cache only within this valuation. Coupons change but dates do not.
        prepared = {}
        curves = []
        grids = []

        for issuer in issuer_curves:
            model = issuer.cds_model

            if model not in (CDSModelTypes.MIDPOINT, CDSModelTypes.ISDA):
                raise FinError("Unsupported CDS model")

            isda = model == CDSModelTypes.ISDA
            discount_curve = issuer.libor_curve
            recovery = issuer.recovery_rate

            # Keep each issuer maturity and add any missing index dates.
            nodes = {}
            for contract in issuer.cds_contracts:
                dt = contract.maturity_dt
                if dt > value_dt:
                    offset = dt - value_dt
                    nodes[offset] = dt

            for j in range(num_dates):
                nodes[index_days[j]] = dates[j]

            offsets = np.array(sorted(nodes))
            contracts = []
            schedules = []
            spreads = []
            times = [0.0]

            # Calculate each original par spread once, before calibration.
            for offset in offsets:
                dt = nodes[offset]
                key = (offset, model, id(discount_curve))
                if key not in prepared:
                    cds = self._cds(value_dt, dt)
                    (
                        _,
                        _,
                        _,
                        accrued,
                        payments,
                        payment_times,
                        start_times,
                        end_times,
                        year_fracs,
                    ) = cds._prepare_rpv01(value_dt)
                    settlement = discount_curve.df(cds.get_settle_dt(value_dt, None))

                    if not payments or not isfinite(settlement) or settlement <= 0:
                        raise FinError(f"Invalid CDS schedule or discount factor at {dt}")

                    t_eff = (cds._get_eff_dt(value_dt, model) - value_dt) / G_DAYS_IN_YEAR

                    schedule = (
                        t_eff,
                        offset / G_DAYS_IN_YEAR,
                        accrued,
                        payment_times,
                        year_fracs,
                        start_times,
                        end_times,
                        settlement,
                    )
                    prepared[key] = cds, schedule
 
                cds, schedule = prepared[key]
                
                contracts.append(copy(cds))
                schedules.append(schedule)
                times.append(times_from_dates(value_dt, dt, issuer.dc_type))
                
                prot_pv, rpv01 = _spread_legs(
                    isda,
                    schedule,
                    discount_curve._times,
                    discount_curve._dfs,
                    issuer._times,
                    issuer._qs,
                    recovery,
                )

                if rpv01 <= 0:
                    raise FinError("Nonpositive constituent annuity")

                spreads.append(prot_pv / rpv01)

            curve = CDSCurve(
                value_dt,
                [],
                discount_curve,
                recovery,
                dc_type=issuer.dc_type,
                interp_method=issuer.interp_method,
                cds_model=model,
            )

            curve.cds_contracts = contracts
            curve.set_times(np.array(times))
            curve.set_qs(np.interp(times, issuer._times, issuer._qs))
            index_nodes = np.searchsorted(offsets, index_days)
            curves.append(curve)
            grids.append((offsets, schedules, np.asarray(spreads), index_nodes, isda))

        num_credits = len(curves)

        def evaluate(factors):
            protection = np.zeros(num_dates)
            annuity = np.zeros(num_dates)
            for i_credit in range(num_credits):
                curve = curves[i_credit]
                offsets, schedules, spreads, index_nodes, isda = grids[i_credit]
                discount_curve = curve.libor_curve

                # Interpolate the multipliers onto this issuer's maturity grid.
                node_factors = np.interp(offsets, index_days, factors)
                adjusted_spreads = spreads * node_factors

                for k in range(len(curve.cds_contracts)):
                    contract = curve.cds_contracts[k]
                    contract.running_cpn = float(adjusted_spreads[k])
                    contract.flows = []
                    for accrual in contract.accrual_factors:
                        flow = contract.notional * adjusted_spreads[k] * accrual
                        contract.flows.append(flow)

                # Bootstrap each successive survival probability.
                for k in range(len(schedules)):
                    schedule = schedules[k]
                    # Only the prefix is visible to the bootstrap at this node.
                    converged = _solve_spread_node(
                        isda,
                        schedule,
                        discount_curve._times,
                        discount_curve._dfs,
                        curve._times[: k + 2],
                        curve._qs[: k + 2],
                        curve.recovery_rate,
                        adjusted_spreads[k],
                    )
                    if not converged:
                        curve.build_curve()
                        break

                # Reprice each index maturity on the completed issuer curve.
                for j in range(num_dates):
                    k = index_nodes[j]
                    prot_pv, rpv01 = _spread_legs(
                        isda,
                        schedules[k],
                        discount_curve._times,
                        discount_curve._dfs,
                        curve._times,
                        curve._qs,
                        curve.recovery_rate,
                    )
                    protection[j] += prot_pv
                    annuity[j] += rpv01
            protection /= len(curves)
            annuity /= len(curves)
            premium = coupons * annuity
            residual = protection - premium - upfronts
            scale = np.maximum(1e-12, np.maximum(abs(protection), abs(premium)))
            if not np.isfinite(residual).all():
                raise FinError("Nonfinite spread calibration residual")
            return residual, scale, protection

        # Update all maturities together so a rolled payment or an extra
        # issuer node cannot invalidate a previously accepted maturity.
        factors = np.ones(num_dates)
        old_factors = np.ones(num_dates)
        old_residual = np.zeros(num_dates)
        for iteration in range(100):
            residual, scale, protection = evaluate(factors)
            done = abs(residual) <= tolerance * scale
            if done.all():
                for curve in curves:
                    if (
                        not np.isfinite(curve._qs).all()
                        or np.any(curve._qs <= 0)
                        or np.any(np.diff(curve._qs) > 1e-10)
                    ):
                        raise FinError("Spread fit implies invalid survival probabilities")
                for j in range(num_dates):
                    dt = dates[j]
                    pv = self.intrinsic_upfront(value_dt, value_dt, dt, curves, coupons[j])
                    if not isfinite(pv) or abs(pv - upfronts[j]) > tolerance * scale[j]:
                        raise FinError(f"Final spread repricing failed at {dt}")
                if return_multipliers:
                    return curves, factors
                return curves

            # Update each spread multiplier separately. Keep the previous
            # trial so that the second and later iterations can use a secant.
            for j in range(num_dates):
                if not done[j]:
                    step = -residual[j] * factors[j] / max(protection[j], 1e-14)
                    change = residual[j] - old_residual[j]

                    if iteration > 0 and change != 0.0:
                        secant = -residual[j] * (factors[j] - old_factors[j]) / change
                        if secant * step > 0.0 and abs(secant) <= 2.0 * abs(step):
                            step = secant

                    # Keep the new multiplier between 25% and 200% of the old one.
                    step = max(step, -0.75 * factors[j])
                    step = min(step, factors[j])
                else:
                    step = 0.0

                old_factors[j] = factors[j]
                old_residual[j] = residual[j]
                factors[j] += step

        j = int(np.argmax(abs(residual) / scale))
        raise FinError(f"Spread calibration failed at {dates[j]}, PV error={residual[j]}")

    ####################################################################################

    def hazard_rate_adjust_intrinsic(
        self,
        value_dt: Date,
        issuer_curves: list[CDSCurve],
        index_cpns: Sequence[float],
        index_upfronts: Sequence[float],
        index_maturity_dts: Sequence[Date],
        tolerance=1e-7,
        max_iterations=500,
        return_multipliers: bool = False,
    ):
        """Fit one nonnegative forward hazard multiplier per index interval.

        Insert missing index dates using flat forward hazards. A multiplier
        scales every issuer's original integrated hazard over the interval.
        Later forward hazards are preserved. The returned curves contain
        survival probabilities, without recalibrated single-name contracts.
        """

        if not 0.0 < tolerance <= 1e-3:
            raise FinError(
                "Calibration tolerance must be positive and no "
                "greater than 1e-3. Check that you have removed "
                "the obsolete index_recovery_rate argument."
            )

        if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
            raise FinError("Maximum iterations must be a positive integer.")

        num_credits = len(issuer_curves)
        num_dates = len(index_maturity_dts)

        multipliers = np.ones(num_dates)

        if num_credits == 0 or num_dates == 0:
            raise FinError("Issuer curves and index maturities are required")

        if len(index_cpns) != num_dates or len(index_upfronts) != num_dates:
            raise FinError("Require one coupon and upfront per maturity")

        check_curve_dt(value_dt, *issuer_curves)

        # Locate the index dates. Additional issuer nodes between index dates
        # are permitted. Store the original probabilities for every trial.

        index_contracts = []
        node_numbers = []
        original_qs = []
        adjusted_curves = []
        previous_dt = value_dt

        for j in range(num_dates):
            dt = index_maturity_dts[j]

            if dt <= previous_dt:
                raise FinError("Require increasing future index maturities")

            if not isfinite(index_cpns[j]) or not isfinite(index_upfronts[j]):
                raise FinError("Nonfinite index quote")

            index_contracts.append(self._cds(value_dt, dt))
            previous_dt = dt

        for issuer in issuer_curves:

            times = np.array(issuer._times, dtype=float)
            qs = np.array(issuer._qs, dtype=float)

            if len(times) != len(qs) or len(qs) < 2:
                raise FinError("Invalid issuer curve dimensions")

            if times[0] != 0.0 or qs[0] != 1.0:
                raise FinError("Require unit survival at time zero")

            for k in range(1, len(times)):
                if not isfinite(times[k]) or times[k] <= times[k - 1]:
                    raise FinError("Invalid issuer times")
                if not 0.0 < qs[k] <= qs[k - 1]:
                    raise FinError("Require positive nonincreasing survival")

            nodes = [0]
            k = 1

            for dt in index_maturity_dts:
                t = times_from_dates(value_dt, dt, issuer.dc_type)

                while k < len(times) and times[k] < t - 1.0e-10:
                    k += 1

                # Split the original interval without changing its hazard.
                # Beyond the last node continue the last forward hazard.
                if k == len(times) or abs(times[k] - t) > 1.0e-10:

                    right = min(k, len(times) - 1)
                    left = right - 1
                    weight = (t - times[left]) / (times[right] - times[left])
                    conditional_q = qs[right] / qs[left]
                    q = qs[left] * pow(conditional_q, weight)

                    if q <= 0.0:
                        raise FinError(f"Survival underflow at {dt}")

                    times = np.insert(times, k, t)
                    qs = np.insert(qs, k, q)

                nodes.append(k)
                k += 1

            curve = CDSCurve(
                value_dt,
                [],
                issuer.libor_curve,
                issuer.recovery_rate,
                dc_type=issuer.dc_type,
                interp_method=issuer.interp_method,
                cds_model=issuer.cds_model,
            )

            curve.set_times(times)
            curve.set_qs(qs.copy())

            original_qs.append(qs)
            node_numbers.append(nodes)
            adjusted_curves.append(curve)

        #######################################################################
        # Price the index using the original clean premium convention.
        #######################################################################

        # The index contracts have unit notional. For a common discount
        # curve and model, the numerical schedule is shared by all issuers.
        # Use the standard CDS methods for mixed portfolios and final checks.

        discount_curve = adjusted_curves[0].libor_curve
        model = adjusted_curves[0].cds_model
        common_inputs = True

        for curve in adjusted_curves:
            if curve.libor_curve is not discount_curve or curve.cds_model != model:
                common_inputs = False

        if model == CDSModelTypes.MIDPOINT:
            protection = prot_leg_pv_midpoint_numba
            premium_leg = rpv01_midpoint_numba
        elif model == CDSModelTypes.ISDA:
            protection = prot_leg_pv_isda_numba
            premium_leg = rpv01_isda_numba
        else:
            common_inputs = False

        def relative_error(j, use_kernel=False):

            cds = index_contracts[j]
            sum_prot = 0.0
            sum_rpv01 = 0.0

            if use_kernel:

                for curve in adjusted_curves:

                    sum_prot += (
                        protection(
                            t_eff,
                            t_mat,
                            discount_times,
                            dfs,
                            curve._times,
                            curve._qs,
                            curve.recovery_rate,
                        )
                        * cds.notional
                    )

                    rpv01, _ = premium_leg(
                        t_eff,
                        accrued,
                        payment_times,
                        year_fracs,
                        discount_times,
                        dfs,
                        curve._times,
                        curve._qs,
                        start_times,
                        end_times,
                        settlement_df,
                        True,
                    )

                    sum_rpv01 += rpv01[CLEAN]

            else:

                for curve in adjusted_curves:

                    sum_prot += cds.prot_leg_pv(value_dt, curve, curve.recovery_rate)

                    sum_rpv01 += cds.rpv01(value_dt, curve)[CLEAN]

            prot = sum_prot / num_credits
            premium = index_cpns[j] * sum_rpv01 / num_credits
            target = premium + index_upfronts[j]

            if not isfinite(prot) or not isfinite(target):
                raise FinError("Nonfinite index PV")

            scale = max(abs(prot), abs(target), abs(premium), 1.0e-12)
            return (prot - target) / scale

        #######################################################################
        # Each trial starts from the same conditional survival probabilities.
        # For a flat forward hazard, Q(t | s) = exp(-h * (t - s)).
        #######################################################################

        def trial_error(multiplier, j):

            for i in range(num_credits):

                curve = adjusted_curves[i]
                qs = original_qs[i]
                start = node_numbers[i][j]
                end = node_numbers[i][j + 1]
                anchor = curve._qs[start]

                for k in range(start + 1, end + 1):
                    conditional_q = qs[k] / qs[start]
                    q = anchor * pow(conditional_q, multiplier)

                    if q <= 0.0:
                        raise FinError("Survival underflow during hazard adjustment")

                    curve.set_q(k, q)

                # Shift the entire remaining curve by the same proportion.
                for k in range(end + 1, len(qs)):
                    q = curve._qs[end] * (qs[k] / qs[end])
                    if q <= 0.0:
                        raise FinError("Survival underflow beyond index maturity")
                    curve.set_q(k, q)

            error = relative_error(j, use_kernel)

            if abs(error) <= tolerance:
                return 0.0

            return error

        #######################################################################
        # Start at the original hazards. Bracket the solution above or below
        # one. Brent's method avoids slow proportional updates at long tenors.
        #######################################################################

        for j in range(num_dates):

            dt = index_maturity_dts[j]
            # Match CDS.rpv01 and CDS.prot_leg_pv exactly. Only survival
            # probabilities change as the hazard multiplier varies.

            use_kernel = common_inputs

            if common_inputs:

                cds = index_contracts[j]
                settle_dt = cds.get_settle_dt(value_dt, None)
                settlement_df = discount_curve.df(settle_dt)

                if not isfinite(settlement_df) or settlement_df <= 0.0:
                    raise FinError("Invalid settlement discount factor")

                effective_dt = cds._get_eff_dt(value_dt, model)
                t_eff = (effective_dt - value_dt) / G_DAYS_IN_YEAR
                t_mat = (dt - value_dt) / G_DAYS_IN_YEAR
                discount_times = discount_curve._times
                dfs = discount_curve._dfs

                (
                    _,
                    _,
                    _,
                    accrued,
                    payment_dts,
                    payment_times,
                    start_times,
                    end_times,
                    year_fracs,
                ) = cds._prepare_rpv01(value_dt)

                if len(payment_dts) == 0:
                    use_kernel = False

            # Brent may revisit a bracket endpoint. Reuse its pricing error.
            values = {}

            def objective(x):
                if x not in values:
                    values[x] = trial_error(x, j)
                return values[x]

            error = objective(1.0)

            if error == 0.0:
                continue

            if error > 0.0:
                lower = 0.0
                upper = 1.0
            else:
                lower = 1.0
                upper = 2.0

                for attempt in range(max_iterations):
                    upper_error = objective(upper)
                    if upper_error >= 0.0:
                        break
                    lower = upper
                    upper *= 2.0
                else:
                    raise FinError(f"Cannot bracket hazard multiplier at {dt}")

                if upper_error == 0.0:
                    multipliers[j] = upper
                    continue

            try:
                root = brentq(objective, lower, upper, xtol=1.0e-12, maxiter=max_iterations)
            except (ValueError, RuntimeError) as exc:
                raise FinError(f"Cannot fit nonnegative hazard multiplier at {dt}") from exc

            multipliers[j] = root

            # A cached root may differ from the most recently priced trial.
            # Apply it explicitly before moving to the next interval.
            error = trial_error(root, j)
            if abs(error) > tolerance:
                raise FinError(f"Hazard adjustment failed at {dt}")

        # A rolled payment may depend on the next interval. Check the full
        # set again after the last interval has been calibrated.

        for j in range(num_dates):
            residual = relative_error(j)
            if abs(residual) > tolerance:
                dt = index_maturity_dts[j]
                raise FinError(f"Final index repricing failed at {dt}, error={residual}")

        if return_multipliers:
            return adjusted_curves, multipliers
        else:
            return adjusted_curves

    ####################################################################################

    def __repr__(self):

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("FREQUENCY", self.freq_type)
        s += label_to_string("DAY COUNT", self.accrual_dc_type)
        s += label_to_string("CALENDAR", self.calendar_type)
        s += label_to_string("BUS DAY RULE", self.bus_day_adjust_type)
        s += label_to_string("DATE GEN RULE", self.date_gen_rule_type)
        return s

    ####################################################################################

    def _print(self):
        """Simple print function for backward compatibility."""
        print(self)


########################################################################################
