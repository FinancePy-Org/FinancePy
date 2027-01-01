##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from math import isfinite

import numpy as np
from scipy.optimize import brentq

from ...market.curves.cds_curve import CDSCurve
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.global_types import CDSModelTypes
from ...utils.global_vars import CLEAN, DIRTY, ONE_MILLION
from ...market.curves.discount_curve import DiscountCurve
from ...utils.helpers import check_argument_types, label_to_string, times_from_dates
from .cds import CDS


class CDSIndex:
    """One position in a standard equally weighted CDS index.

    Use the original notional and current outstanding fraction. Pass only
    surviving names for intrinsic valuation. Previously triggered defaults
    and outstanding auction settlements are accounted for separately.
    All valuations exclude any original trade upfront. Use a new instance
    when the factor changes. Standard FinancePy CDS conventions apply.
    """

    ###########################################################################

    def __init__(
        self,
        step_in_dt: Date,
        maturity_dt: Date,
        running_cpn: float,
        notional: float = ONE_MILLION,
        long_protect: bool = True,
        index_factor: float = 1.0,
        index_recovery_rate: float = 0.40,
        cds_model: CDSModelTypes = CDSModelTypes.ISDA,
    ) -> None:
        """Create an index trade using the original notional and current factor."""

        check_argument_types(self.__init__, locals())

        if maturity_dt <= step_in_dt:
            raise FinError("Maturity must follow step-in.")

        if not isfinite(notional) or notional <= 0.0:
            raise FinError("Notional must be positive and finite.")

        if not isfinite(running_cpn) or running_cpn < 0.0:
            raise FinError("Coupon must be nonnegative and finite.")

        if not 0.0 < index_factor <= 1.0:
            raise FinError("Index factor must be in (0, 1].")

        if not 0.0 <= index_recovery_rate < 1.0:
            raise FinError("Recovery must be in [0, 1).")

        self.step_in_dt = step_in_dt
        self.maturity_dt = maturity_dt
        self.running_cpn = float(running_cpn)
        self.notional = float(notional)
        self.long_protect = long_protect
        self.index_factor = index_factor
        self.index_recovery_rate = float(index_recovery_rate)
        self.cds_model = cds_model

    ###########################################################################

    @property
    def outstanding_notional(self):
        """Current notional after credit events."""

        outstanding_notional = self.notional * self.index_factor

        return outstanding_notional

    ###########################################################################

    def _equivalent_cds(self):
        """Create the equivalent CDS using today's outstanding notional.

        Always price the protection buyer first. Only the position PV and
        its sensitivities change sign when the trade direction changes.
        """

        cds = CDS(
            self.step_in_dt,
            self.maturity_dt,
            self.running_cpn,
            self.outstanding_notional,
            True,
        )

        return cds

    ###########################################################################

    def _check_date(self, value_dt: Date):
        if value_dt >= self.maturity_dt:
            raise FinError("Valuation must precede maturity.")

    ###########################################################################

    def index_curve(
        self, value_dt: Date, discount_curve: DiscountCurve, quoted_spread: float
    ):
        """Bootstrap a single flat hazard from the quoted spread."""

        self._check_date(value_dt)

        if not isfinite(quoted_spread) or quoted_spread < 0.0:
            raise FinError("Spread must be nonnegative and finite.")

        # A single par CDS fixes the flat hazard rate to index maturity.

        benchmark = CDS(self.step_in_dt, self.maturity_dt, float(quoted_spread))

        index_curve = CDSCurve(
            value_dt,
            [benchmark],
            discount_curve,
            self.index_recovery_rate,
            cds_model=self.cds_model,
        )

        return index_curve

    ###########################################################################

    def value(
        self, value_dt: Date, discount_curve: DiscountCurve, quoted_spread: float
    ):
        """Signed (dirty PV, clean PV) in currency at the valuation date."""

        curve = self.index_curve(value_dt, discount_curve, quoted_spread)
        cds = self._equivalent_cds()

        dirty_pv, clean_pv = cds.value(value_dt, curve, self.index_recovery_rate)

        if not self.long_protect:
            dirty_pv = -dirty_pv
            clean_pv = -clean_pv

        return dirty_pv, clean_pv

    ###########################################################################

    def upfront(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        quoted_spread: float,
        settle_dt: Date | None = None,
    ):
        """Clean fraction of outstanding notional paid by the buyer at settlement."""

        curve = self.index_curve(value_dt, discount_curve, quoted_spread)
        cds = self._equivalent_cds()

        upfront = cds.upfront(value_dt, curve, self.index_recovery_rate, settle_dt)

        return upfront

    ###########################################################################

    def clean_price(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        quoted_spread: float,
        settle_dt: Date | None = None,
    ):
        """Bond-style quote per 100, independent of position direction."""

        upfront = self.upfront(value_dt, discount_curve, quoted_spread, settle_dt)

        price = 100.0 * (1.0 - upfront)

        return price

    ###########################################################################

    def _spread_from_pv(
        self, value_dt: Date, discount_curve: DiscountCurve, target: float
    ):
        """Invert buyer clean currency PV by solving for terminal survival."""

        self._check_date(value_dt)

        recovery = self.index_recovery_rate

        curve = CDSCurve(
            value_dt, [], discount_curve, recovery, cds_model=self.cds_model
        )

        maturity = times_from_dates(value_dt, self.maturity_dt, curve.dc_type)
        curve.set_times(np.array([0.0, maturity]))
        curve.set_qs(np.array([1.0, 1.0]))
        cds = self._equivalent_cds()

        def residual(survival_prob: float):

            curve.set_last_q(survival_prob)

            values = cds.value(value_dt, curve, recovery)
            pv = values[CLEAN]

            error = (pv - target) / self.outstanding_notional

            return error

        # Zero hazard gives the lowest possible protection value.
        # Keep the lower survival bound positive for log interpolation.

        min_survival = 1.0e-14
        max_survival = 1.0

        zero_hazard_error = residual(max_survival)

        if abs(zero_hazard_error) < 1.0e-13:
            spread = 0.0

            return spread

        high_hazard_error = residual(min_survival)

        if zero_hazard_error > 0.0 or high_hazard_error < 0.0:
            raise FinError("No flat nonnegative hazard in the supported range.")

        # Recover the par spread of the curve that matches the clean PV.

        survival_prob = brentq(residual, min_survival, max_survival, xtol=1.0e-16)

        curve.set_last_q(survival_prob)

        spread = cds.par_spread(value_dt, curve, recovery)

        return spread

    ###########################################################################

    def quoted_spread(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        clean_price: float,
        settle_dt: Date | None = None,
    ):
        """Convert a price per 100 to a decimal quoted spread."""

        if not isfinite(clean_price):
            raise FinError("Price must be finite.")

        cds = self._equivalent_cds()
        settle_dt = cds.get_settle_dt(value_dt, settle_dt)
        upfront = 1.0 - clean_price / 100.0
        settlement_df = discount_curve.df(settle_dt)

        target = upfront * settlement_df * self.outstanding_notional

        quoted_spread = self._spread_from_pv(value_dt, discount_curve, target)

        return quoted_spread

    ###########################################################################

    def _intrinsic_legs(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Average unit protection PV and dirty and clean risky annuities."""

        self._check_date(value_dt)

        if len(issuer_curves) == 0:
            raise FinError("At least one surviving issuer is required.")
        cds = self._equivalent_cds()

        num_issuers = len(issuer_curves)
        total_protection_pv = 0.0
        total_dirty_rpv01 = 0.0
        total_clean_rpv01 = 0.0

        for issuer_curve in issuer_curves:

            if issuer_curve.anchor_dt != value_dt:
                raise FinError("Issuer curve date must match valuation date.")

            recovery_rate = issuer_curve.recovery_rate
            protection_pv = cds.prot_leg_pv(value_dt, issuer_curve, recovery_rate)
            rpv01 = cds.rpv01(value_dt, issuer_curve)

            total_protection_pv += protection_pv
            total_dirty_rpv01 += rpv01[DIRTY]
            total_clean_rpv01 += rpv01[CLEAN]

        # CDS returns protection in currency and annuities per unit notional.

        protection_pv = total_protection_pv / num_issuers
        unit_protection_pv = protection_pv / self.outstanding_notional
        dirty_rpv01 = total_dirty_rpv01 / num_issuers
        clean_rpv01 = total_clean_rpv01 / num_issuers

        return unit_protection_pv, dirty_rpv01, clean_rpv01

    ###########################################################################

    def intrinsic_value(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Return signed dirty and clean values in currency for the surviving names."""

        protection, dirty_rpv01, clean_rpv01 = self._intrinsic_legs(
            value_dt, issuer_curves
        )

        dirty_premium = self.running_cpn * dirty_rpv01
        clean_premium = self.running_cpn * clean_rpv01

        dirty_pv = self.outstanding_notional * (protection - dirty_premium)
        clean_pv = self.outstanding_notional * (protection - clean_premium)

        if not self.long_protect:
            dirty_pv = -dirty_pv
            clean_pv = -clean_pv

        return dirty_pv, clean_pv

    ###########################################################################

    def par_spread(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Return the intrinsic par spread from the aggregate portfolio legs."""

        protection, _, clean_rpv01 = self._intrinsic_legs(value_dt, issuer_curves)

        if clean_rpv01 <= 0.0:
            raise FinError("Clean risky annuity must be positive.")

        par_spread = protection / clean_rpv01

        return par_spread

    ###########################################################################

    def intrinsic_implied_spread(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        issuer_curves: list[CDSCurve],
    ):
        """Flat quoted spread reproducing the portfolio clean PV."""

        values = self.intrinsic_value(value_dt, issuer_curves)
        target = values[CLEAN]

        if not self.long_protect:
            target = -target

        implied_spread = self._spread_from_pv(value_dt, discount_curve, target)

        return implied_spread

    ###########################################################################

    def index_basis(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve,
        quoted_spread: float,
        issuer_curves: list[CDSCurve],
    ):
        """Market minus intrinsic-implied quoted spread, in decimal units."""

        implied = self.intrinsic_implied_spread(value_dt, discount_curve, issuer_curves)

        basis = quoted_spread - implied

        return basis

    ###########################################################################

    def risky_pv01(self, value_dt: Date, index_curve: CDSCurve):
        """Dirty and clean annuities per unit of outstanding notional."""

        cds = self._equivalent_cds()

        rpv01 = cds.rpv01(value_dt, index_curve)

        return rpv01

    ###########################################################################

    def prot_leg_pv(self, value_dt: Date, index_curve: CDSCurve):
        """Unsigned protection PV in currency."""

        cds = self._equivalent_cds()

        protection_pv = cds.prot_leg_pv(value_dt, index_curve, self.index_recovery_rate)

        return protection_pv

    ###########################################################################

    def premium_leg_pv(self, value_dt: Date, index_curve: CDSCurve):
        """Unsigned dirty premium PV in currency."""

        cds = self._equivalent_cds()

        premium_pv = cds.premium_leg_pv(value_dt, index_curve)

        return premium_pv

    ###########################################################################

    def accrued_interest(self, value_dt: Date):
        """Unsigned accrued premium rebate in currency."""

        cds = self._equivalent_cds()

        accrued = cds.accrued_interest(value_dt)

        return accrued

    ###########################################################################

    def credit_dv01(
        self, value_dt: Date, discount_curve: DiscountCurve, quoted_spread: float
    ):
        """Signed clean PV change for a 1 bp rise in quoted spread."""

        base = self.value(value_dt, discount_curve, quoted_spread)
        bumped = self.value(value_dt, discount_curve, quoted_spread + 0.0001)

        credit_dv01 = bumped[CLEAN] - base[CLEAN]

        return credit_dv01

    ###########################################################################

    def interest_dv01(
        self, value_dt: Date, discount_curve: DiscountCurve, quoted_spread: float
    ):
        """Signed clean PV change for a 1 bp rate rise at fixed spread."""

        bumped_curve = discount_curve.bump_parallel(0.0001)
        base = self.value(value_dt, discount_curve, quoted_spread)
        bumped = self.value(value_dt, bumped_curve, quoted_spread)

        interest_dv01 = bumped[CLEAN] - base[CLEAN]

        return interest_dv01

    ###########################################################################

    def __repr__(self):
        """Display the trade terms."""

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("STEP-IN DATE", self.step_in_dt)
        s += label_to_string("MATURITY DATE", self.maturity_dt)
        s += label_to_string("ORIGINAL NOTIONAL", self.notional)
        s += label_to_string("INDEX FACTOR", self.index_factor)
        s += label_to_string("OUTSTANDING NOTIONAL", self.outstanding_notional)
        s += label_to_string("LONG PROTECTION", self.long_protect)
        s += label_to_string("RUNNING COUPON", self.running_cpn * 10000.0, "bp\n")
        s += label_to_string("INDEX RECOVERY RATE", self.index_recovery_rate)
        s += label_to_string("CDS MODEL", self.cds_model)

        return s

    ###########################################################################

    def _print(self):
        """Print the trade terms."""

        print(self)
