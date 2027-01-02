##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from math import isfinite

import numpy as np


from ...market.curves.cds_curve import CDSCurve
from ...utils.date import Date
from ...utils.error import FinError
from ...utils.global_types import CDSModelTypes
from ...utils.global_vars import CLEAN, ONE_MILLION
from ...market.curves.discount_curve import DiscountCurve
from ...utils.helpers import check_argument_types, label_to_string
from ...utils.calendar import CalendarTypes, BusDayAdjustTypes, DateGenRuleTypes
from ...utils.day_count import DayCountTypes
from ...utils.frequency import FrequencyTypes
from .cds import CDS
from .cds_portfolio import CDSPortfolio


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
        freq_type: FrequencyTypes = FrequencyTypes.QUARTERLY,
        accrual_dc_type: DayCountTypes = DayCountTypes.ACT_360,
        calendar_type: CalendarTypes = CalendarTypes.WEEKEND,
        bus_day_adjust_type: BusDayAdjustTypes = BusDayAdjustTypes.FOLLOWING,
        date_gen_rule_type: DateGenRuleTypes = DateGenRuleTypes.BACKWARD,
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

        # The portfolio stores conventions. Supply surviving issuer curves
        # at valuation time so the same trade can be used for scenarios.

        self.portfolio = CDSPortfolio(
            freq_type,
            accrual_dc_type,
            calendar_type,
            bus_day_adjust_type,
            date_gen_rule_type,
        )

        # Price the buyer before applying the position sign.

        self.cds_contract = self._make_cds(self.running_cpn, self.outstanding_notional)

    ###########################################################################

    @property
    def outstanding_notional(self):
        """Current notional after credit events."""

        outstanding_notional = self.notional * self.index_factor

        return outstanding_notional

    ###########################################################################

    def _make_cds(self, coupon: float, notional: float):
        """Use identical conventions for the index and its calibration CDS."""

        cds = CDS(
            self.step_in_dt,
            self.maturity_dt,
            coupon,
            notional,
            True,
            self.portfolio.freq_type,
            self.portfolio.accrual_dc_type,
            self.portfolio.calendar_type,
            self.portfolio.bus_day_adjust_type,
            self.portfolio.date_gen_rule_type,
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

        benchmark = self._make_cds(float(quoted_spread), 1.0)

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
        cds = self.cds_contract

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
        cds = self.cds_contract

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

        cds = self.cds_contract
        settle_dt = cds.get_settle_dt(value_dt, settle_dt)
        upfront = 1.0 - clean_price / 100.0
        settlement_df = discount_curve.df(settle_dt)

        target = upfront * settlement_df

        self._check_date(value_dt)

        quoted_spread = self.portfolio.spread_from_upfront(
            value_dt,
            self.step_in_dt,
            self.maturity_dt,
            discount_curve,
            self.running_cpn,
            target,
            self.index_recovery_rate,
            self.cds_model,
        )

        return quoted_spread

    ###########################################################################

    def intrinsic_value(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Signed dirty and clean currency PVs for the surviving issuers."""

        self._check_date(value_dt)

        dirty, clean = self.portfolio.intrinsic_value(
            value_dt, self.step_in_dt, self.maturity_dt, issuer_curves, self.running_cpn
        )

        signed_notional = self.outstanding_notional

        if not self.long_protect:
            signed_notional = -signed_notional

        dirty_pv = signed_notional * dirty
        clean_pv = signed_notional * clean

        return dirty_pv, clean_pv

    ###########################################################################

    def intrinsic_spread(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Calculate the risky-PV01-weighted spread of the surviving issuers."""

        self._check_date(value_dt)

        spread = self.portfolio.intrinsic_spread(
            value_dt, self.step_in_dt, self.maturity_dt, issuer_curves
        )

        return spread

    ###########################################################################

    def par_spread(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Retain the original name for the intrinsic spread."""

        spread = self.intrinsic_spread(value_dt, issuer_curves)

        return spread

    ###########################################################################

    def intrinsic_implied_spread(
        self,
        value_dt: Date,
        discount_curve: DiscountCurve | list[CDSCurve] | None = None,
        issuer_curves: list[CDSCurve] | None = None,
    ):
        """Pass issuer curves alone or supply a separate quotation discount curve."""

        self._check_date(value_dt)

        # Support both (date, curves) and the original (date, discount, curves).

        if issuer_curves is None and isinstance(discount_curve, (list, tuple)):
            issuer_curves = discount_curve
            discount_curve = None

        if issuer_curves is None:
            raise FinError("Supply the surviving issuer curves.")

        implied_spread = self.portfolio.intrinsic_implied_spread(
            value_dt,
            self.step_in_dt,
            self.maturity_dt,
            issuer_curves,
            self.running_cpn,
            self.index_recovery_rate,
            discount_curve=discount_curve,
            cds_model=self.cds_model,
        )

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

        cds = self.cds_contract

        rpv01 = cds.rpv01(value_dt, index_curve)

        return rpv01

    ###########################################################################

    def prot_leg_pv(self, value_dt: Date, index_curve: CDSCurve):
        """Unsigned protection PV in currency."""

        cds = self.cds_contract

        protection_pv = cds.prot_leg_pv(value_dt, index_curve, self.index_recovery_rate)

        return protection_pv

    ###########################################################################

    def premium_leg_pv(self, value_dt: Date, index_curve: CDSCurve):
        """Unsigned dirty premium PV in currency."""

        cds = self.cds_contract

        premium_pv = cds.premium_leg_pv(value_dt, index_curve)

        return premium_pv

    ###########################################################################

    def accrued_interest(self, value_dt: Date):
        """Unsigned accrued premium rebate in currency."""

        cds = self.cds_contract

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

    def single_name_dv01(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Currency PV changes in issuer order for independent 1 bp quote bumps.

        Each bump moves all calibration spreads of one issuer. Curves containing
        survival probabilities alone have no quotes to bump.
        """

        self._check_date(value_dt)
        self.portfolio._validate_issuer_curves(value_dt, issuer_curves)

        num_issuers = len(issuer_curves)
        sensitivities = np.zeros(num_issuers)

        for i in range(num_issuers):

            curve = issuer_curves[i]

            if not curve.cds_contracts:
                raise FinError("Single-name DV01 requires calibrated CDS contracts.")

            change = self.cds_contract.spread_dv01(value_dt, curve, curve.recovery_rate)
            sensitivities[i] = change / num_issuers

        if not self.long_protect:
            sensitivities = -sensitivities

        return sensitivities

    ###########################################################################

    def jump_to_default(self, value_dt: Date, issuer_curves: list[CDSCurve]):
        """Approximate currency P&L on immediate default, in issuer order.

        Use each curve's recovery and clean mark. Ignore accrued premium,
        settlement delay and changes in the surviving issuers' spreads.
        """

        self._check_date(value_dt)
        self.portfolio._validate_issuer_curves(value_dt, issuer_curves)

        num_issuers = len(issuer_curves)
        jumps = np.zeros(num_issuers)

        for i in range(num_issuers):

            curve = issuer_curves[i]
            recovery = curve.recovery_rate

            values = self.cds_contract.value(value_dt, curve, recovery)
            payment = self.outstanding_notional * (1.0 - recovery)

            jumps[i] = (payment - values[CLEAN]) / num_issuers

        if not self.long_protect:
            jumps = -jumps

        return jumps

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
