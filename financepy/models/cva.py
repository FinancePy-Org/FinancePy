##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

from collections.abc import Iterable, Sequence
from math import inf, isfinite, isnan, log

import numpy as np

from ..market.curves.cds_curve import CDSCurve
from ..market.curves.discount_curve import DiscountCurve
from ..utils.check_values import check_curve_dt
from ..utils.date import Date
from ..utils.error import FinError
from ..utils.global_vars import G_DAYS_IN_YEAR
from ..utils.helpers import label_to_string

########################################################################################


def _validate_exposure_dates(value_dt: Date, exposure_dts: Sequence[Date]) -> list[Date]:
    if not isinstance(value_dt, Date):
        raise FinError("Valuation date must be a Date.")

    dts = list(exposure_dts)
    if not dts:
        raise FinError("Exposure dates cannot be empty.")

    for i, dt in enumerate(dts):
        if not isinstance(dt, Date):
            raise FinError("All exposure dates must be Date instances.")
        if dt <= value_dt:
            raise FinError("Exposure dates must be strictly after valuation date.")
        if i > 0 and dt <= dts[i - 1]:
            raise FinError("Exposure dates must be strictly increasing.")

    return dts


########################################################################################


def _check_curve(value_dt: Date, curve: DiscountCurve | CDSCurve) -> None:
    check_curve_dt(value_dt, curve)
    if value_dt != curve.anchor_dt:
        raise FinError("Valuation date must be the anchor date of the curves.")


########################################################################################


def _validate_exposure_vector(values: Sequence[float] | np.ndarray, n_dts: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != n_dts:
        raise FinError(f"{name} must be a 1D sequence matching exposure_dts length.")
    if not np.all(np.isfinite(arr)):
        raise FinError(f"{name} must contain only finite values.")
    if np.any(arr < 0.0):
        raise FinError(f"{name} must be non-negative.")
    return arr


########################################################################################


class CollateralAgreement:
    """Credit Support Annex (CSA) collateral terms applied to netted MtM paths.

    Target collateral held from the counterparty at date t is

        C*(t) = max(V(t) - H_C, 0) - max(-V(t) - H_I, 0) + IA

    where H_C is the counterparty threshold, H_I is the own threshold, and IA
    is the independent amount held from the counterparty. When a positive
    minimum transfer amount (MTA) is specified, the posted collateral balance
    only moves when |C*(t) - C(t_prev)| >= MTA. See Gregory, *The xVA
    Challenge* (Ch. 6, 11).
    """

    def __init__(
        self,
        threshold: float = 0.0,
        own_threshold: float | None = None,
        min_transfer_amount: float = 0.0,
        independent_amount: float = 0.0,
    ) -> None:
        if isnan(threshold) or threshold < 0.0:
            raise FinError("Threshold must be non-negative.")

        own_h = threshold if own_threshold is None else own_threshold
        if isnan(own_h) or own_h < 0.0:
            raise FinError("Own threshold must be non-negative.")

        if not isfinite(min_transfer_amount) or min_transfer_amount < 0.0:
            raise FinError("Minimum transfer amount must be finite and non-negative.")

        if not isfinite(independent_amount):
            raise FinError("Independent amount must be finite.")

        self.threshold = float(threshold)
        self.own_threshold = float(own_h)
        self.min_transfer_amount = float(min_transfer_amount)
        self.independent_amount = float(independent_amount)

    def apply(self, mtm_paths: np.ndarray) -> np.ndarray:
        """Return post-collateral MtM paths V(t) - C(t) of shape (n_paths, n_dates)."""

        mtm = np.asarray(mtm_paths, dtype=float)
        if mtm.ndim != 2:
            raise FinError("mtm_paths must be a 2D array of shape (num_paths, num_dates).")

        target = (
            np.maximum(mtm - self.threshold, 0.0)
            - np.maximum(-mtm - self.own_threshold, 0.0)
            + self.independent_amount
        )

        if self.min_transfer_amount == 0.0:
            return mtm - target

        collateral = np.empty_like(target)
        prev = np.full(mtm.shape[0], self.independent_amount, dtype=float)
        for j in range(mtm.shape[1]):
            call = target[:, j]
            move = np.abs(call - prev) >= self.min_transfer_amount
            prev = np.where(move, call, prev)
            collateral[:, j] = prev

        return mtm - collateral

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("THRESHOLD", self.threshold)
        s += label_to_string("OWN THRESHOLD", self.own_threshold)
        s += label_to_string("MIN TRANSFER AMOUNT", self.min_transfer_amount)
        s += label_to_string("INDEPENDENT AMOUNT", self.independent_amount)
        return s


########################################################################################


class ExposureProfile:
    """Pathwise counterparty exposure profile for a single trade or portfolio.

    Accepts either one 2D MtM array of shape ``(num_paths, num_dates)`` or an
    iterable (a list or a generator) of per-trade 2D arrays of identical
    shape. Under ``netting=True``, trade values are summed pathwise before
    flooring at zero and applying any ``CollateralAgreement``. Under
    ``netting=False``, positive and negative exposures are floored per trade
    and then summed.

    The trades must be valued on the same scenarios: row p of every array is
    the same market path, on the same exposure dates. Netting and the
    collateral calculation add the trades path by path, so arrays simulated
    with different random numbers or path orderings give meaningless netted
    exposures, and this cannot be detected from the arrays.

    The trades are aggregated one at a time, so only the running sums and the
    current trade are held in memory, and a generator can produce the trade
    arrays on demand for a large portfolio.
    """

    def __init__(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        mtm_paths: np.ndarray | Iterable[np.ndarray],
        netting: bool = True,
        collateral: CollateralAgreement | None = None,
    ) -> None:
        self.value_dt = value_dt
        self.exposure_dts = _validate_exposure_dates(value_dt, exposure_dts)
        self.netting = bool(netting)
        self.collateral = collateral

        if not self.netting and collateral is not None:
            raise FinError("Collateral agreement requires netting=True.")

        n_dts = len(self.exposure_dts)
        trades = [mtm_paths] if isinstance(mtm_paths, np.ndarray) else mtm_paths

        net_mtm = None
        pos_sum = None
        neg_sum = None
        shape = None
        num_trades = 0

        for arr_in in trades:
            arr = self._validate_trade(arr_in, n_dts)
            if shape is not None and arr.shape != shape:
                raise FinError("All trade MtM path arrays must have the same shape.")
            shape = arr.shape

            if self.netting:
                if net_mtm is None:
                    net_mtm = arr.copy()
                else:
                    net_mtm += arr
            elif pos_sum is None:
                pos_sum = np.maximum(arr, 0.0)
                neg_sum = np.maximum(-arr, 0.0)
            else:
                pos_sum += np.maximum(arr, 0.0)
                neg_sum += np.maximum(-arr, 0.0)
            num_trades += 1

        if net_mtm is not None:
            if collateral is not None:
                net_mtm = collateral.apply(net_mtm)
            self.positive_exposures = np.maximum(net_mtm, 0.0)
            self.negative_exposures = np.maximum(-net_mtm, 0.0)
        elif pos_sum is not None and neg_sum is not None:
            self.positive_exposures = pos_sum
            self.negative_exposures = neg_sum
        else:
            raise FinError("mtm_paths cannot be empty.")

        self.num_trades = num_trades
        self.ee = np.mean(self.positive_exposures, axis=0)
        self.ene = np.mean(self.negative_exposures, axis=0)

    @staticmethod
    def _validate_trade(arr_in: np.ndarray, n_dts: int) -> np.ndarray:
        arr = np.asarray(arr_in, dtype=float)
        if arr.ndim != 2:
            raise FinError("Each MtM path array must be 2D (num_paths, num_dates).")
        if arr.shape[0] < 1:
            raise FinError("MtM path array must have at least one path.")
        if arr.shape[1] != n_dts:
            raise FinError("MtM path array columns must match exposure_dts length.")
        if not np.all(np.isfinite(arr)):
            raise FinError("MtM path array must contain only finite values.")
        return arr

    def pfe(self, quantile: float = 0.95) -> np.ndarray:
        """Potential Future Exposure at the given confidence level in (0, 1)."""

        if not isfinite(quantile) or not 0.0 < quantile < 1.0:
            raise FinError("Quantile must lie strictly in (0.0, 1.0).")
        return np.quantile(self.positive_exposures, quantile, axis=0)

    def effective_ee(self) -> np.ndarray:
        """Running maximum of EE over the exposure dates, starting from the
        first exposure date. This is a general-purpose measure; see
        basel_effective_ee for the Basel definition, which starts from the
        current exposure."""

        return np.maximum.accumulate(self.ee)

    def basel_effective_ee(self, current_exposure: float) -> np.ndarray:
        """Effective EE as defined for the Basel internal models method
        (Basel Framework, CRE53): Effective EE at the valuation date is the
        current exposure, and Effective EE(t_k) = max(Effective EE(t_{k-1}),
        EE(t_k)). Returns the values on the exposure dates."""

        ce = self._check_current_exposure(current_exposure)
        return np.maximum(np.maximum.accumulate(self.ee), ce)

    def _time_average(self, values: np.ndarray, horizon_dt: Date | None) -> float:
        """Time-weighted average of values from the valuation date to
        horizon_dt (the last exposure date if None).

        The value on exposure date t_k applies to the interval (t_{k-1}, t_k],
        with t_0 the valuation date, which is the weighting of the Basel
        formula sum_k EffectiveEE(t_k) * (t_k - t_{k-1}). A horizon between
        two exposure dates t_{k-1} < H < t_k includes the partial interval
        (t_{k-1}, H] with the value on t_k."""

        if horizon_dt is None:
            horizon_dt = self.exposure_dts[-1]
        elif not isinstance(horizon_dt, Date):
            raise FinError("horizon_dt must be a Date.")

        if horizon_dt <= self.value_dt:
            raise FinError("horizon_dt must be after the valuation date.")
        if horizon_dt > self.exposure_dts[-1]:
            raise FinError("horizon_dt is after the last exposure date.")

        times = np.array([0.0] + [(dt - self.value_dt) / G_DAYS_IN_YEAR for dt in self.exposure_dts])
        horizon = (horizon_dt - self.value_dt) / G_DAYS_IN_YEAR
        weights = np.clip(np.minimum(times[1:], horizon) - times[:-1], 0.0, None)
        return float(np.dot(values, weights) / horizon)

    def epe(self, horizon_dt: Date | None = None) -> float:
        """Time-weighted Expected Positive Exposure up to horizon_dt (the
        last exposure date if None). See _time_average for the weighting."""

        return self._time_average(self.ee, horizon_dt)

    def eepe(self, horizon_dt: Date | None = None) -> float:
        """Time-weighted average of effective_ee up to horizon_dt (the last
        exposure date if None). This is a general-purpose measure; see
        basel_eepe for the regulatory Effective EPE."""

        return self._time_average(self.effective_ee(), horizon_dt)

    def basel_eepe(self, current_exposure: float, maturity_dt: Date | None = None) -> float:
        """Effective EPE as defined for the Basel internal models method
        (Basel Framework, CRE53): the time-weighted average of
        basel_effective_ee over the first year, or until the maturity of the
        longest contract in the netting set if that is earlier. If maturity_dt is None, the last exposure date is taken as
        that maturity. The profile must reach the horizon."""

        ce = self._check_current_exposure(current_exposure)
        horizon_dt = self.value_dt.add_years(1)
        end_dt = self.exposure_dts[-1] if maturity_dt is None else maturity_dt
        if not isinstance(end_dt, Date):
            raise FinError("maturity_dt must be a Date.")
        horizon_dt = min(horizon_dt, end_dt)
        return self._time_average(self.basel_effective_ee(ce), horizon_dt)

    @staticmethod
    def _check_current_exposure(current_exposure: float) -> float:
        if not isfinite(current_exposure) or current_exposure < 0.0:
            raise FinError("Current exposure must be finite and non-negative.")
        return float(current_exposure)

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VALUE DATE", str(self.value_dt))
        s += label_to_string("NUM PATHS", self.positive_exposures.shape[0])
        s += label_to_string("NUM DATES", len(self.exposure_dts))
        s += label_to_string("NETTING", str(self.netting))
        s += label_to_string("COLLATERALIZED", str(self.collateral is not None))
        return s


########################################################################################


def _first_to_default_probs(
    q_c_prev: float, q_c: float, q_i_prev: float, q_i: float
) -> tuple[float, float]:
    """Probabilities that the counterparty (C) or the institution (I)
    defaults first within an interval (t_{i-1}, t_i], given the survival
    probabilities of the two at the start and end of the interval.

    The two default times are independent and each has a constant hazard
    rate within the interval, lambda = -log(Q(t_i) / Q(t_{i-1})) / dt. The
    probability that C defaults first within the interval is then

        Q_C(t_{i-1}) * Q_I(t_{i-1}) * lambda_C / (lambda_C + lambda_I)
            * (1 - exp(-(lambda_C + lambda_I) * dt))

    and the same with C and I swapped for I. The interval length cancels,
    so only the survival probabilities are needed. Unlike weighting each
    marginal default probability by the other party's survival to t_i, this
    counts the scenarios where both default within the interval."""

    if q_c_prev <= 0.0 or q_i_prev <= 0.0:
        return 0.0, 0.0

    s_c = q_c / q_c_prev
    s_i = q_i / q_i_prev
    lambda_c = inf if s_c <= 0.0 else -log(s_c)
    lambda_i = inf if s_i <= 0.0 else -log(s_i)
    lambda_total = lambda_c + lambda_i

    if lambda_total <= 0.0:
        return 0.0, 0.0

    if lambda_c == inf and lambda_i == inf:
        weight_c = 0.5
    elif lambda_c == inf:
        weight_c = 1.0
    elif lambda_i == inf:
        weight_c = 0.0
    else:
        weight_c = lambda_c / lambda_total

    p_first = q_c_prev * q_i_prev * (1.0 - s_c * s_i)
    return p_first * weight_c, p_first * (1.0 - weight_c)


########################################################################################


class CounterpartyValuationAdjustment:
    """Product-agnostic Counterparty Valuation Adjustment (CVA / DVA / BCVA) engine.

    Integrates expected positive and negative exposures against counterparty
    and own survival curves. Defaults within period (t_{i-1}, t_i] are
    recognised at t_i, with the exposure and discount factor of t_i:

        CVA = (1 - R_C) * sum_i (Q_C(t_{i-1}) - Q_C(t_i)) * D(0, t_i) * EE(t_i)
        DVA = (1 - R_I) * sum_i (Q_I(t_{i-1}) - Q_I(t_i)) * D(0, t_i) * ENE(t_i)

    For bilateral CVA (Brigo & Capponi 2009; Gregory), the default
    probabilities are replaced by the probabilities that each party is the
    first to default within the period, from competing constant hazard rates
    in each period (see _first_to_default_probs), and BCVA = CVA_bilateral -
    DVA_bilateral.

    Assumptions: the market exposures are independent of the default times
    (no wrong-way or right-way risk), and in the bilateral case the default
    times of the counterparty and the institution are independent of each
    other. The hazard rates are taken as constant between exposure dates, so
    a coarse grid of exposure dates also coarsens the default timing.
    """

    def __init__(
        self,
        recovery_rate: float,
        own_recovery_rate: float | None = None,
    ) -> None:
        if isnan(recovery_rate) or not 0.0 <= recovery_rate <= 1.0:
            raise FinError("Recovery rate must lie in [0.0, 1.0].")

        if own_recovery_rate is not None:
            if isnan(own_recovery_rate) or not 0.0 <= own_recovery_rate <= 1.0:
                raise FinError("Own recovery rate must lie in [0.0, 1.0].")

        self.recovery_rate = float(recovery_rate)
        self.own_recovery_rate = None if own_recovery_rate is None else float(own_recovery_rate)

    @staticmethod
    def _default_probs(
        value_dt: Date,
        dts: list[Date],
        default_curve: CDSCurve | DiscountCurve,
        other_curve: CDSCurve | DiscountCurve | None,
    ) -> np.ndarray:
        """Probability that the party of default_curve defaults in each
        period (t_{i-1}, t_i] and, if other_curve is given, that it is the
        first of the two parties to default."""

        probs = np.zeros(len(dts))
        q_prev = default_curve.survival_prob(value_dt)
        q_other_prev = 1.0 if other_curve is None else other_curve.survival_prob(value_dt)

        for k, dt in enumerate(dts):
            q = default_curve.survival_prob(dt)
            if other_curve is None:
                probs[k] = q_prev - q
            else:
                q_other = other_curve.survival_prob(dt)
                probs[k], _ = _first_to_default_probs(q_prev, q, q_other_prev, q_other)
                q_other_prev = q_other
            q_prev = q

        return probs

    def _integrate(
        self,
        value_dt: Date,
        dts: list[Date],
        exposures: np.ndarray,
        recovery_rate: float,
        discount_curve: DiscountCurve,
        default_curve: CDSCurve | DiscountCurve,
        other_curve: CDSCurve | DiscountCurve | None,
        discounted: bool,
    ) -> float:
        probs = self._default_probs(value_dt, dts, default_curve, other_curve)
        expected_loss = 0.0

        for k, (dt, exp_val) in enumerate(zip(dts, exposures)):
            df = 1.0 if discounted else discount_curve.df(dt)
            expected_loss += probs[k] * df * float(exp_val)

        return float((1.0 - recovery_rate) * expected_loss)

    def cva(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        expected_exposures: Sequence[float] | np.ndarray,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        discounted: bool = False,
    ) -> float:
        """Compute unilateral CVA as a positive cost to the holder."""

        dts = _validate_exposure_dates(value_dt, exposure_dts)
        ee = _validate_exposure_vector(expected_exposures, len(dts), "expected_exposures")
        if not discounted:
            _check_curve(value_dt, discount_curve)
        _check_curve(value_dt, survival_curve)

        return self._integrate(
            value_dt, dts, ee, self.recovery_rate, discount_curve, survival_curve, None, discounted
        )

    def dva(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        expected_neg_exposures: Sequence[float] | np.ndarray,
        discount_curve: DiscountCurve,
        own_survival_curve: CDSCurve | DiscountCurve,
        discounted: bool = False,
    ) -> float:
        """Compute unilateral DVA as a positive benefit to the holder."""

        if self.own_recovery_rate is None:
            raise FinError("Own recovery rate must be set to compute DVA.")

        dts = _validate_exposure_dates(value_dt, exposure_dts)
        ene = _validate_exposure_vector(
            expected_neg_exposures, len(dts), "expected_neg_exposures"
        )
        if not discounted:
            _check_curve(value_dt, discount_curve)
        _check_curve(value_dt, own_survival_curve)

        return self._integrate(
            value_dt,
            dts,
            ene,
            self.own_recovery_rate,
            discount_curve,
            own_survival_curve,
            None,
            discounted,
        )

    def bilateral_cva(
        self,
        value_dt: Date,
        exposure_dts: Sequence[Date],
        expected_exposures: Sequence[float] | np.ndarray,
        expected_neg_exposures: Sequence[float] | np.ndarray,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        own_survival_curve: CDSCurve | DiscountCurve,
        discounted: bool = False,
    ) -> dict[str, float]:
        """Compute first-to-default bilateral CVA, DVA, and net BCVA = CVA - DVA."""

        if self.own_recovery_rate is None:
            raise FinError("Own recovery rate must be set to compute bilateral CVA.")

        dts = _validate_exposure_dates(value_dt, exposure_dts)
        ee = _validate_exposure_vector(expected_exposures, len(dts), "expected_exposures")
        ene = _validate_exposure_vector(
            expected_neg_exposures, len(dts), "expected_neg_exposures"
        )
        if not discounted:
            _check_curve(value_dt, discount_curve)
        _check_curve(value_dt, survival_curve)
        _check_curve(value_dt, own_survival_curve)

        cva_val = self._integrate(
            value_dt,
            dts,
            ee,
            self.recovery_rate,
            discount_curve,
            survival_curve,
            own_survival_curve,
            discounted,
        )
        dva_val = self._integrate(
            value_dt,
            dts,
            ene,
            self.own_recovery_rate,
            discount_curve,
            own_survival_curve,
            survival_curve,
            discounted,
        )
        return {"cva": cva_val, "dva": dva_val, "bcva": cva_val - dva_val}

    def value_profile(
        self,
        profile: ExposureProfile,
        discount_curve: DiscountCurve,
        survival_curve: CDSCurve | DiscountCurve,
        own_survival_curve: CDSCurve | DiscountCurve | None = None,
    ) -> dict[str, float]:
        """Value unilateral or bilateral CVA directly from an ExposureProfile."""

        if not isinstance(profile, ExposureProfile):
            raise FinError("profile must be an ExposureProfile instance.")

        if own_survival_curve is None:
            cva_val = self.cva(
                profile.value_dt,
                profile.exposure_dts,
                profile.ee,
                discount_curve,
                survival_curve,
            )
            return {"cva": cva_val}

        return self.bilateral_cva(
            profile.value_dt,
            profile.exposure_dts,
            profile.ee,
            profile.ene,
            discount_curve,
            survival_curve,
            own_survival_curve,
        )

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("RECOVERY RATE", self.recovery_rate)
        own_r = "None" if self.own_recovery_rate is None else self.own_recovery_rate
        s += label_to_string("OWN RECOVERY RATE", own_r)
        return s


########################################################################################
