# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from math import erf, isfinite, log, sqrt
from typing import Any, Dict

import numpy as np
from numba import njit

from ..utils.error import FinError
from ..utils.math import normcdf
from ..market.curves.interpolator import InterpTypes, _uinterpolate
from ..utils.helpers import label_to_string

INTERP = InterpTypes.FLAT_FWD_RATES.value

# dr = theta(t) dt + sigma * dW

########################################################################################


@njit(fastmath=True, cache=True)
def p_fast(
    t: float,
    t_mat: float,
    rt: float,
    delta: float,
    pt: float,
    ptd: float,
    p_mat: float,
    sigma: float
) -> float:
    """Forward discount factor as seen at some time t which may be in the
    future for payment at time T where Rt is the delta-period short rate
    seen at time t and pt is the discount factor to time t, ptd is the one
    period discount factor to time t+dt and pT is the discount factor from
    now until the payment of the 1 dollar of the discount factor."""

    bt_t = t_mat - t
    bt_delta = delta
    term1 = np.log(p_mat / pt) - (bt_t / bt_delta) * np.log(ptd / pt)
    term2 = (sigma**2) * t * bt_t * (bt_t - bt_delta) / (2.0)

    log_ahat = term1 - term2
    bhatt_t = (bt_t / bt_delta) * delta
    p = np.exp(log_ahat - bhatt_t * rt)
    return p


########################################################################################


def _zcb_exchange_option(
    spot: float,
    cash: float,
    vol: float,
) -> tuple[float, float]:
    """Price European call and put exchanging cash for a lognormal bond.

    Handles zero volatility and zero strike directly via intrinsic value,
    uses exact erf evaluation at-the-money to avoid cancellation and the
    x = 0 discontinuity in the rational normcdf approximation, and computes
    the out-of-the-money leg first with put-call parity otherwise.
    """
    if vol == 0.0 or cash == 0.0:
        call_value = max(spot - cash, 0.0)
        put_value = max(cash - spot, 0.0)
        return call_value, put_value

    if spot == cash:
        atm_value = spot * erf(vol / (2.0 * sqrt(2.0)))
        return atm_value, atm_value

    d1 = log(spot / cash) / vol + 0.5 * vol
    d2 = d1 - vol

    if spot > cash:
        call_value = spot * normcdf(d1) - cash * normcdf(d2)
        put_value = call_value - (spot - cash)
        return call_value, put_value

    put_value = cash * normcdf(-d2) - spot * normcdf(-d1)
    call_value = put_value + (spot - cash)
    return call_value, put_value


########################################################################################


class ModelRatesHoLee:

    ####################################################################################

    def __init__(self, sigma: float) -> None:
        """Construct Ho-Lee model using single parameter of volatility. The
        dynamical equation is dr = theta(t) dt + sigma * dW. Any no-arbitrage
        fitting is done within functions below."""

        if not isfinite(sigma) or sigma < 0.0:
            raise FinError("Volatility must be finite and non-negative.")

        self._sigma = float(sigma)

    ####################################################################################

    def zcb(
        self,
        rt1: float,
        t1: float,
        t2: float,
        discount_curve: Any
    ) -> float:
        """Price at time t1 of a zero coupon bond paying 1 at time t2 given the
        instantaneous short rate rt1 at t1 and the initial discount curve. This
        is the Ho-Lee bond price P(t1, t2) = A(t1, t2) exp(-(t2 - t1) rt1) with
        the forward rate f(0, t1) read from the curve over a short step dt."""

        if not (isfinite(rt1) and isfinite(t1) and isfinite(t2)):
            raise FinError("Short rate and times must be finite.")

        if t1 < 0.0:
            raise FinError("Bond valuation time t1 cannot be negative.")

        if t2 < t1:
            raise FinError("Bond maturity time t2 cannot be before valuation time t1.")

        if t1 == t2:
            z = 1.0
            return z

        # rt1 is the instantaneous short rate, so the rate tenor passed to
        # p_fast must be the same short step dt that defines pt1p.
        dt = 1e-6
        pt1 = discount_curve.df_t(t1)
        pt1p = discount_curve.df_t(t1 + dt)
        pt2 = discount_curve.df_t(t2)
        z = p_fast(t1, t2, rt1, dt, pt1, pt1p, pt2, self._sigma)
        return z

    ####################################################################################

    def option_on_zcb(
        self,
        t_exp: float,
        t_mat: float,
        strike_price: float,
        face_amount: float,
        df_times: np.ndarray,
        df_values: np.ndarray
    ) -> Dict[str, float]:
        """Price a European option on a zero coupon bond using the analytical
        Ho-Lee (Jamshidian / Hull-White) closed-form solution. User provides
        bond face, option strike, expiry date, maturity date, and curve."""

        if not (isfinite(t_exp) and isfinite(t_mat)):
            raise FinError("Option expiry and bond maturity must be finite.")

        if t_exp > t_mat:
            raise FinError("Option expiry after bond matures.")

        if t_exp < 0.0:
            raise FinError("Option expiry time negative.")

        if not (isfinite(strike_price) and isfinite(face_amount)):
            raise FinError("Strike price and face amount must be finite.")

        if strike_price < 0.0:
            raise FinError("Strike price cannot be negative.")

        if face_amount <= 0.0:
            raise FinError("Face amount must be positive.")

        if len(df_times) == 0 or len(df_times) != len(df_values):
            raise FinError(
                "Discount factor times and values must be non-empty and have the same length."
            )

        pt_exp = float(_uinterpolate(t_exp, df_times, df_values, INTERP))
        pt_mat = float(_uinterpolate(t_mat, df_times, df_values, INTERP))

        if not (isfinite(pt_exp) and isfinite(pt_mat)) or pt_exp <= 0.0 or pt_mat <= 0.0:
            raise FinError("Discount factors must be finite and positive.")

        spot = face_amount * pt_mat
        cash = strike_price * pt_exp
        sigmap = self._sigma * (t_mat - t_exp) * sqrt(t_exp)

        call_value, put_value = _zcb_exchange_option(spot, cash, sigmap)
        result = {"call": float(call_value), "put": float(put_value)}
        return result

    ####################################################################################

    def __repr__(self) -> str:
        """Return string with class details."""

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("SIGMA", self._sigma)
        return s
