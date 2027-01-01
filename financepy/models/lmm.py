"""Libor market model (BGM) with a time-homogeneous volatility function.

Each forward Ibor rate F_i, which fixes at T_i, is lognormal in its own forward
measure with instantaneous volatility

    s(T_i - t) = vol_long + (vol_short - vol_long + hump * u) * exp(-decay * u)

where u = T_i - t is the time left to the fixing. This is the function
(a + b * u) * exp(-c * u) + d of Rebonato with a = vol_short - vol_long,
b = hump, c = decay and d = vol_long. Written this way the volatility runs from
vol_short at the fixing to vol_long far from it, and it cannot be negative if
the parameters are not. The correlation between two forwards is
exp(-corr_decay * |T_i - T_j|).

Caplets are priced exactly by Black's formula. European swaptions use Black's
formula with Rebonato's approximation for the volatility of the swap rate, which
keeps the weights of the forwards in the swap rate at their initial values. See
Brigo and Mercurio, Interest Rate Models: Theory and Practice, chapter 6, for
the model and for the approximation (equation 6.67).

The model gives volatilities. The simulation of the forwards is in lmm_mc.py."""

from math import isfinite

import numpy as np

from ..utils.error import FinError
from ..utils.helpers import label_to_string

# Gauss-Legendre nodes and weights to average a function over [0, 1]. For the
# covariances the relative error is below 1e-10 if decay * t_exp is below 300.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS

########################################################################################


class LMM:
    """Lognormal Libor market model for caplets and European swaptions."""

    ####################################################################################

    def __init__(
        self,
        vol_short: float,
        vol_long: float,
        hump: float = 0.0,
        decay: float = 0.0,
        corr_decay: float = 0.0,
    ) -> None:
        """Volatilities and rates of decay are per year. With corr_decay equal
        to zero all forwards move together, which is the one-factor model."""

        params = (vol_short, vol_long, hump, decay, corr_decay)

        if not all(isfinite(x) and x >= 0.0 for x in params):
            raise FinError("LMM parameters must be finite and non-negative.")

        self.vol_short = vol_short
        self.vol_long = vol_long
        self.hump = hump
        self.decay = decay
        self.corr_decay = corr_decay

    ####################################################################################

    def fwd_vol(self, time_to_fix):
        """Instantaneous volatility of a forward this long before it fixes."""

        u = np.asarray(time_to_fix, dtype=float)
        return self.vol_long + (self.vol_short - self.vol_long + self.hump * u) * np.exp(-self.decay * u)

    ####################################################################################

    def correlation(self, fix_times: np.ndarray) -> np.ndarray:
        """Matrix of the correlations between the forwards fixing at these times."""

        t = np.asarray(fix_times, dtype=float)
        return np.exp(-self.corr_decay * np.abs(t[:, None] - t[None, :]))

    ####################################################################################

    def avg_covariance(self, fix_times: np.ndarray, t_exp: float) -> np.ndarray:
        """Covariance per year of the log forwards from today to t_exp, that is

            corr_ij / t_exp * integral of s(T_i - t) * s(T_j - t) dt, 0 < t < t_exp

        No forward can fix before t_exp."""

        t = np.asarray(fix_times, dtype=float)

        if t_exp < 0.0 or np.any(t < t_exp):
            raise FinError("Need 0 <= t_exp and no forward that fixes before t_exp.")

        vols = self.fwd_vol(t[:, None] - t_exp * _NODES)
        return self.correlation(t) * ((vols * _WEIGHTS) @ vols.T)

    ####################################################################################

    def caplet_vol(self, t_fix: float) -> float:
        """Black volatility of the caplet on the forward that fixes at t_fix."""

        return float(np.sqrt(self.avg_covariance([t_fix], t_fix)[0, 0]))

    ####################################################################################

    def swaption_vol(self, t_exp: float, fix_times: np.ndarray, float_leg_pvs: np.ndarray) -> float:
        """Black volatility of the swap rate from Rebonato's approximation.

        The swap rate S is sum(w_i * F_i) with w_i = tau_i * P(T_i+1) / annuity.
        With w_i fixed, F_i enters the volatility of S with the weight
        w_i * F_i / S. This is the share of period i in the value of the
        floating leg, so float_leg_pvs has the value of each floating payment."""

        pvs = np.asarray(float_leg_pvs, dtype=float)

        if len(pvs) != len(fix_times):
            raise FinError("Need one floating payment value per forward.")

        if len(pvs) == 0 or np.any(pvs <= 0.0):
            raise FinError("The lognormal LMM needs positive forward rates.")

        wts = pvs / pvs.sum()
        return float(np.sqrt(wts @ self.avg_covariance(fix_times, t_exp) @ wts))

    ####################################################################################

    def __repr__(self) -> str:
        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("VOL SHORT", self.vol_short)
        s += label_to_string("VOL LONG", self.vol_long)
        s += label_to_string("HUMP", self.hump)
        s += label_to_string("DECAY", self.decay)
        s += label_to_string("CORR DECAY", self.corr_decay)
        return s


########################################################################################
