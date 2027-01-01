# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
from typing import Any, Union
from numba import njit
from scipy.optimize import brentq, minimize

from ..utils.global_types import OptionTypes
from ..utils.error import FinError
from ..utils.math import normcdf
from ..utils.helpers import label_to_string

# TODO: Should I merge this with SABR ?

########################################################################################


@njit(fastmath=True, cache=True)
def _x(rho: float, z: float) -> float:
    """Return function x used in Hagan's 2002 SABR lognormal vol expansion."""
    root = (1.0 - 2.0 * rho * z + z**2) ** 0.5

    # Below rho the sum root + z - rho cancels and can round to zero or
    # less, so use the equal form (1 - rho^2) / (root - z + rho) there
    if z < rho:
        a = (1.0 - rho * rho) / (root - z + rho)
    else:
        a = root + z - rho

    b = 1.0 - rho
    return np.log(a / b)


########################################################################################


@njit(fastmath=True, cache=True)
def vol_function_shifted_sabr(
    params: np.ndarray,
    f: float,
    k: float,
    t: float
) -> float:
    """Black volatility implied by SABR model."""

    alpha = params[0]
    beta = params[1]
    rho = params[2]
    nu = params[3]
    shift = params[4]

    f = f + shift
    k = k + shift

    alpha = max(alpha, 1e-10)

    # Negative strikes or forwards
    if k <= 0:
        raise FinError("Strike must be positive")

    if f <= 0:
        raise FinError("Forward must be positive")

    logfk = np.log(f / k)
    b = 1.0 - beta
    fkb = (f * k) ** b
    a = b**2 * alpha**2 / (24.0 * fkb)
    g = 0.25 * rho * beta * nu * alpha / fkb**0.5
    c = (2.0 - 3.0 * rho**2.0) * nu**2.0 / 24
    d = fkb**0.5
    v = b**2 * logfk**2 / 24.0
    w = b**4 * logfk**4 / 1920.0
    z = nu * fkb**0.5 * logfk / alpha

    eps = 1e-07

    if abs(z) > eps:
        vz = alpha * z * (1.0 + (a + g + c) * t) / (d * (1.0 + v + w) * _x(rho, z))
        return vz

    v0 = alpha * (1.0 + (a + g + c) * t) / (d * (1.0 + v + w))
    return v0


########################################################################################


class SABRShifted:
    """SABR - Shifted Stochastic alpha beta rho model by Hagan et al. is a
    stochastic volatility model where alpha controls the implied volatility,
    beta is the exponent on the the underlying asset's process so beta = 0
    is normal and beta = 1 is lognormal, rho is the correlation between the
    underlying and the volatility process. The shift allows negative rates."""

    ####################################################################################

    def __init__(
        self,
        alpha: float,
        beta: float,
        rho: float,
        nu: float,
        shift: float
    ) -> None:
        """Create SABRShifted with all of the model parameters. We
        also provide functions below to assist with the calibration of the
        value of alpha."""

        self._alpha = alpha
        self._beta = beta
        self._rho = rho
        self._nu = nu
        self._shift = shift

    ####################################################################################

    def black_vol(
        self,
        f: Union[float, np.ndarray],
        k: Union[float, np.ndarray],
        t: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Black volatility from SABR model using Hagan et al. approx."""

        params = np.array([self._alpha, self._beta, self._rho, self._nu, self._shift])

        is_array = (
            isinstance(f, np.ndarray)
            or isinstance(k, np.ndarray)
            or isinstance(t, np.ndarray)
        )

        if is_array:
            try:
                f_arr, k_arr, t_arr = np.broadcast_arrays(
                    np.asarray(f, dtype=float),
                    np.asarray(k, dtype=float),
                    np.asarray(t, dtype=float),
                )
            except ValueError as exc:
                raise FinError(
                    "Forward, strike, and time arrays must have broadcast-compatible shapes."
                ) from exc

            f_flat = f_arr.ravel()
            k_flat = k_arr.ravel()
            t_flat = t_arr.ravel()
            n = len(f_flat)
            vols = np.empty(n, dtype=float)

            for i in range(0, n):
                vols[i] = vol_function_shifted_sabr(
                    params, float(f_flat[i]), float(k_flat[i]), float(t_flat[i])
                )

            return vols.reshape(f_arr.shape)

        v = vol_function_shifted_sabr(params, f, k, t)
        return v

    ####################################################################################

    def black_vol_with_alpha(
        self,
        alpha: np.ndarray,
        f: float,
        k: float,
        t: float
    ) -> float:

        self._alpha = alpha[0]
        black_vol = self.black_vol(f, k, t)
        return black_vol

    ####################################################################################

    def value(
        self,
        forward_rate: float,
        strike_rate: float,
        time_to_expiry: float,
        df: float,
        call_or_put: Any
    ) -> float:
        """Price an option using Black's model which values in the forward
        measure following a change of measure."""

        t = time_to_expiry
        sqrt_t = np.sqrt(t)
        vol = self.black_vol(forward_rate, strike_rate, t)

        # The SABR vol is the lognormal vol of the shifted rate
        f = forward_rate + self._shift
        k = strike_rate + self._shift

        d1 = (np.log(f / k) + vol * vol * t / 2) / (vol * sqrt_t)
        d2 = d1 - vol * sqrt_t

        if call_or_put == OptionTypes.EUROPEAN_CALL:
            return df * (f * normcdf(d1) - k * normcdf(d2))
        elif call_or_put == OptionTypes.EUROPEAN_PUT:
            return df * (k * normcdf(-d2) - f * normcdf(-d1))

        raise FinError("Option type must be a European Call(C) or Put(P)")

    ####################################################################################

    def set_alpha_from_black_vol(
        self,
        black_vol: float,
        forward: float,
        strike: float,
        time_to_expiry: float
    ) -> None:
        """Estimate the value of the alpha coefficient of the SABR model
        by solving for the value of alpha that makes the SABR black vol equal
        to the input black vol. This uses a numerical 1D solver."""

        t_exp = time_to_expiry
        f = forward
        k = strike

        if black_vol <= 0.0:
            raise FinError("Black volatility must be positive")

        if f == k:
            self.set_alpha_from_atm_black_vol(black_vol, k, t_exp)
            return

        # Seed from the ATM alpha at the strike, falling back to the linear term
        try:
            self.set_alpha_from_atm_black_vol(black_vol, strike, time_to_expiry)
        except FinError:
            # No alpha gives this ATM vol, so start from the alpha that solves
            # the ATM equation without its alpha^2 and alpha^3 terms
            nu_term = 1.0 + (2.0 - 3.0 * self._rho**2) * self._nu**2 * t_exp / 24.0
            if nu_term <= 0.0:
                nu_term = 1.0
            self._alpha = black_vol * (strike + self._shift) ** (1.0 - self._beta) / nu_term

        init_alpha = max(float(self._alpha), 1e-10)

        def vol_diff(a):
            params = np.array([a, self._beta, self._rho, self._nu, self._shift])
            vol = vol_function_shifted_sabr(params, f, k, t_exp)
            return vol - black_vol

        d_init = vol_diff(init_alpha)

        if abs(d_init) < 1e-12:
            self._alpha = init_alpha
            return

        lo = init_alpha
        hi = init_alpha
        d_lo = d_init
        d_hi = d_init

        if d_lo > 0.0:
            cur = lo
            for _ in range(0, 60):
                nxt = cur * 0.5
                if nxt <= 1e-10:
                    lo = 1e-10
                    d_lo = vol_diff(lo)
                    break
                cur = nxt
                d_cur = vol_diff(cur)
                if d_cur <= 0.0:
                    lo = cur
                    d_lo = d_cur
                    hi = cur * 2.0
                    d_hi = vol_diff(hi)
                    break
                lo = cur
                d_lo = d_cur
        else:
            cur = hi
            for _ in range(0, 60):
                nxt = cur * 2.0
                if nxt > 1e8:
                    break
                cur = nxt
                d_cur = vol_diff(cur)
                if d_cur >= 0.0:
                    hi = cur
                    d_hi = d_cur
                    break
                lo = cur
                d_lo = d_cur

        if d_lo * d_hi <= 0.0 and lo < hi:
            alpha = brentq(vol_diff, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
        else:
            def sq_err(x):
                err = vol_diff(float(x[0]))
                return err * err

            bnds = ((1e-10, None),)
            results = minimize(sq_err, [init_alpha], method="L-BFGS-B", bounds=bnds, tol=1e-12)
            alpha = float(results.x[0])

        self._alpha = alpha

    ####################################################################################

    def set_alpha_from_atm_black_vol(
        self,
        black_vol: float,
        atm_strike: float,
        time_to_expiry: float
    ) -> None:
        """We solve cubic equation for the unknown variable alpha for the
        special ATM case of the strike equalling the forward following Hagan
        and al. equation (3.3). We take the smallest real root as the preferred
        solution. This is useful for calibrating the model when beta has been
        chosen."""

        # For shifted SABR
        atm_strike = atm_strike + self._shift

        beta = self._beta
        rho = self._rho
        nu = self._nu
        t_exp = time_to_expiry
        k = atm_strike

        coeff0 = -black_vol * (k ** (1.0 - self._beta))
        coeff1 = 1.0 + ((2.0 - 3.0 * rho**2) / 24.0) * (nu**2) * t_exp
        coeff2 = (rho * beta * nu * t_exp) / (4.0 * (k ** (1.0 - beta)))
        coeff3 = (((1.0 - beta) ** 2) * t_exp) / (24.0 * (k ** (2.0 - 2.0 * beta)))
        coeffs = [coeff3, coeff2, coeff1, coeff0]
        roots = np.roots(coeffs)

        # Selecting the smallest positive real root. The cubic may also have
        # a pair of complex roots, and their real part does not solve it
        alpha_roots = [r.real for r in roots if abs(r.imag) <= 1e-10 * abs(r) and r.real > 0]

        if len(alpha_roots) == 0:
            raise FinError("No positive alpha gives this ATM volatility")

        alpha = np.min(alpha_roots)
        self._alpha = alpha

    ####################################################################################

    def __repr__(self) -> str:
        """Return string with class details."""

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("ALPHA", self._alpha)
        s += label_to_string("BETA", self._beta)
        s += label_to_string("NU", self._nu)
        s += label_to_string("RHO", self._rho)
        s += label_to_string("SHIFT", self._shift)
        return s
