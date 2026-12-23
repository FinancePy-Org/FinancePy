########################################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
########################################################################################

from typing import List

import numpy as np

from ...utils.date import Date
from ...utils.error import FinError
from ...utils.global_types import VolFuncTypes
from ...utils.global_vars import G_DAYS_IN_YEAR
from ...utils.helpers import check_argument_types, label_to_string
from .swaption_vol_surface import SwaptionVolSurface

########################################################################################


def _bracket(x: float, grid: np.ndarray):
    """Return the indices of the two grid points around x and the weight of
    the second one. Outside the grid the nearest point has all the weight."""

    if x <= grid[0]:
        return 0, 0, 0.0

    for i in range(1, len(grid)):
        if x <= grid[i]:
            return i - 1, i, (x - grid[i - 1]) / (grid[i] - grid[i - 1])

    return len(grid) - 1, len(grid) - 1, 0.0


########################################################################################


class SwaptionVolCube:
    """Swaption volatilities by option expiry, swap tenor and strike, with
    interpolation between the quotes.

    Swaption smiles are quoted at strikes relative to the forward swap rate F,
    which is different for each expiry and tenor. So the strikes of the cube
    are offsets K - F and it needs the forward swap rate of each expiry and
    tenor. The volatility at a strike K is found as follows:

        1. Interpolate F linearly in expiry and tenor, unless it is passed in.
           The offset is K - F.
        2. Read the smiles of the surrounding expiries and tenors at this
           offset, linearly in the vol or from a fitted function such as SABR.
        3. Interpolate their total variance, vol * vol * t, linearly in expiry
           and tenor and convert it back to a volatility.

    Outside the quotes the nearest expiry, tenor and offset is used. So the
    smiles are flat beyond the first and last offset, also with a fitted
    function, which SwaptionVolSurface extrapolates. The flat ends can add
    arbitrage, and neither they nor the quotes are checked for it.

    Black, shifted Black and Bachelier volatilities can all be stored. What
    comes out is of the type that was put in."""

    def __init__(
        self,
        anchor_dt: Date,
        expiry_dts: List[Date],
        swap_tenors: List[str],
        fwd_swap_rates: np.ndarray,
        strike_offsets: np.ndarray,
        vol_grid: np.ndarray,
        vol_func_type: VolFuncTypes | None = None,
    ) -> None:
        """Create the cube from the quotes. The forward swap rates are indexed
        by expiry and tenor, and the volatilities by expiry, tenor and strike
        offset. An offset of 0.01 is a strike 1% above the forward. Expiry
        dates can be made from tenors with anchor_dt.add_tenor(["3M", "1Y"]).

        Without a vol_func_type the cube returns the quotes exactly. With one,
        a SwaptionVolSurface is fitted for each swap tenor. How close it gets
        depends on the function, see check_calibration. The functions are for
        Black volatilities, so the strikes must be positive. For shifted Black
        volatilities add the shift to the forward swap rates and to the
        strikes that are looked up."""

        check_argument_types(self.__init__, locals())

        num_expiries = len(expiry_dts)
        num_tenors = len(swap_tenors)
        num_strikes = len(strike_offsets)

        if num_expiries == 0 or num_tenors == 0 or num_strikes == 0:
            raise FinError("Vol cube needs an expiry date, a swap tenor and a strike offset.")

        if fwd_swap_rates.shape != (num_expiries, num_tenors):
            raise FinError("Forward swap rates must be a grid of expiry dates by swap tenors.")

        if vol_grid.shape != (num_expiries, num_tenors, num_strikes):
            raise FinError("Vol grid must be a grid of expiry dates by swap tenors by strike offsets.")

        for expiry_dt in expiry_dts:
            if not isinstance(expiry_dt, Date):
                raise FinError("Expiry dates must all be Dates.")

        self._t_exp = np.array([(dt - anchor_dt) / G_DAYS_IN_YEAR for dt in expiry_dts])
        tenor_days = [dt - anchor_dt for dt in anchor_dt.add_tenor(swap_tenors)]

        if self._t_exp[0] <= 0.0 or np.any(np.diff(self._t_exp) <= 0.0):
            raise FinError("Expiry dates must be increasing and after the anchor date.")

        if tenor_days[0] <= 0 or np.any(np.diff(tenor_days) <= 0):
            raise FinError("Swap tenors must be positive and increasing.")

        if not np.all(np.isfinite(strike_offsets)):
            raise FinError("Strike offsets must all be numbers.")

        if np.any(np.diff(strike_offsets) <= 0.0):
            raise FinError("Strike offsets must be increasing.")

        if not np.all(np.isfinite(fwd_swap_rates)):
            raise FinError("Forward swap rates must all be numbers.")

        if not np.all(np.isfinite(vol_grid)) or np.any(vol_grid <= 0.0):
            raise FinError("Volatilities must all be positive numbers.")

        self.anchor_dt = anchor_dt
        self._expiry_dts = expiry_dts
        self._swap_tenors = swap_tenors
        self._fwd_swap_rates = fwd_swap_rates
        self._strike_offsets = strike_offsets
        self._vol_grid = vol_grid
        self._vol_func_type = vol_func_type
        self._surfaces = []

        if vol_func_type is not None:
            self._fit_surfaces()

    ####################################################################################

    def _fit_surfaces(self) -> None:
        """Fit a vol surface to the quotes of each swap tenor."""

        if np.min(self._fwd_swap_rates) + self._strike_offsets[0] <= 0.0:
            raise FinError("Strikes must be positive to fit a vol function.")

        for j in range(0, len(self._swap_tenors)):

            fwd_swap_rates = self._fwd_swap_rates[:, j]

            # First dimension is the strike, then the expiry date
            strike_grid = self._strike_offsets[:, None] + fwd_swap_rates[None, :]
            vol_grid = self._vol_grid[:, j, :].T

            surface = SwaptionVolSurface(
                self.anchor_dt,
                self._expiry_dts,
                fwd_swap_rates,
                strike_grid,
                vol_grid,
                self._vol_func_type,
            )
            self._surfaces.append(surface)

    ####################################################################################

    def _smile_vol(self, i: int, j: int, offset: float) -> float:
        """Volatility at a strike offset for expiry i and swap tenor j."""

        # The smile is flat beyond the first and last quoted offset
        offset = np.clip(offset, self._strike_offsets[0], self._strike_offsets[-1])

        if self._vol_func_type is None:
            return np.interp(offset, self._strike_offsets, self._vol_grid[i][j])

        k = self._fwd_swap_rates[i][j] + offset
        return self._surfaces[j].vol_from_strike_dt(k, self._expiry_dts[i])

    ####################################################################################

    def vol_from_strike_dt(
        self,
        k: float,
        expiry_dt: Date,
        maturity_dt: Date,
        fwd_swap_rate: float | None = None,
    ) -> float:
        """Interpolate the volatility for strike k of a swaption that expires
        on expiry_dt into a swap from expiry_dt to maturity_dt. If the forward
        swap rate of this swap is known, for example from a curve, it can be
        passed in. Otherwise it is interpolated between the quotes. If the
        forwards of the cube include a shift, k and this one need it too."""

        if expiry_dt < self.anchor_dt:
            raise FinError("Expiry date is before the anchor date.")

        if maturity_dt <= expiry_dt:
            raise FinError("Swap maturity date must be after the expiry date.")

        # The vol is flat before the first expiry and after the last one
        t_exp = (expiry_dt - self.anchor_dt) / G_DAYS_IN_YEAR
        t_exp = np.clip(t_exp, self._t_exp[0], self._t_exp[-1])

        # The quoted tenors are measured in days from this expiry date
        tenor_days = [dt - expiry_dt for dt in expiry_dt.add_tenor(self._swap_tenors)]

        i0, i1, w_exp = _bracket(t_exp, self._t_exp)
        j0, j1, w_tenor = _bracket(maturity_dt - expiry_dt, tenor_days)

        nodes = [
            (i0, j0, (1.0 - w_exp) * (1.0 - w_tenor)),
            (i0, j1, (1.0 - w_exp) * w_tenor),
            (i1, j0, w_exp * (1.0 - w_tenor)),
            (i1, j1, w_exp * w_tenor),
        ]

        if fwd_swap_rate is None:
            fwd_swap_rate = 0.0
            for i, j, weight in nodes:
                fwd_swap_rate += weight * self._fwd_swap_rates[i][j]

        offset = k - fwd_swap_rate

        variance = 0.0
        for i, j, weight in nodes:
            vol = self._smile_vol(i, j, offset)
            variance += weight * vol * vol * self._t_exp[i]

        return np.sqrt(variance / t_exp)

    ####################################################################################

    def vol_from_strike_tenor(self, k: float, expiry_tenor: str, swap_tenor: str) -> float:
        """Interpolate the volatility for strike k of a swaption given by
        tenors, for example "1Y" and "5Y" for a one year option on a five year
        swap. The dates are not adjusted to business days."""

        expiry_dt = self.anchor_dt.add_tenor(expiry_tenor)
        maturity_dt = expiry_dt.add_tenor(swap_tenor)
        return self.vol_from_strike_dt(k, expiry_dt, maturity_dt)

    ####################################################################################

    def check_calibration(self, verbose: bool, tol: float = 1e-6) -> float:
        """Return the largest absolute difference between the fitted vols and
        the quotes. It is zero without a vol function. If verbose, print the
        report of the vol surface of each swap tenor."""

        max_abs_diff = 0.0

        for j in range(0, len(self._surfaces)):

            if verbose:
                print("SWAP TENOR:", self._swap_tenors[j])

            abs_diff = self._surfaces[j].check_calibration(verbose, tol)
            max_abs_diff = max(max_abs_diff, abs_diff)

        return max_abs_diff

    ####################################################################################

    def __repr__(self) -> str:

        s = label_to_string("OBJECT TYPE", type(self).__name__)
        s += label_to_string("ANCHOR DATE", self.anchor_dt)
        s += label_to_string("VOL FUNCTION", self._vol_func_type)

        for i in range(0, len(self._expiry_dts)):

            s += "\n"
            s += label_to_string("EXPIRY DATE", self._expiry_dts[i])
            s += "TENOR  FWD RATE"

            for offset in self._strike_offsets:
                s += "%9.1fbp" % (offset * 10000.0)

            for j in range(0, len(self._swap_tenors)):

                s += "\n%5s %9.6f" % (self._swap_tenors[j], self._fwd_swap_rates[i][j])

                for vol in self._vol_grid[i][j]:
                    s += "%11.6f" % vol

            s += "\n"

        return s

    ####################################################################################

    def _print(self) -> None:
        """Print the quotes in the cube."""
        print(self)


########################################################################################
