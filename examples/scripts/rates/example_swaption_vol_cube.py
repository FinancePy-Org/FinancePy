# ============================================================================
# FINANCEPY EXAMPLES - SwaptionVolCube
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# Demonstrates:
#   * a cube of Black volatilities by option expiry, swap tenor and strike,
#     quoted at strikes relative to the forward swap rate
#   * the volatility and the price of a swaption between the quotes
#   * the same quotes with a SABR smile fitted to each expiry and tenor
#
# The volatilities are made up.
# ============================================================================

import numpy as np

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.swaption_vol_cube import SwaptionVolCube
from financepy.models.black import Black
from financepy.products.rates.ibor_swap import IborSwap
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes, VolFuncTypes

value_dt = Date(16, 1, 2026)
discount_curve = FlatDiscountCurve(value_dt, 0.035)

fixed_freq_type = FrequencyTypes.ANNUAL
fixed_dc_type = DayCountTypes.THIRTY_E_360

########################################################################################
# The quotes
########################################################################################

expiry_dts = value_dt.add_tenor(["3M", "1Y", "5Y"])
swap_tenors = ["2Y", "5Y", "10Y"]
strike_offsets = np.array([-100.0, -50.0, 0.0, 50.0, 100.0]) / 10000.0

# First dimension is the expiry date, then the swap tenor and the strike offset
vol_grid = np.array(
    [
        [
            [37.0, 32.4, 30.0, 30.3, 31.9],
            [34.6, 30.5, 28.4, 28.6, 30.0],
            [32.1, 28.4, 26.5, 26.6, 27.8],
        ],
        [
            [35.2, 31.2, 29.0, 28.7, 29.5],
            [33.0, 29.4, 27.4, 27.1, 27.8],
            [30.7, 27.4, 25.6, 25.3, 25.9],
        ],
        [
            [29.8, 26.8, 25.0, 24.3, 24.3],
            [28.6, 25.8, 24.1, 23.4, 23.4],
            [27.2, 24.6, 23.0, 22.3, 22.3],
        ],
    ]
)
vol_grid = vol_grid / 100.0

# The strikes are relative to the forward swap rates, which come from the curve
fwd_swap_rates = np.zeros((len(expiry_dts), len(swap_tenors)))

for i, expiry_dt in enumerate(expiry_dts):
    for j, swap_tenor in enumerate(swap_tenors):
        swap = IborSwap(expiry_dt, swap_tenor, SwapTypes.PAY, 0.0, fixed_freq_type, fixed_dc_type)
        fwd_swap_rates[i][j] = swap.swap_rate(value_dt, discount_curve)

vol_cube = SwaptionVolCube(value_dt, expiry_dts, swap_tenors, fwd_swap_rates, strike_offsets, vol_grid)

print(vol_cube)

########################################################################################
# A 2Y option on a 7Y swap, which is not quoted
########################################################################################

sabr_cube = SwaptionVolCube(
    value_dt,
    expiry_dts,
    swap_tenors,
    fwd_swap_rates,
    strike_offsets,
    vol_grid,
    VolFuncTypes.SABR_BETA_HALF,
)

exercise_dt = value_dt.add_tenor("2Y")
maturity_dt = exercise_dt.add_tenor("7Y")

print("STRIKE  LINEAR VOL     VALUE    SABR VOL     VALUE")

for strike in [0.0275, 0.0325, 0.0375, 0.0425]:

    swaption = IborSwaption(
        value_dt,
        exercise_dt,
        maturity_dt,
        SwapTypes.PAY,
        strike,
        fixed_freq_type,
        fixed_dc_type,
    )

    vol = vol_cube.vol_from_strike_dt(strike, exercise_dt, maturity_dt)
    value = swaption.value(value_dt, discount_curve, Black(vol))

    sabr_vol = sabr_cube.vol_from_strike_dt(strike, exercise_dt, maturity_dt)
    sabr_value = swaption.value(value_dt, discount_curve, Black(sabr_vol))

    print("%6.4f %10.4f%% %10.2f %9.4f%% %10.2f" % (strike, vol * 100.0, value, sabr_vol * 100.0, sabr_value))
