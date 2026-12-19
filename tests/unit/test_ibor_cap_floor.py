# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest

from financepy.models.hw_tree import HWTree
from financepy.models.sabr_shifted import SABRShifted
from financepy.models.sabr import SABR
from financepy.models.black_shifted import BlackShifted
from financepy.models.bachelier import Bachelier
from financepy.models.black import Black
from financepy.utils.global_types import SwapTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCount, DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.market.curves.ibor_single_curve import IborSingleCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.utils.error import FinError
from financepy.products.rates.ibor_deposit import IborDeposit
from financepy.products.rates.ibor_swap import IborSwap
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.utils.global_types import CapFloorTypes

########################################################################################


def build_curve(value_dt):

    depo_basis = DayCountTypes.THIRTY_E_360_ISDA
    depos = []

    spot_days = 0
    settle_dt = value_dt.add_weekdays(spot_days)
    deposit_rate = 0.05

    depo1 = IborDeposit(settle_dt, "1M", deposit_rate, depo_basis)
    depo2 = IborDeposit(settle_dt, "3M", deposit_rate, depo_basis)
    depo3 = IborDeposit(settle_dt, "6M", deposit_rate, depo_basis)

    depos.append(depo1)
    depos.append(depo2)
    depos.append(depo3)

    fras = []

    swaps = []
    fixed_basis = DayCountTypes.ACT_365F
    fixed_freq = FrequencyTypes.SEMI_ANNUAL
    fixed_leg_type = SwapTypes.PAY

    swap_rate = 0.05
    swap1 = IborSwap(
        settle_dt, "1Y", fixed_leg_type, swap_rate, fixed_freq, fixed_basis
    )
    swap2 = IborSwap(
        settle_dt, "3Y", fixed_leg_type, swap_rate, fixed_freq, fixed_basis
    )
    swap3 = IborSwap(
        settle_dt, "5Y", fixed_leg_type, swap_rate, fixed_freq, fixed_basis
    )

    swaps.append(swap1)
    swaps.append(swap2)
    swaps.append(swap3)

    libor_curve = IborSingleCurve(value_dt, depos, fras, swaps)

    return libor_curve


today_date = Date(20, 6, 2019)
value_dt = today_date
start_dt = today_date.add_weekdays(2)
maturity_dt = start_dt.add_tenor("1Y")
libor_curve = build_curve(today_date)

model1 = Black(0.20)
model2 = BlackShifted(0.25, 0.0)
model3 = SABR(0.013, 0.5, 0.5, 0.5)
model4 = SABRShifted(0.013, 0.5, 0.5, 0.5, -0.008)
model5 = HWTree(0.30, 0.01)
model6 = Bachelier(0.01)

########################################################################################


def test_cap():

    cap_floor_type = CapFloorTypes.CAP

    k = 0.02
    capfloor = IborCapFloor(start_dt, maturity_dt, cap_floor_type, k)
    cvalue1 = capfloor.value(value_dt, libor_curve, model1)
    cvalue2 = capfloor.value(value_dt, libor_curve, model2)
    cvalue3 = capfloor.value(value_dt, libor_curve, model3)
    cvalue4 = capfloor.value(value_dt, libor_curve, model4)
    cvalue5 = capfloor.value(value_dt, libor_curve, model5)
    cvalue6 = capfloor.value(value_dt, libor_curve, model6)
    assert round(cvalue1, 3) == 28889.475
    assert round(cvalue2, 3) == 28889.479
    assert round(cvalue3, 3) == 28889.475
    assert round(cvalue4, 3) == 28889.475
    assert round(cvalue5, 3) == 80314.608
    assert round(cvalue6, 3) == 28889.621

    k = 0.05
    capfloor = IborCapFloor(start_dt, maturity_dt, cap_floor_type, k)
    cvalue1 = capfloor.value(value_dt, libor_curve, model1)
    cvalue2 = capfloor.value(value_dt, libor_curve, model2)
    cvalue3 = capfloor.value(value_dt, libor_curve, model3)
    cvalue4 = capfloor.value(value_dt, libor_curve, model4)
    cvalue5 = capfloor.value(value_dt, libor_curve, model5)
    cvalue6 = capfloor.value(value_dt, libor_curve, model6)
    assert round(cvalue1, 0) == 2025
    assert round(cvalue2, 0) == 2550
    assert round(cvalue3, 0) == 547
    assert round(cvalue4, 0) == 497
    assert round(cvalue5, 0) == 64095
    assert round(cvalue6, 0) == 2030

    k = 0.08
    capfloor = IborCapFloor(start_dt, maturity_dt, cap_floor_type, k)
    cvalue1 = capfloor.value(value_dt, libor_curve, model1)
    cvalue2 = capfloor.value(value_dt, libor_curve, model2)
    cvalue3 = capfloor.value(value_dt, libor_curve, model3)
    cvalue4 = capfloor.value(value_dt, libor_curve, model4)
    cvalue5 = capfloor.value(value_dt, libor_curve, model5)
    cvalue6 = capfloor.value(value_dt, libor_curve, model6)

    assert round(cvalue1, 4) == 3.3478
    assert round(cvalue2, 4) == 22.5901
    assert round(cvalue3, 4) == 0.0026
    assert round(cvalue4, 4) == 0.0013
    assert round(cvalue5, 0) == 51739
    assert round(cvalue6, 4) == 0.1763


########################################################################################


def test_floor():

    cap_floor_type = CapFloorTypes.FLOOR

    k = 0.02
    capfloor = IborCapFloor(start_dt, maturity_dt, cap_floor_type, k)
    cvalue1 = capfloor.value(value_dt, libor_curve, model1)
    cvalue2 = capfloor.value(value_dt, libor_curve, model2)
    cvalue3 = capfloor.value(value_dt, libor_curve, model3)
    cvalue4 = capfloor.value(value_dt, libor_curve, model4)
    cvalue5 = capfloor.value(value_dt, libor_curve, model5)
    cvalue6 = capfloor.value(value_dt, libor_curve, model6)
    assert round(cvalue1, 4) == 0.0
    assert round(cvalue2, 4) == 0.0043
    assert round(cvalue3, 4) == 0.0
    assert round(cvalue4, 4) == 0.0
    assert round(cvalue5, 0) == 51425
    assert round(cvalue6, 4) == 0.1465

    k = 0.05
    capfloor = IborCapFloor(start_dt, maturity_dt, cap_floor_type, k)
    cvalue1 = capfloor.value(value_dt, libor_curve, model1)
    cvalue2 = capfloor.value(value_dt, libor_curve, model2)
    cvalue3 = capfloor.value(value_dt, libor_curve, model3)
    cvalue4 = capfloor.value(value_dt, libor_curve, model4)
    cvalue5 = capfloor.value(value_dt, libor_curve, model5)
    cvalue6 = capfloor.value(value_dt, libor_curve, model6)
    assert round(cvalue1, 0) == 2209
    assert round(cvalue2, 0) == 2735
    assert round(cvalue3, 0) == 732
    assert round(cvalue4, 0) == 681
    assert round(cvalue5, 0) == 64279
    assert round(cvalue6, 0) == 2214

    k = 0.08
    capfloor = IborCapFloor(start_dt, maturity_dt, cap_floor_type, k)
    cvalue1 = capfloor.value(value_dt, libor_curve, model1)
    cvalue2 = capfloor.value(value_dt, libor_curve, model2)
    cvalue3 = capfloor.value(value_dt, libor_curve, model3)
    cvalue4 = capfloor.value(value_dt, libor_curve, model4)
    cvalue5 = capfloor.value(value_dt, libor_curve, model5)
    cvalue6 = capfloor.value(value_dt, libor_curve, model6)
    assert round(cvalue1, 0) == 29261
    assert round(cvalue2, 0) == 29281
    assert round(cvalue3, 0) == 29258
    assert round(cvalue4, 0) == 29258
    assert round(cvalue5, 0) == 80997
    assert round(cvalue6, 0) == 29258


@pytest.mark.parametrize(
    "model",
    [BlackShifted(0.25, 0.02), SABRShifted(0.013, 0.5, 0.5, 0.5, 0.02)],
    ids=["black_shifted", "sabr_shifted"],
)
def test_shifted_models_value_negative_strike(model):
    # Cap minus floor must equal the strip of forward payoffs fwd - k
    k = -0.005
    cap = IborCapFloor(start_dt, maturity_dt, CapFloorTypes.CAP, k)
    floor = IborCapFloor(start_dt, maturity_dt, CapFloorTypes.FLOOR, k)
    cap_minus_floor = cap.value(value_dt, libor_curve, model) - floor.value(
        value_dt, libor_curve, model
    )

    dc = DayCount(cap.accrual_dc_type)
    dts = cap.caplet_floorlet_dates
    strip = sum(
        libor_curve.df(e)
        * dc.year_frac(s, e)[0]
        * (libor_curve.fwd_rate(s, e, cap.accrual_dc_type) - k)
        for s, e in zip(dts[:-1], dts[1:])
    )
    assert cap_minus_floor == pytest.approx(strip * cap.notional, rel=1e-9)

########################################################################################


def test_mid_period_valuation_asks_for_the_last_fixing():
    """A cap valued inside an accrual period needs the rate that already fixed.

    The caplet that has started fixing is priced from the rate fixed at its
    start, which a curve anchored on the valuation date cannot supply, so the
    error should say what to pass rather than coming from inside the curve.
    """

    start_dt = Date(1, 1, 2026)
    maturity_dt = Date(1, 1, 2031)
    value_dt = Date(15, 12, 2027)
    curve = FlatDiscountCurve(value_dt, 0.03)

    cap = IborCapFloor(
        start_dt,
        maturity_dt,
        CapFloorTypes.CAP,
        0.03,
        freq_type=FrequencyTypes.SEMI_ANNUAL,
        accrual_dc_type=DayCountTypes.ACT_360,
    )

    with pytest.raises(FinError, match="Pass last_fixing"):
        cap.value(value_dt, curve, Black(0.20))

    # A valuation date on a fixing date is priced from the curve as before.
    for fixing_dt, expected in (
        (Date(1, 1, 2026), 14489.38),
        (Date(1, 7, 2026), 12346.69),
        (Date(3, 1, 2028), 6468.80),
        (Date(1, 1, 2030), 787.45),
    ):
        fixing_curve = FlatDiscountCurve(fixing_dt, 0.03)
        assert cap.value(fixing_dt, fixing_curve, Black(0.20)) == pytest.approx(
            expected, abs=0.01
        )

    fixed_cap = IborCapFloor(
        start_dt,
        maturity_dt,
        CapFloorTypes.CAP,
        0.03,
        last_fixing=0.031,
        freq_type=FrequencyTypes.SEMI_ANNUAL,
        accrual_dc_type=DayCountTypes.ACT_360,
    )

    assert fixed_cap.value(value_dt, curve, Black(0.20)) == pytest.approx(7334.32, abs=0.01)
