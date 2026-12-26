# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import numpy as np
import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.volatility.ibor_cap_vol_curve import IborCapVolCurve
from financepy.models.black import Black
from financepy.products.rates.ibor_cap_floor import IborCapFloor
from financepy.products.rates.ibor_lmm_products import IborLMMProducts, LMMModelTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import CapFloorTypes

########################################################################################

# Five years of quarterly forwards with a flat volatility, so that caps and
# floors can be compared with Black's formula.

START_DT = Date(1, 1, 2020)
MATURITY_DT = Date(1, 1, 2025)
NUM_FWDS = 20
VOL = 0.20
STRIKE = 0.05
NUM_PATHS = 50000

CURVE = FlatDiscountCurve(START_DT, 0.05, FrequencyTypes.QUARTERLY)
VOL_CURVE = IborCapVolCurve(
    START_DT,
    [START_DT.add_months(3 * i) for i in range(NUM_FWDS + 1)],
    DayCountTypes.ACT_ACT_ISDA,
    np.array([0.0] + [VOL] * NUM_FWDS),
)


def simulate_1f(lmm, curve=CURVE):
    lmm.simulate_1f(curve, VOL_CURVE, NUM_PATHS)


def simulate_mf(lmm, curve=CURVE):
    # Two factors which add up to the same variance as VOL
    lambdas = np.full((2, NUM_FWDS + 1), VOL / np.sqrt(2.0))
    lambdas[:, 0] = 0.0
    lmm.simulate_mf(curve, 2, lambdas, NUM_PATHS)


def simulate_nf(lmm, curve=CURVE):
    periods = np.arange(NUM_FWDS)
    corr_matrix = np.exp(-0.025 * np.abs(periods[:, None] - periods[None, :]))
    lmm.simulate_nf(
        curve, VOL_CURVE, corr_matrix, LMMModelTypes.FULL_N_FACTOR, NUM_PATHS
    )


SIMULATIONS = [simulate_1f, simulate_mf, simulate_nf]


@pytest.mark.parametrize("simulate", SIMULATIONS)
def test_cap_and_floor_agree_with_black(simulate):

    lmm = IborLMMProducts(START_DT, MATURITY_DT)
    simulate(lmm)
    assert lmm.fwds.shape == (NUM_PATHS, NUM_FWDS, NUM_FWDS)

    for cap_floor_type in (CapFloorTypes.CAP, CapFloorTypes.FLOOR):
        lmm_value = lmm.value_cap_floor(START_DT, MATURITY_DT, cap_floor_type, STRIKE)
        cap_floor = IborCapFloor(
            START_DT,
            MATURITY_DT,
            cap_floor_type,
            STRIKE,
            freq_type=FrequencyTypes.QUARTERLY,
            accrual_dc_type=DayCountTypes.THIRTY_E_360,
        )
        black_value = cap_floor.value(START_DT, CURVE, Black(VOL))
        assert lmm_value == pytest.approx(black_value, rel=0.01)


def test_cap_shorter_than_the_grid():

    lmm = IborLMMProducts(START_DT, MATURITY_DT)
    simulate_1f(lmm)

    value = lmm.value_cap_floor(START_DT, Date(1, 1, 2022), CapFloorTypes.CAP, STRIKE)
    cap = IborCapFloor(
        START_DT,
        Date(1, 1, 2022),
        CapFloorTypes.CAP,
        STRIKE,
        freq_type=FrequencyTypes.QUARTERLY,
        accrual_dc_type=DayCountTypes.THIRTY_E_360,
    )
    assert value == pytest.approx(cap.value(START_DT, CURVE, Black(VOL)), rel=0.01)


@pytest.mark.parametrize("simulate", SIMULATIONS)
def test_curve_must_start_on_the_settlement_date(simulate):

    curve = FlatDiscountCurve(Date(2, 1, 2020), 0.05, FrequencyTypes.QUARTERLY)
    with pytest.raises(FinError):
        simulate(IborLMMProducts(START_DT, MATURITY_DT), curve)


########################################################################################
