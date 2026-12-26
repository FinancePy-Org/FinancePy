# ============================================================================
# FINANCEPY EXAMPLES - IborSwapCVA
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# Demonstrates:
#   * the credit valuation adjustment (CVA) of a three-year swap, period by
#     period: probability of default times the value of a swaption
#   * the CVA against a counterparty with a CDS curve
#   * what a finer grid adds if the legs pay at different frequencies
#
# One swap, unilateral, no netting, collateral or wrong-way risk.
# ============================================================================

from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import SwapTypes
from financepy.market.curves.cds_curve import CDSCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black import Black
from financepy.products.credit.cds import CDS
from financepy.products.rates.ibor_swap import IborSwap
from financepy.products.rates.ibor_swap_cva import IborSwapCVA

value_dt = Date(3, 2, 2025)
recovery_rate = 0.40
model = Black(0.20)
discount_curve = FlatDiscountCurve(value_dt, 0.03, FrequencyTypes.ANNUAL)


def make_swap(fixed_leg_type):
    return IborSwap(
        value_dt,
        "3Y",
        fixed_leg_type,
        0.03,
        FrequencyTypes.ANNUAL,
        DayCountTypes.THIRTY_E_360,
        notional=1_000_000.0,
        float_freq_type=FrequencyTypes.QUARTERLY,
    )


########################################################################################
# Period by period with a hazard rate of 2%
########################################################################################

# A flat curve of 2% is used as the survival curve exp(-0.02 t)
survival_curve = FlatDiscountCurve(value_dt, 0.02)

payer_cva = IborSwapCVA(make_swap(SwapTypes.PAY), recovery_rate)
exposure_dts, exposures = payer_cva.expected_exposures(value_dt, discount_curve, model)

print("DATE          DEFAULT PROB     SWAPTION       LOSS")
prev_q = 1.0
for dt, exposure in zip(exposure_dts, exposures):
    q = survival_curve.survival_prob(dt)
    loss = (1.0 - recovery_rate) * (prev_q - q) * exposure
    print(f"{dt}   {prev_q - q:12.7f} {exposure:12,.2f} {loss:10,.2f}")
    prev_q = q

print(f"CVA of the payer swap {payer_cva.value(value_dt, discount_curve, survival_curve, model):10,.2f}")

########################################################################################
# A counterparty with a CDS curve
########################################################################################

cds_contracts = [
    CDS(value_dt, "1Y", 0.0100),
    CDS(value_dt, "3Y", 0.0150),
    CDS(value_dt, "5Y", 0.0200),
]
cds_curve = CDSCurve(value_dt, cds_contracts, discount_curve, recovery_rate)

print(f"With the CDS curve    {payer_cva.value(value_dt, discount_curve, cds_curve, model):10,.2f}")

########################################################################################
# The fixed leg pays every year and the floating leg every quarter. Between the
# fixed payments the payer owes an accrued coupon, which lowers the exposure of
# the payer and raises the exposure of the receiver.
########################################################################################

print("\nGRID             PAYER   RECEIVER")
for freq_type in [FrequencyTypes.ANNUAL, FrequencyTypes.SEMI_ANNUAL, FrequencyTypes.QUARTERLY]:
    values = [
        IborSwapCVA(make_swap(leg_type), recovery_rate, freq_type).value(
            value_dt, discount_curve, survival_curve, model
        )
        for leg_type in [SwapTypes.PAY, SwapTypes.RECEIVE]
    ]
    print(f"{freq_type.name:12s} {values[0]:9,.2f}  {values[1]:9,.2f}")
