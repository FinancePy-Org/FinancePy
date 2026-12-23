# ============================================================================
# FINANCEPY EXAMPLES - CommoditySwingOption
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.commodity.commodity_swing_option import CommoditySwingOption
from financepy.utils.date import Date
from financepy.utils.global_types import OptionTypes

# ============================================================================
# A gas contract: buy 10,000 units at 30 on any of the 90 days of the winter
# quarter, on at most 40 of them
# ============================================================================

value_dt = Date(1, 10, 2026)
exercise_dts = [Date(1, 1, 2027).add_days(i) for i in range(90)]

spot_price = 30.0
strike_price = 30.0

discount_curve = FlatDiscountCurve(value_dt, 0.04)
convenience_curve = FlatDiscountCurve(value_dt, 0.02)

model = BlackScholes(0.80)
mean_reversion = 4.0

swing_option = CommoditySwingOption(
    exercise_dts,
    strike_price,
    OptionTypes.EUROPEAN_CALL,
    max_exercises=40,
    volume=10000.0,
)

print(swing_option)

# ============================================================================
# The obligation to exercise a minimum number of times lowers the value
# ============================================================================

print(f"{'MIN EXERCISES':>14} {'VALUE':>14}")

for min_exercises in [0, 10, 20, 30, 40]:

    swing_option = CommoditySwingOption(
        exercise_dts,
        strike_price,
        OptionTypes.EUROPEAN_CALL,
        max_exercises=40,
        min_exercises=min_exercises,
        volume=10000.0,
    )

    value = swing_option.value(
        value_dt,
        spot_price,
        discount_curve,
        convenience_curve,
        model,
        mean_reversion,
    )

    print(f"{min_exercises:>14} {value:>14,.0f}")
