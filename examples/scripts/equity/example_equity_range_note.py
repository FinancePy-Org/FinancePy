# ============================================================================
# FINANCEPY EXAMPLES - EquityRangeNote
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# Demonstrates:
#   * a two-year quarterly note with a coupon of 8% that accrues only on the
#     business days on which the stock is between 90 and 115
#   * how the value changes with volatility, next to the same note without a
#     range (a fixed coupon bond)
#   * a valuation inside a coupon period, which needs the past fixings
#
# The notes are valued under Black-Scholes with one flat volatility.
# ============================================================================

from financepy.utils.date import Date
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.calendar import CalendarTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_range_note import EquityRangeNote

start_dt = Date(1, 2, 2021)
maturity_dt = Date(1, 2, 2023)
stock_price = 100.0
discount_curve = FlatDiscountCurve(start_dt, 0.05)
dividend_curve = FlatDiscountCurve(start_dt, 0.02)


def make_note(lower_bound, upper_bound):
    return EquityRangeNote(
        start_dt,
        maturity_dt,
        FrequencyTypes.QUARTERLY,
        coupon=0.08,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        notional=1_000_000.0,
        calendar_type=CalendarTypes.NEW_YORK,
    )


range_note = make_note(90.0, 115.0)
fixed_note = make_note(None, None)

print(range_note)

fixed_value = fixed_note.value(start_dt, stock_price, discount_curve, dividend_curve, BlackScholes(0.25))
print(f"Always in range       value {fixed_value:12,.2f}")

for vol in [0.10, 0.25, 0.40]:
    model = BlackScholes(vol)
    value = range_note.value(start_dt, stock_price, discount_curve, dividend_curve, model)
    delta = range_note.delta(start_dt, stock_price, discount_curve, dividend_curve, model)
    print(f"Range 90-115 vol {vol:.0%}  value {value:12,.2f}  delta {delta:10,.2f}")

# Two weeks later the stock prices fixed so far are needed. Made-up prices.
value_dt = Date(16, 2, 2021)
past_dts = [dt for dt in range_note.observation_dts[0] if dt < value_dt]
past_fixings = {dt: 100.0 + i for i, dt in enumerate(past_dts)}

value = range_note.value(
    value_dt,
    108.0,
    FlatDiscountCurve(value_dt, 0.05),
    FlatDiscountCurve(value_dt, 0.02),
    BlackScholes(0.25),
    past_fixings=past_fixings,
)
print(f"On {value_dt} after {len(past_dts)} fixings, value {value:12,.2f}")
