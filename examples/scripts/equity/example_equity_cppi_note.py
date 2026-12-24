# ============================================================================
# FINANCEPY EXAMPLES - EquityCPPINote
# ============================================================================
#
# Copyright (C) 2018-2026 Dominic O'Kane
#
# Demonstrates:
#   * a five-year note on a CPPI portfolio that guarantees its notional
#   * how the value of the guarantee depends on the multiplier and on how
#     often the portfolio is rebalanced
#   * a valuation between two rebalancing dates, which needs the value of the
#     stock that the portfolio holds
#
# The note is valued under Black-Scholes. The stock has no jumps, so the portfolio
# only falls below its floor because it is not rebalanced all the time.
# ============================================================================

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_cppi_note import EquityCPPINote
from financepy.utils.date import Date, date_range
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.schedule import Schedule

start_dt = Date(3, 2, 2020)
maturity_dt = Date(3, 2, 2025)
notional = 1_000_000.0

discount_curve = FlatDiscountCurve(start_dt, 0.03)
model = BlackScholes(0.25)

quarterly_dts = Schedule(start_dt, maturity_dt, FrequencyTypes.QUARTERLY).generate()
monthly_dts = Schedule(start_dt, maturity_dt, FrequencyTypes.MONTHLY).generate()
weekly_dts = date_range(start_dt, maturity_dt, "1W")

note = EquityCPPINote(monthly_dts, multiplier=5.0, notional=notional)

print(note)

# ============================================================================
# The whole notional is invested on the start date. What the note is worth
# above it is the value of the guarantee.
# ============================================================================

print(f"\n{'REBALANCED':>12} {'MULTIPLIER':>12} {'VALUE':>14} {'GUARANTEE':>12} {'STD ERR':>10}")

for name, dts in [("quarterly", quarterly_dts), ("monthly", monthly_dts), ("weekly", weekly_dts)]:

    for multiplier in [3.0, 5.0, 7.0]:

        note = EquityCPPINote(dts, multiplier, notional=notional)
        result = note.value_mc(start_dt, notional, discount_curve, model)
        guarantee_value = result.value - notional

        print(
            f"{name:>12} {multiplier:>12.1f} {result.value:>14,.2f} "
            f"{guarantee_value:>12,.2f} {result.std_err:>10,.2f}"
        )

# ============================================================================
# Ten days after a rebalancing date the portfolio is worth 950,000, of which
# 400,000 is in the stock
# ============================================================================

value_dt = monthly_dts[12].add_days(10)

note = EquityCPPINote(monthly_dts, multiplier=5.0, notional=notional)
result = note.value_mc(value_dt, 950_000.0, discount_curve, model, stock_value=400_000.0)

print(f"\nOn {value_dt} the note is worth {result.value:,.2f}")
