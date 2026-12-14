import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_fixed_lookback_option import EquityFixedLookbackOption
from financepy.products.fx.fx_fixed_lookback_option import FXFixedLookbackOption
from financepy.utils.date import Date
from financepy.utils.global_types import OptionTypes

# An expiry shorter than one step (here one day at 252 steps a year) must still
# get one Monte Carlo step, as the floating lookbacks already do.

VALUE_DT = Date(1, 1, 2025)
SPOT = 100.0
VOL = 0.2

# (option type, strike, running extreme)
CASES = [
    (OptionTypes.EUROPEAN_CALL, 100.0, 105.0),
    (OptionTypes.EUROPEAN_PUT, 100.0, 95.0),
]


@pytest.mark.parametrize("days", [0, 1])
@pytest.mark.parametrize("opt_type, strike, extreme", CASES)
def test_equity_fixed_lookback_mc_short_expiry(opt_type, strike, extreme, days):
    expiry_dt = VALUE_DT.add_days(days)
    option = EquityFixedLookbackOption(expiry_dt, opt_type, strike)
    discount = FlatDiscountCurve(VALUE_DT, 0.05)
    dividend = FlatDiscountCurve(VALUE_DT, 0.02)
    model = BlackScholes(VOL)

    analytic = option.value(VALUE_DT, SPOT, discount, dividend, model, extreme)
    mc = option.value_mc(VALUE_DT, SPOT, discount, dividend, model, extreme)

    assert mc == pytest.approx(analytic, abs=0.05)


@pytest.mark.parametrize("days", [0, 1])
@pytest.mark.parametrize("opt_type, strike, extreme", CASES)
def test_fx_fixed_lookback_mc_short_expiry(opt_type, strike, extreme, days):
    expiry_dt = VALUE_DT.add_days(days)
    option = FXFixedLookbackOption(expiry_dt, opt_type, strike)
    domestic = FlatDiscountCurve(VALUE_DT, 0.05)
    foreign = FlatDiscountCurve(VALUE_DT, 0.02)

    analytic = option.value(VALUE_DT, SPOT, domestic, foreign, VOL, extreme)
    mc = option.value_mc(VALUE_DT, SPOT, domestic, foreign, VOL, extreme)

    assert mc == pytest.approx(analytic, abs=0.05)
