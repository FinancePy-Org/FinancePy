"""Delta and gamma of lookback options when spot sits on the running extreme."""

import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_fixed_lookback_option import (
    EquityFixedLookbackOption,
)
from financepy.products.equity.equity_float_lookback_option import (
    EquityFloatLookbackOption,
)
from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes

VALUE_DT = Date(1, 1, 2026)
EXPIRY_DT = Date(1, 1, 2027)
SPOT = 100.0

# The side of the running extreme on which the spot is allowed to be
LOOKBACKS = [
    (EquityFloatLookbackOption(EXPIRY_DT, OptionTypes.EUROPEAN_CALL), 1),
    (EquityFloatLookbackOption(EXPIRY_DT, OptionTypes.EUROPEAN_PUT), -1),
    (EquityFixedLookbackOption(EXPIRY_DT, OptionTypes.EUROPEAN_CALL, 95.0), -1),
    (EquityFixedLookbackOption(EXPIRY_DT, OptionTypes.EUROPEAN_PUT, 105.0), 1),
]


def _market():
    return (
        FlatDiscountCurve(VALUE_DT, 0.05),
        FlatDiscountCurve(VALUE_DT, 0.02),
        BlackScholes(0.30),
    )


@pytest.mark.parametrize("option, side", LOOKBACKS)
def test_delta_and_gamma_with_spot_at_extreme(option, side):
    market = _market()

    def value(spot):
        return option.value(VALUE_DT, spot, *market, stock_min_max=SPOT)

    delta = option.delta(VALUE_DT, SPOT, *market, stock_min_max=SPOT)
    h = 1e-5
    assert delta == pytest.approx(
        side * (value(SPOT + side * h) - value(SPOT)) / h, abs=1e-5
    )

    # Gamma from a central difference that stays just inside the domain
    h = 0.1
    s = SPOT + side * 2 * h
    expected = (value(s + h) - 2 * value(s) + value(s - h)) / h**2
    gamma = option.gamma(VALUE_DT, SPOT, *market, stock_min_max=SPOT)
    assert gamma == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize("option, side", LOOKBACKS)
def test_spot_beyond_extreme_is_still_rejected(option, side):
    spot = SPOT - side * 0.01

    for greek in (option.delta, option.gamma):
        with pytest.raises(FinError):
            greek(VALUE_DT, spot, *_market(), stock_min_max=SPOT)
