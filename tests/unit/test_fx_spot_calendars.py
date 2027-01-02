"""Spot dates around local holidays."""

import pytest

from financepy.utils.date import Date
from financepy.utils.fx_conventions import fx_spot_date
from financepy.utils.global_types import OptionTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.fx.fx_forward import FXForward
from financepy.products.fx.fx_vanilla_option import FXVanillaOption


########################################################################################


@pytest.mark.parametrize(
    "currency_pair, trade_dt, spot_dt",
    [
        # Midsummer Eve, 25 June 2027
        ("USDSEK", Date(23, 6, 2027), Date(28, 6, 2027)),
        # Constitution Day, 17 May 2027
        ("USDNOK", Date(13, 5, 2027), Date(18, 5, 2027)),
        # Christmas Eve in Norway, 24 December 2026
        ("EURNOK", Date(22, 12, 2026), Date(28, 12, 2026)),
        # Lunar New Year, 17-19 February 2026, after Presidents' Day
        ("USDHKD", Date(13, 2, 2026), Date(23, 2, 2026)),
        # Lunar New Year, 17-18 February 2026, around Presidents' Day
        ("USDSGD", Date(12, 2, 2026), Date(19, 2, 2026)),
        # Anzac Day substitute in NSW up to 2010, 26 April 2010
        ("AUDUSD", Date(22, 4, 2010), Date(27, 4, 2010)),
        # Additional Anzac Day holiday in NSW, 27 April 2026
        ("AUDUSD", Date(23, 4, 2026), Date(28, 4, 2026)),
        # NSW Bank Holiday, 3 August 2026
        ("AUDUSD", Date(30, 7, 2026), Date(4, 8, 2026)),
        # NSW Labour Day, 5 October 2026
        ("AUDUSD", Date(1, 10, 2026), Date(6, 10, 2026)),
        # Tokyo bank holiday, 31 December 2026
        ("USDJPY", Date(29, 12, 2026), Date(4, 1, 2027)),
        # Tokyo bank holidays, 31 December 2025 and 2 January 2026
        ("USDJPY", Date(30, 12, 2025), Date(6, 1, 2026)),
        # Tokyo bank holidays, 31 December 2024 and 2-3 January 2025
        ("USDJPY", Date(30, 12, 2024), Date(7, 1, 2025)),
    ],
)
def test_fx_spot_date_skips_local_holidays(currency_pair, trade_dt, spot_dt):
    assert fx_spot_date(currency_pair, trade_dt) == spot_dt


########################################################################################


@pytest.mark.parametrize(
    "currency_pair, trade_dt, spot_dt",
    [
        # Additional Anzac Day holiday in NSW, 27 April 2026
        ("AUDUSD", Date(23, 4, 2026), Date(28, 4, 2026)),
        # Tokyo bank holiday, 31 December 2026
        ("USDJPY", Date(29, 12, 2026), Date(4, 1, 2027)),
    ],
)
def test_fx_option_delivery_and_forward_spot_skip_bank_holidays(
    currency_pair, trade_dt, spot_dt
):
    spot = 1.25
    strike = 1.20
    for_ccy = currency_pair[:3]

    option = FXVanillaOption(
        trade_dt, strike, currency_pair, OptionTypes.EUROPEAN_CALL, 1.0, for_ccy
    )
    assert option.delivery_dt == spot_dt

    curve = FlatDiscountCurve(trade_dt, 0.03)
    forward = FXForward(
        trade_dt.add_months(1), strike, currency_pair, 1.0, for_ccy, for_ccy
    )
    forward.value(trade_dt, spot, curve, curve)
    assert forward.spot_dt == spot_dt


########################################################################################


@pytest.mark.parametrize(
    "currency_pair", ["EURSEK", "USDNOK", "USDHKD", "USDSGD", "NOKSEK"]
)
def test_fx_option_and_forward_satisfy_put_call_parity(currency_pair):
    value_dt = Date(2, 3, 2027)
    expiry_dt = Date(2, 9, 2027)
    spot = 1.25
    strike = 1.20
    for_ccy = currency_pair[:3]

    domestic_curve = FlatDiscountCurve(value_dt, 0.03)
    foreign_curve = FlatDiscountCurve(value_dt, 0.01)
    model = BlackScholes(0.10)

    values = []
    for opt_type in (OptionTypes.EUROPEAN_CALL, OptionTypes.EUROPEAN_PUT):
        option = FXVanillaOption(
            expiry_dt, strike, currency_pair, opt_type, 1.0, for_ccy
        )
        values.append(
            option.value(value_dt, spot, domestic_curve, foreign_curve, model)["v"]
        )

    forward = FXForward(
        option.delivery_dt, strike, currency_pair, 1.0, for_ccy, for_ccy
    )
    forward_value = forward.value(value_dt, spot, domestic_curve, foreign_curve)

    assert values[0] - values[1] == pytest.approx(
        forward_value[currency_pair[3:]], abs=1e-12
    )


########################################################################################
