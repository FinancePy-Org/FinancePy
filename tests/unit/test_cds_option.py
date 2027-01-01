# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

import pytest

from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.products.credit.cds_option import CDSOption

from .helpers import build_full_issuer_curve

# This reproduces example on page 38 of Open Gamma note on CDS Option
trade_dt = Date(5, 2, 2014)
_, issuer_curve = build_full_issuer_curve(trade_dt)
step_in_dt = trade_dt.add_days(1)
value_dt = step_in_dt
expiry_dt = Date(20, 3, 2014)
maturity_dt = Date(20, 6, 2019)
notional = 100.0

########################################################################################


def test_cds_option():

    volatility = 0.3

    strike_result = [(100, 4.0008), (150, 1.5899), (200, 0.0963), (300, 0.0)]

    for strike, result in strike_result:

        cds_option = CDSOption(
            expiry_dt, maturity_dt, strike / 10000.0, notional
        )

        v = cds_option.value(value_dt, issuer_curve, volatility)

        vol = cds_option.implied_volatility(value_dt, issuer_curve, v)

        assert round(v, 4) == result
        assert vol == 0.3


def test_cds_option_zero_volatility():

    for is_payer in (True, False):
        cds_option = CDSOption(expiry_dt, maturity_dt, 0.015, notional, is_payer)
        v0 = cds_option.value(value_dt, issuer_curve, 0.0)
        v1 = cds_option.value(value_dt, issuer_curve, 1e-8)
        assert round(v0, 6) == round(v1, 6)


def test_cds_option_repr():

    cds_option = CDSOption(expiry_dt, maturity_dt, 0.015, notional)
    assert "STRIKE SPREAD: 150.0bp" in repr(cds_option)


@pytest.mark.parametrize("knockout", [True, False])
@pytest.mark.parametrize("is_payer", [True, False])
@pytest.mark.parametrize("volatility", [0.2, 0.5, 0.8, 1.5])
@pytest.mark.parametrize("strike", [100, 190, 300, 400])
def test_implied_volatility_away_from_the_money(strike, volatility, is_payer, knockout):
    """The forward spread is 190bp"""
    expiry = Date(20, 6, 2014)
    option = CDSOption(expiry, maturity_dt, strike / 10000.0, notional, is_payer, knockout)
    v = option.value(value_dt, issuer_curve, volatility)
    vol = option.implied_volatility(value_dt, issuer_curve, v)
    assert vol == pytest.approx(volatility, abs=1e-6)


def test_implied_volatility_of_an_impossible_price():

    option = CDSOption(expiry_dt, maturity_dt, 0.01, notional)
    v0 = option.value(value_dt, issuer_curve, 0.0)

    assert option.implied_volatility(value_dt, issuer_curve, v0) == 0.0

    with pytest.raises(FinError, match="zero volatility"):
        option.implied_volatility(value_dt, issuer_curve, 0.9 * v0)

    with pytest.raises(FinError, match="too high"):
        option.implied_volatility(value_dt, issuer_curve, notional)
