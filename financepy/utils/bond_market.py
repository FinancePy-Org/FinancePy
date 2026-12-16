##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

from enum import Enum

from .frequency import FrequencyTypes
from .day_count import DayCountTypes
from .calendar import CalendarTypes


class BondMarkets(Enum):
    AUSTRIA = 1
    BELGIUM = 2
    CYPRUS = 3
    ESTONIA = 4
    FINLAND = 5
    FRANCE = 6
    GERMANY = 7
    GREECE = 8
    IRELAND = 9
    ITALY = 10
    LATVIA = 11
    LITHUANIA = 12
    LUXEMBOURG = 13
    MALTA = 14
    NETHERLANDS = 15
    PORTUGAL = 16
    SLOVAKIA = 17
    SLOVENIA = 18
    SPAIN = 19
    ESM = 20
    EFSF = 21
    BULGARIA = 22
    CROATIA = 23
    CZECH_REPUBLIC = 24
    DENMARK = 25
    HUNGARY = 26
    POLAND = 27
    ROMANIA = 28
    SWEDEN = 29
    JAPAN = 30
    SWITZERLAND = 31
    UNITED_KINGDOM = 32
    UNITED_STATES = 33
    AUSTRALIA = 34
    NEW_ZEALAND = 35
    NORWAY = 36
    SOUTH_AFRICA = 37
    CANADA = 38


########################################################################################

_ANNUAL = FrequencyTypes.ANNUAL
_SEMI = FrequencyTypes.SEMI_ANNUAL
_ACT_ACT = DayCountTypes.ACT_ACT_ICMA
_ACT_365F = DayCountTypes.ACT_365F
_30E_360 = DayCountTypes.THIRTY_E_360
_30_360 = DayCountTypes.THIRTY_360_BOND

# (accrual convention, coupon frequency, settlement days,
#  ex-dividend days, calendar)
#
# Conventions are for fixed-rate nominal bonds in the domestic secondary
# market, checked December 2026. EU and UK markets move from T+2 to T+1
# settlement on 11 October 2027 (UK gilts are already T+1).
#
# Ex-dividend days are counted in different units by market:
#   business days: United Kingdom, Norway, Sweden
#   calendar days: Australia, New Zealand, South Africa
# The single integer below does not record the unit; callers that roll the
# ex-dividend date must use the matching day type.

_CONVENTIONS = {
    # Euro area: annual Act/Act (ICMA), T+2, no ex-coupon period
    BondMarkets.AUSTRIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.BELGIUM: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.CROATIA: (_ACT_ACT, _ANNUAL, 2, 0, None),  # legacy HRK issues semi-annual
    BondMarkets.CYPRUS: (_ACT_ACT, _ANNUAL, 2, 0, None),  # benchmark EMTNs annual
    BondMarkets.ESTONIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.FINLAND: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.FRANCE: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.GERMANY: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.GREECE: (_ACT_ACT, _ANNUAL, 2, 0, None),  # BOGS settles T+2
    BondMarkets.IRELAND: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.ITALY: (_ACT_ACT, _SEMI, 2, 0, None),
    BondMarkets.LATVIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.LITHUANIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.LUXEMBOURG: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.MALTA: (_ACT_ACT, _SEMI, 2, 0, None),
    BondMarkets.NETHERLANDS: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.PORTUGAL: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.SLOVAKIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.SLOVENIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.SPAIN: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.ESM: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.EFSF: (_ACT_ACT, _ANNUAL, 2, 0, None),
    # Other EU
    BondMarkets.BULGARIA: (_ACT_ACT, _SEMI, 2, 0, None),  # OTC free-of-payment may be T+0
    BondMarkets.CZECH_REPUBLIC: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.DENMARK: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.HUNGARY: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.POLAND: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.ROMANIA: (_ACT_ACT, _ANNUAL, 2, 0, None),
    BondMarkets.SWEDEN: (_30E_360, _ANNUAL, 2, 5, None),  # ~5 business days
    # Rest of Europe
    BondMarkets.NORWAY: (_30_360, _ANNUAL, 2, 2, None),  # 2 business days
    BondMarkets.SWITZERLAND: (_30E_360, _ANNUAL, 2, 0, None),
    BondMarkets.UNITED_KINGDOM: (_ACT_ACT, _SEMI, 1, 7, CalendarTypes.LONDON),  # 7 business days
    # Americas
    BondMarkets.CANADA: (_ACT_365F, _SEMI, 1, 0, None),
    BondMarkets.UNITED_STATES: (_ACT_ACT, _SEMI, 1, 0, None),
    # Asia-Pacific
    BondMarkets.AUSTRALIA: (_ACT_ACT, _SEMI, 2, 7, CalendarTypes.NONE),  # 7 calendar days
    BondMarkets.JAPAN: (_ACT_365F, _SEMI, 1, 0, None),
    BondMarkets.NEW_ZEALAND: (_ACT_ACT, _SEMI, 2, 10, None),  # 10 calendar days
    # Africa
    BondMarkets.SOUTH_AFRICA: (_ACT_365F, _SEMI, 3, 10, CalendarTypes.NONE),  # 10 calendar days
}


def get_bond_market_conventions(country):
    """Return the conventions for fixed-rate government bonds in the domestic
    secondary market of a given country as a tuple:
    (accrual day count, coupon frequency, settlement days,
     ex-dividend days, calendar type)."""

    try:
        return _CONVENTIONS[country]
    except KeyError:
        raise ValueError(f"Unknown bond market: {country}") from None
