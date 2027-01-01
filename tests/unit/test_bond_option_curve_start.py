"""Options on bonds, bonds with embedded options and Bermudan swaptions depend
on the forward discount factors from the valuation date onwards, not on the
date on which the discount curve starts."""

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.hw_tree import HWEuropeanCalcTypes, HWTree
from financepy.products.bonds.bond import Bond
from financepy.products.bonds.bond_embedded_option import BondEmbeddedOption
from financepy.products.bonds.bond_option import BondOption
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.utils.calendar import CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, OptionTypes, SwapTypes

# Worked examples: continuously compounded forward rates of 2% in the year
# before the valuation date and 6% after it. The bond has two annual coupons
# of 5 left and the options can be used after one year. No date falls on a
# weekend and all the periods are 365 days, so the times are whole years.
START_DT = Date(4, 3, 2024)
VALUE_DT = Date(4, 3, 2025)
EXERCISE_DT = Date(4, 3, 2026)
MATURITY_DT = Date(4, 3, 2027)
ISSUE_DT = Date(4, 3, 2020)

ANNUAL = FrequencyTypes.ANNUAL
ICMA = DayCountTypes.ACT_ACT_ICMA

STARTS = pytest.mark.parametrize("start_dt", [START_DT, VALUE_DT], ids=["earlier", "on_date"])


def worked_curve(start_dt):
    dts = [VALUE_DT, EXERCISE_DT, MATURITY_DT]
    log_dfs = np.array([-0.02, -0.08, -0.14])
    if start_dt == VALUE_DT:
        dts, log_dfs = dts[1:], log_dfs[1:] + 0.02
    return DiscountCurve(start_dt, dts, np.exp(log_dfs))


# Next to no volatility, so that each option is worth its discounted intrinsic
# value. The trees approach it from step to step, hence the tolerances.
LOW_VOL_TREES = [HWTree(1e-6, 0.01, 200), BKTree(1e-4, 0.01, 200), BDTTree(1e-4, 200)]


def model_name(value):
    return type(value).__name__


# The bond is worth 5 e^-0.06 + 105 e^-0.12 = 97.8355 on the valuation date and
# 105 e^-0.06 = 98.8853 in one year, after the coupon.
#   European call, strike 90:   (98.8853 - 90) e^-0.06
#   European put, strike 100:   (100 - 98.8853) e^-0.06
#   American call, strike 90:   worth more in one year than 7.8355 today
#   American put, strike 100:   used today, 100 - 97.8355
BOND_OPTION_VALUES = [
    (OptionTypes.EUROPEAN_CALL, 90.0, 8.3678),
    (OptionTypes.EUROPEAN_PUT, 100.0, 1.0498),
    (OptionTypes.AMERICAN_CALL, 90.0, 8.3678),
    (OptionTypes.AMERICAN_PUT, 100.0, 2.1645),
]
OPTION_IDS = [opt_type.name for opt_type, _, _ in BOND_OPTION_VALUES]


@STARTS
@pytest.mark.parametrize("opt_type, strike, expected", BOND_OPTION_VALUES, ids=OPTION_IDS)
@pytest.mark.parametrize(
    "model",
    LOW_VOL_TREES
    + [
        HWTree(1e-6, 0.01, 200, HWEuropeanCalcTypes.EXPIRY_ONLY),
        HWTree(1e-6, 0.01, 200, HWEuropeanCalcTypes.EXPIRY_TREE),
    ],
    ids=["HW", "BK", "BDT", "HW_EXPIRY_ONLY", "HW_EXPIRY_TREE"],
)
def test_worked_example_bond_option(model, opt_type, strike, expected, start_dt):
    bond = Bond(ISSUE_DT, MATURITY_DT, 0.05, ANNUAL, ICMA)
    option = BondOption(bond, EXERCISE_DT, strike, opt_type)
    value = option.value(VALUE_DT, worked_curve(start_dt), model)
    assert value == pytest.approx(expected, abs=0.002)


def bond_with(call_price=None, put_price=None, maturity_dt=MATURITY_DT):
    """A 5% bond that can be called or put on the exercise date."""

    def schedule(price):
        return ([], np.array([])) if price is None else ([EXERCISE_DT], np.array([price]))

    return BondEmbeddedOption(
        ISSUE_DT, maturity_dt, 0.05, ANNUAL, ICMA, *schedule(call_price), *schedule(put_price)
    )


# Called at 98 the bond pays 98 + 5 in one year, put at 100 it pays 100 + 5.
# A call at 200 and a put at 10 are never used and leave the plain bond. The
# price is the average for 200 and 201 steps, and with 201 the exercise date is
# half a step (0.005 years) away from the nearest one, hence the tolerance.
@STARTS
@pytest.mark.parametrize(
    "call_price, put_price, expected",
    [(98.0, None, 97.0017), (None, 100.0, 98.8853), (200.0, 10.0, 97.8355)],
    ids=["called", "put", "never_used"],
)
@pytest.mark.parametrize("model", LOW_VOL_TREES, ids=model_name)
def test_worked_example_embedded_option(model, call_price, put_price, expected, start_dt):
    bond = bond_with(call_price, put_price)
    with_option, plain = bond.value(VALUE_DT, worked_curve(start_dt), model)
    assert with_option == pytest.approx(expected, abs=0.02)
    assert plain == pytest.approx(97.8355, abs=0.002)


# The one year swap pays 1 - (1 + strike) e^-0.06 in one year for the payer.
#   Payer, strike 5%:      (1 - 1.05 e^-0.06) e^-0.06 = 0.0104981
#   Receiver, strike 7%:   (1.07 e^-0.06 - 1) e^-0.06 = 0.0072403
@STARTS
@pytest.mark.parametrize(
    "side, strike, expected",
    [(SwapTypes.PAY, 0.05, 10498.1), (SwapTypes.RECEIVE, 0.07, 7240.3)],
    ids=["payer", "receiver"],
)
@pytest.mark.parametrize("model", LOW_VOL_TREES, ids=model_name)
def test_worked_example_bermudan_swaption(model, side, strike, expected, start_dt):
    swaption = IborBermudanSwaption(
        VALUE_DT, EXERCISE_DT, MATURITY_DT, side, ExerciseTypes.BERMUDAN, strike,
        ANNUAL, DayCountTypes.THIRTY_E_360, calendar_type=CalendarTypes.NONE,
    )
    value = swaption.value(VALUE_DT, worked_curve(start_dt), model)
    assert value == pytest.approx(expected, abs=1.0)


# Forward rates that also change after the valuation date: 1% in the year before
# it, 3% in the year after it and 8% from then on, so that a valuation that
# counts from any other date gives a different number.
#   Call on the bond, strike 10:  (105 e^-0.08 - 10) e^-0.03 = 84.3581
#   Bond, option never used:      5 e^-0.03 + 105 e^-0.11 = 98.9148
#   Payer swaption, strike 5%:    (1 - 1.05 e^-0.08) e^-0.03 = 0.0298197
@STARTS
@pytest.mark.parametrize("model", LOW_VOL_TREES, ids=model_name)
def test_worked_example_rising_rates(model, start_dt):
    dts, log_dfs = [VALUE_DT, EXERCISE_DT, MATURITY_DT], np.array([-0.01, -0.04, -0.12])
    if start_dt == VALUE_DT:
        dts, log_dfs = dts[1:], log_dfs[1:] + 0.01
    curve = DiscountCurve(start_dt, dts, np.exp(log_dfs))

    bond = Bond(ISSUE_DT, MATURITY_DT, 0.05, ANNUAL, ICMA)
    option = BondOption(bond, EXERCISE_DT, 10.0, OptionTypes.EUROPEAN_CALL)
    swaption = IborBermudanSwaption(
        VALUE_DT, EXERCISE_DT, MATURITY_DT, SwapTypes.PAY, ExerciseTypes.BERMUDAN, 0.05,
        ANNUAL, DayCountTypes.THIRTY_E_360, calendar_type=CalendarTypes.NONE,
    )
    assert option.value(VALUE_DT, curve, model) == pytest.approx(84.3581, abs=0.002)
    assert bond_with(200.0, 10.0).value(VALUE_DT, curve, model)[0] == pytest.approx(
        98.9148, abs=0.002
    )
    assert swaption.value(VALUE_DT, curve, model) == pytest.approx(29819.7, abs=1.0)


# The same forward discount factors in a curve that starts a year earlier. The
# forward rates are flat between the knots, so they agree on every date.
KNOT_DTS = [VALUE_DT.add_tenor(t) for t in ("6M", "1Y", "2Y", "3Y", "5Y", "10Y")]
KNOT_YEARS = np.array([dt - VALUE_DT for dt in KNOT_DTS]) / 365.0
KNOT_DFS = np.exp(-np.array([0.015, 0.018, 0.025, 0.030, 0.037, 0.045]) * KNOT_YEARS)

TREES = [HWTree(0.01, 0.05, 100), BKTree(0.2, 0.05, 100), BDTTree(0.2, 100)]
CLOCKS = pytest.mark.parametrize(
    "curve_dc_type", [DayCountTypes.ACT_365F, DayCountTypes.ACT_360], ids=lambda dc: dc.name
)


def sloped_curves(curve_dc_type):
    on_date = DiscountCurve(VALUE_DT, KNOT_DTS, KNOT_DFS, curve_dc_type=curve_dc_type)
    earlier = DiscountCurve(
        START_DT, [VALUE_DT] + KNOT_DTS, 0.97 * np.append(1.0, KNOT_DFS),
        curve_dc_type=curve_dc_type,
    )
    return on_date, earlier


@CLOCKS
@pytest.mark.parametrize("opt_type", [t for t, _, _ in BOND_OPTION_VALUES], ids=OPTION_IDS)
@pytest.mark.parametrize("model", TREES, ids=model_name)
def test_bond_option_does_not_depend_on_the_curve_start(model, opt_type, curve_dc_type):
    bond = Bond(Date(15, 9, 2020), Date(15, 9, 2033), 0.045, FrequencyTypes.SEMI_ANNUAL, ICMA)
    option = BondOption(bond, Date(4, 6, 2027), 98.0, opt_type)
    expected, value = (option.value(VALUE_DT, c, model) for c in sloped_curves(curve_dc_type))
    assert expected > 0.5
    assert value == pytest.approx(expected, rel=1e-7)


@CLOCKS
@pytest.mark.parametrize("model", TREES, ids=model_name)
def test_embedded_option_does_not_depend_on_the_curve_start(model, curve_dc_type):
    bond = BondEmbeddedOption(
        Date(15, 9, 2020), Date(15, 9, 2033), 0.045, FrequencyTypes.SEMI_ANNUAL, ICMA,
        [Date(15, 9, 2027), Date(15, 9, 2029)], np.array([101.0, 100.0]),
        [Date(15, 9, 2028)], np.array([97.0]),
    )
    expected, value = (bond.value(VALUE_DT, c, model) for c in sloped_curves(curve_dc_type))
    assert abs(expected[0] - expected[1]) > 0.1
    assert value == pytest.approx(expected, rel=1e-7)


@CLOCKS
@pytest.mark.parametrize("side", [SwapTypes.PAY, SwapTypes.RECEIVE], ids=["payer", "receiver"])
@pytest.mark.parametrize("model", TREES, ids=model_name)
def test_bermudan_swaption_does_not_depend_on_the_curve_start(model, side, curve_dc_type):
    swaption = IborBermudanSwaption(
        VALUE_DT, VALUE_DT.add_tenor("2Y"), VALUE_DT.add_tenor("7Y"), side,
        ExerciseTypes.BERMUDAN, 0.045, FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360,
    )
    expected, value = (swaption.value(VALUE_DT, c, model) for c in sloped_curves(curve_dc_type))
    assert expected > 1000.0
    assert value == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("days", [2, 100])
@pytest.mark.parametrize("model", LOW_VOL_TREES, ids=model_name)
def test_embedded_option_that_settles_after_the_curve_date(model, days):
    """The price is as of the settlement date, like that of the plain bond."""

    curve = sloped_curves(DayCountTypes.ACT_365F)[0]
    settle_dt = VALUE_DT.add_weekdays(days)
    bond = bond_with(200.0, 10.0, maturity_dt=Date(4, 3, 2032))
    expected = bond.bond.dirty_price_from_discount_curve(settle_dt, curve)
    with_option, plain = bond.value(settle_dt, curve, model)
    assert with_option == pytest.approx(expected, abs=0.002)
    assert plain == pytest.approx(expected, abs=0.002)


def test_curve_that_starts_after_the_valuation_date_is_refused():
    curve = worked_curve(VALUE_DT)
    model = LOW_VOL_TREES[0]
    bond = Bond(ISSUE_DT, MATURITY_DT, 0.05, ANNUAL, ICMA)
    option = BondOption(bond, EXERCISE_DT, 90.0, OptionTypes.EUROPEAN_CALL)

    for product in (option, bond_with(98.0)):
        with pytest.raises(FinError):
            product.value(VALUE_DT.add_days(-1), curve, model)
