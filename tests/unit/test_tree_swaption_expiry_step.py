"""The swaption trees exercise on the tree step nearest the expiry date. On
that step the swap that starts on the expiry date has accrued nothing, and its
floating leg is worth par on the expiry date, moved to the time of the step
in the same way as the fixed coupons. Then payer minus receiver equals the
forward swap value and zero volatility gives the Black intrinsic value,
whether or not the expiry falls on a tree step."""

import pytest

from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.bdt_tree import BDTTree
from financepy.models.bk_tree import BKTree
from financepy.models.black import Black
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.products.rates.ibor_swaption import IborSwaption
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes

VALUE_DT = Date(15, 3, 2024)
EXERCISE_DT = Date(18, 3, 2025)
MATURITY_DT = Date(18, 3, 2030)
CURVE = FlatDiscountCurve(VALUE_DT, 0.04)
TERMS = (FrequencyTypes.SEMI_ANNUAL, DayCountTypes.THIRTY_E_360)
NUM_STEPS = [50, 100, 200]


def european(swap_type, strike):
    return IborSwaption(VALUE_DT, EXERCISE_DT, MATURITY_DT, swap_type, strike, *TERMS)


def bermudan_with_european_exercise(swap_type, strike):
    return IborBermudanSwaption(
        VALUE_DT, EXERCISE_DT, MATURITY_DT, swap_type, ExerciseTypes.EUROPEAN, strike, *TERMS
    )


def models(num_steps, zero_vol):
    if zero_vol:
        return [HWTree(1e-8, 0.05, num_steps), BKTree(1e-6, 0.05, num_steps), BDTTree(1e-6, num_steps)]
    return [HWTree(0.01, 0.05, num_steps), BKTree(0.2, 0.05, num_steps), BDTTree(0.2, num_steps)]


def tree_values(model, swap_type, strike):
    """The European swaption on HWTree is priced analytically, not on the tree."""
    values = [bermudan_with_european_exercise(swap_type, strike).value(VALUE_DT, CURVE, model)]
    if not isinstance(model, HWTree):
        values.append(european(swap_type, strike).value(VALUE_DT, CURVE, model))
    return values


########################################################################################


@pytest.mark.parametrize("num_steps", NUM_STEPS)
@pytest.mark.parametrize("model_index", [0, 1, 2])
@pytest.mark.parametrize("strike", [0.03, 0.04, 0.05])
def test_payer_minus_receiver_is_the_forward_swap_value(num_steps, model_index, strike):

    model = models(num_steps, zero_vol=False)[model_index]
    black = Black(0.2)
    fwd_value = (
        european(SwapTypes.PAY, strike).value(VALUE_DT, CURVE, black)
        - european(SwapTypes.RECEIVE, strike).value(VALUE_DT, CURVE, black)
    )

    payers = tree_values(model, SwapTypes.PAY, strike)
    receivers = tree_values(model, SwapTypes.RECEIVE, strike)

    for payer, receiver in zip(payers, receivers):
        assert payer - receiver == pytest.approx(fwd_value, abs=1e-2)


########################################################################################


@pytest.mark.parametrize("num_steps", NUM_STEPS)
@pytest.mark.parametrize("model_index", [0, 1, 2])
@pytest.mark.parametrize("swap_type, strike", [(SwapTypes.PAY, 0.03), (SwapTypes.RECEIVE, 0.05)])
def test_zero_volatility_trees_match_black(num_steps, model_index, swap_type, strike):

    model = models(num_steps, zero_vol=True)[model_index]
    expected = european(swap_type, strike).value(VALUE_DT, CURVE, Black(1e-9))

    for value in tree_values(model, swap_type, strike):
        assert value == pytest.approx(expected, abs=1e-3)
