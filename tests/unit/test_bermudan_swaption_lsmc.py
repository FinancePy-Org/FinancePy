"""Bermudan swaptions by least squares Monte Carlo in the two-factor Gaussian model."""

import numpy as np
import pytest

from financepy.market.curves.discount_curve import DiscountCurve
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.market.curves.interpolator import InterpTypes
from financepy.models import bermudan_swaption_lsmc as lsmc
from financepy.models.g2pp import G2PlusPlus
from financepy.models.hw_tree import HWTree
from financepy.products.rates.ibor_bermudan_swaption import IborBermudanSwaption
from financepy.utils.calendar import BusDayAdjustTypes, CalendarTypes
from financepy.utils.date import Date
from financepy.utils.day_count import DayCountTypes
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import ExerciseTypes, SwapTypes

value_dt = Date(1, 1, 2011)
curve = FlatDiscountCurve(value_dt, 0.04, FrequencyTypes.CONTINUOUS, DayCountTypes.ACT_365F)

PAY, RECEIVE = SwapTypes.PAY, SwapTypes.RECEIVE
EUROPEAN, BERMUDAN = ExerciseTypes.EUROPEAN, ExerciseTypes.BERMUDAN

########################################################################################


def _swaption(swap_type, exercise_type, start=1, end=6, cpn=0.04):
    return IborBermudanSwaption(
        value_dt,
        value_dt.add_years(start),
        value_dt.add_years(end),
        swap_type,
        exercise_type,
        cpn,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
        calendar_type=CalendarTypes.NONE,
        bus_day_adjust_type=BusDayAdjustTypes.NONE,
    )


########################################################################################

# QuantLib 1.44.1 on the same dates. European: G2SwaptionEngine, a one-dimensional
# integral. Bermudan: FdG2SwaptionEngine with 150 time steps on a grid of 300 x 300.
QUANTLIB = [
    # a, sigma, b, eta, rho, start, end, cpn, swap type, European, Bermudan
    ((0.5, 0.015, 0.05, 0.012, -0.7), (1, 6, 0.04), PAY, 14846.2, 21987.8),
    ((0.5, 0.015, 0.05, 0.012, -0.7), (1, 6, 0.04), RECEIVE, 13106.8, 20196.4),
    ((0.8, 0.02, 0.02, 0.01, -0.9), (2, 10, 0.045), PAY, 15395.4, 26168.6),
    ((0.8, 0.02, 0.02, 0.01, -0.9), (2, 10, 0.045), RECEIVE, 44172.3, 51394.0),
    ((0.1, 0.01, 0.3, 0.01, 0.5), (2, 10, 0.045), PAY, 17938.6, 36739.0),
    ((0.1, 0.01, 0.3, 0.01, 0.5), (2, 10, 0.045), RECEIVE, 46715.5, 62990.1),
]


@pytest.mark.parametrize("params, terms, swap_type, european, bermudan", QUANTLIB)
def test_two_factors_against_quantlib(params, terms, swap_type, european, bermudan):

    model = G2PlusPlus(*params)

    for exercise_type, expected in ((EUROPEAN, european), (BERMUDAN, bermudan)):
        swaption = _swaption(swap_type, exercise_type, *terms)
        result = swaption.value_mc(value_dt, curve, model, num_paths=200000)

        assert result.std_err < 0.004 * expected
        assert abs(result.value - expected) < 3.0 * result.std_err


########################################################################################


def _steep_curve():
    """Zero rates from 1% at one year to 4.5% at ten years, with flat forwards."""

    dts = [value_dt] + [value_dt.add_years(n) for n in (1, 2, 3, 5, 7, 10)]
    zero_rates = np.array([0.0, 0.01, 0.015, 0.022, 0.032, 0.04, 0.045])
    times = np.array([(dt - value_dt) / 365.0 for dt in dts])
    return DiscountCurve(
        value_dt, dts, np.exp(-zero_rates * times), InterpTypes.FLAT_FWD_RATES
    )


def _weekend_swaption(swap_type, exercise_type):
    """Five of the ten payment dates are moved from a weekend to the Monday."""

    return IborBermudanSwaption(
        value_dt,
        Date(15, 3, 2012),
        Date(15, 3, 2017),
        swap_type,
        exercise_type,
        0.04,
        FrequencyTypes.SEMI_ANNUAL,
        DayCountTypes.ACT_365F,
        calendar_type=CalendarTypes.WEEKEND,
        bus_day_adjust_type=BusDayAdjustTypes.FOLLOWING,
    )


# The same QuantLib engines and grid as above, with par coupons on the floating leg
CURVE_AND_SCHEDULE = [
    # curve, swaption, swap type, European, Bermudan
    (_steep_curve(), _swaption, PAY, 18380.8, 40110.4),
    (_steep_curve(), _swaption, RECEIVE, 10871.2, 12862.5),
    (curve, _weekend_swaption, PAY, 16114.1, 22798.8),
    (curve, _weekend_swaption, RECEIVE, 14390.1, 20986.9),
]


@pytest.mark.parametrize("disc_curve, build, swap_type, european, bermudan", CURVE_AND_SCHEDULE)
def test_curve_and_schedule_against_quantlib(disc_curve, build, swap_type, european, bermudan):

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)

    for exercise_type, expected in ((EUROPEAN, european), (BERMUDAN, bermudan)):
        swaption = build(swap_type, exercise_type)
        result = swaption.value_mc(value_dt, disc_curve, model, num_paths=200000)

        assert result.std_err < 0.005 * expected
        assert abs(result.value - expected) < 3.0 * result.std_err


########################################################################################


def test_curve_that_starts_before_the_valuation_date():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN)
    early_curve = FlatDiscountCurve(
        value_dt.add_days(-365), 0.04, FrequencyTypes.CONTINUOUS, DayCountTypes.ACT_365F
    )

    expected = swaption.value_mc(value_dt, curve, model, num_paths=1000)
    result = swaption.value_mc(value_dt, early_curve, model, num_paths=1000)

    assert result.value == pytest.approx(expected.value, rel=1e-10)
    assert result.std_err == pytest.approx(expected.std_err, rel=1e-10)


########################################################################################


@pytest.mark.parametrize("swap_type", [PAY, RECEIVE])
@pytest.mark.parametrize("exercise_type", [EUROPEAN, BERMUDAN])
def test_one_factor_against_hull_white_tree(swap_type, exercise_type):

    a, sigma = 0.05, 0.01
    swaption = _swaption(swap_type, exercise_type)
    tree_value = swaption.value(value_dt, curve, HWTree(sigma, a, 500))

    # Either factor on its own is the Hull-White model
    for model in (G2PlusPlus(a, sigma, 0.3, 0.0, 0.0), G2PlusPlus(0.3, 0.0, a, sigma, 0.0)):
        result = swaption.value_mc(value_dt, curve, model, num_paths=200000)
        assert abs(result.value - tree_value) < 3.0 * result.std_err + 0.001 * tree_value

    # So are two factors with the same speed that always move together
    model = G2PlusPlus(a, 0.4 * sigma, a, 0.6 * sigma, 1.0)
    result = swaption.value_mc(value_dt, curve, model, num_paths=200000)
    assert abs(result.value - tree_value) < 3.0 * result.std_err + 0.001 * tree_value


########################################################################################


def test_payer_less_receiver_is_the_forward_swap():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    payer = _swaption(PAY, EUROPEAN, cpn=0.03)
    receiver = _swaption(RECEIVE, EUROPEAN, cpn=0.03)

    # Same seed and so the same paths
    pay = payer.value_mc(value_dt, curve, model, num_paths=200000)
    rec = receiver.value_mc(value_dt, curve, model, num_paths=200000)

    fixed_leg = payer.underlying_swap.fixed_leg
    dfs = np.array([curve.df(dt) for dt in fixed_leg.payment_dts])
    forward_swap = (
        1e6 * (curve.df(payer.exercise_dt) - dfs[-1]) - np.array(fixed_leg.payments) @ dfs
    )

    # The antithetic paths leave only the convexity of the swap value as noise
    assert pay.value - rec.value == pytest.approx(forward_swap, rel=2e-3)


########################################################################################


@pytest.mark.parametrize("cpn", [0.03, 0.05])
def test_without_volatility_exercise_is_at_the_best_date(cpn):

    model = G2PlusPlus(0.1, 0.0, 0.2, 0.0, 0.0)

    for swap_type, sign in ((PAY, 1.0), (RECEIVE, -1.0)):
        swaption = _swaption(swap_type, BERMUDAN, cpn=cpn)
        result = swaption.value_mc(value_dt, curve, model, num_paths=100)

        payment_dts = swaption.underlying_swap.fixed_leg.payment_dts
        pvs = [
            curve.df(dt) * payment
            for dt, payment in zip(payment_dts, swaption.underlying_swap.fixed_leg.payments)
        ]
        starts = [swaption.exercise_dt] + payment_dts[:-1]
        swap_values = [
            1e6 * (curve.df(start) - curve.df(payment_dts[-1])) - sum(pvs[i:])
            for i, start in enumerate(starts)
        ]
        best = max(max(sign * value for value in swap_values), 0.0)

        assert result.value == pytest.approx(best, abs=1e-6)
        assert result.std_err == pytest.approx(0.0, abs=1e-6)


########################################################################################


def test_exercise_on_the_valuation_date():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)

    def values(cpn):
        results = [
            _swaption(RECEIVE, exercise_type, 0, 5, cpn).value_mc(value_dt, curve, model)
            for exercise_type in (EUROPEAN, BERMUDAN)
        ]
        assert results[0].std_err == pytest.approx(0.0, abs=1e-6)
        return [result.value for result in results]

    # Far in the money it is best to exercise now, near the money to wait
    now, later = values(0.05)
    assert later == pytest.approx(now, rel=1e-9)

    now, later = values(0.041)
    assert now > 0.0 and later > 2.0 * now


########################################################################################


def test_exercise_rule_does_not_depend_on_the_valuation_paths(monkeypatch):

    # With 30 paths and degree 4 every regression has more coefficients than paths
    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN)
    simulate, lstsq = lsmc._simulate_factors, np.linalg.lstsq
    monkeypatch.setattr(lsmc, "_MIN_PATHS_PER_COEFF", 0)

    def rule(scale_of_valuation_paths):
        scales = iter((1.0, scale_of_valuation_paths))
        coeffs = []

        def scaled_simulation(*args):
            return next(scales) * simulate(*args)

        def recorded_lstsq(*args, **kwargs):
            solution = lstsq(*args, **kwargs)
            coeffs.append(solution[0])
            return solution

        monkeypatch.setattr(lsmc, "_simulate_factors", scaled_simulation)
        monkeypatch.setattr(np.linalg, "lstsq", recorded_lstsq)
        value = swaption.value_mc(value_dt, curve, model, num_paths=30).value
        return np.array(coeffs), value

    coeffs, value = rule(1.0)
    other_coeffs, other_value = rule(1.5)

    assert coeffs.shape == (9, 15)
    assert np.array_equal(coeffs, other_coeffs)
    assert value != other_value


########################################################################################


def test_degree_is_lower_with_few_paths():

    # 15 coefficients for degree 4, then 10, 6, 3 and 1
    paths = [300, 299, 200, 199, 120, 119, 60, 59, 1]
    degrees = [lsmc._regression_degree(n, 4) for n in paths]
    assert degrees == [4, 3, 3, 2, 2, 1, 1, 0, 0]
    assert lsmc._regression_degree(10**6, 2) == 2

    # Out of the money few paths are left to regress on. The loss from a poor rule
    # is 3% here, and 11% if the degree is always 4.
    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN, cpn=0.065)
    expected = swaption.value_mc(value_dt, curve, model, num_paths=400000).value
    values = [
        swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=seed).value
        for seed in range(300)
    ]
    assert 0.94 * expected < np.mean(values) < 1.02 * expected


########################################################################################


def test_seed_and_number_of_paths():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN)

    np.random.seed(1)
    expected_draw = np.random.random()
    np.random.seed(1)
    first = swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=7)
    assert np.random.random() == expected_draw

    assert swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=7) == first
    assert swaption.value_mc(value_dt, curve, model, num_paths=1000, seed=8) != first
    # An odd number is rounded up, as the paths come in pairs
    assert swaption.value_mc(value_dt, curve, model, num_paths=999, seed=7) == first

    many = swaption.value_mc(value_dt, curve, model, num_paths=16000, seed=7)
    assert many.std_err == pytest.approx(first.std_err / 4.0, rel=0.2)


########################################################################################


def test_invalid_inputs():

    model = G2PlusPlus(0.5, 0.015, 0.05, 0.012, -0.7)
    swaption = _swaption(PAY, BERMUDAN)

    with pytest.raises(FinError, match="G2PlusPlus"):
        swaption.value_mc(value_dt, curve, HWTree(0.01, 0.05, 100))

    with pytest.raises(FinError, match="paths"):
        swaption.value_mc(value_dt, curve, model, num_paths=2)

    with pytest.raises(FinError, match="degree"):
        swaption.value_mc(value_dt, curve, model, poly_degree=-1)


########################################################################################
