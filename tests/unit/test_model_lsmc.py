import pytest
from pytest import approx

from financepy.utils.error import FinError
from financepy.utils.global_types import OptionTypes
from financepy.utils.date import Date
from financepy.utils.global_vars import G_DAYS_IN_YEAR
from financepy.models.equity_crr_tree import crr_tree_val_avg
from financepy.models.equity_lsmc import equity_lsmc, BoundaryFitTypes
from financepy.products.equity.equity_vanilla_option import EquityVanillaOption
from financepy.models.black_scholes import BlackScholes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve


NUM_STEPS = 300
NUM_PATHS = 20000

########################################################################################


def test_american_call():
    """
    Check finite difference method gives similar result to binomial tree
    """
    spot_price = 50.0
    strike_price = 50.0
    risk_free_rate = 0.06
    dividend_yield = 0.00
    volatility = 0.40
    value_dt = Date(1, 1, 2016)
    expiry_dt = Date(1, 1, 2017)
    # TODO MAKE WORK WITH EUROPEAN OPTIONS
    opt_type = OptionTypes.AMERICAN_CALL

    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    num_steps_per_year = NUM_STEPS
    num_paths = NUM_PATHS
    poly_degree = 5

    v_ls = equity_lsmc(
        spot_price,
        risk_free_rate,
        dividend_yield,
        volatility,
        num_steps_per_year,
        num_paths,
        time_to_expiry,
        opt_type.value,
        strike_price,
        poly_degree,
        BoundaryFitTypes.LAGUERRE.value,
        0,
        0,
    )

    value = crr_tree_val_avg(
        spot_price,
        risk_free_rate,  # continuously compounded
        dividend_yield,  # continuously compounded
        volatility,  # Black scholes volatility
        num_steps_per_year,
        time_to_expiry,
        opt_type.value,
        strike_price,
        True
    )

    # FIGURE OUT WHY THIS FAILS
    # assert v_ls == approx(value['value'], abs=1e-1)


########################################################################################


def test_american_put():
    """
    Check finite difference method gives similar result to binomial tree
    """
    spot_price = 50.0
    strike_price = 50.0
    risk_free_rate = 0.06
    dividend_yield = 0.00
    volatility = 0.20
    value_dt = Date(1, 1, 2016)
    expiry_dt = Date(1, 1, 2017)
    # TODO MAKE WORK WITH EUROPEAN OPTIONS
    opt_type = OptionTypes.AMERICAN_PUT

    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    num_steps_per_year = NUM_STEPS
    num_paths = NUM_PATHS
    poly_degree = 5

    v_ls = equity_lsmc(
        spot_price,
        risk_free_rate,
        dividend_yield,
        volatility,
        num_steps_per_year,
        num_paths,
        time_to_expiry,
        opt_type.value,
        strike_price,
        poly_degree,
        BoundaryFitTypes.LAGUERRE.value,
        0,
        0,
    )

    value = crr_tree_val_avg(
        spot_price,
        risk_free_rate,  # continuously compounded
        dividend_yield,  # continuously compounded
        volatility,  # Black scholes volatility
        num_steps_per_year,
        time_to_expiry,
        opt_type.value,
        strike_price,
        True
    )
    assert v_ls == approx(value["value"], abs=2e-1)


########################################################################################


def test_call_option():
    """
    Check finite difference method gives similar result to BlackScholes model
    """
    expiry_dt = Date(1, 7, 2015)
    strike_price = 100.0
    opt_type = OptionTypes.EUROPEAN_CALL
    call_option = EquityVanillaOption(expiry_dt, strike_price, opt_type)

    value_dt = Date(1, 1, 2015)
    spot_price = 100
    volatility = 0.20
    risk_free_rate = 0.05
    dividend_yield = 0.01
    num_steps_per_year = NUM_STEPS
    num_paths = NUM_PATHS
    poly_degree = 5
    model = BlackScholes(volatility)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    discount_curve = FlatDiscountCurve(value_dt, risk_free_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

    # Call option
    v0 = call_option.value(value_dt, spot_price, discount_curve, dividend_curve, model)

    v_ls = equity_lsmc(
        spot_price,
        risk_free_rate,
        dividend_yield,
        volatility,
        num_steps_per_year,
        num_paths,
        time_to_expiry,
        opt_type.value,
        strike_price,
        poly_degree,
        BoundaryFitTypes.LAGUERRE.value,
        0,
        0,
    )
    assert v_ls == approx(v0, 1e-1)


########################################################################################


def test_put_option():
    """
    Check finite difference method gives similar result to BlackScholes model
    """
    expiry_dt = Date(1, 7, 2015)
    strike_price = 100.0
    opt_type = OptionTypes.EUROPEAN_PUT
    put_option = EquityVanillaOption(expiry_dt, strike_price, opt_type)

    value_dt = Date(1, 1, 2015)
    spot_price = 100
    volatility = 0.20
    risk_free_rate = 0.05
    dividend_yield = 0.1
    num_steps_per_year = NUM_STEPS
    num_paths = NUM_PATHS
    poly_degree = 5
    model = BlackScholes(volatility)
    time_to_expiry = (expiry_dt - value_dt) / G_DAYS_IN_YEAR
    discount_curve = FlatDiscountCurve(value_dt, risk_free_rate)
    dividend_curve = FlatDiscountCurve(value_dt, dividend_yield)

    # Call option
    v0 = put_option.value(value_dt, spot_price, discount_curve, dividend_curve, model)
    v_ls = equity_lsmc(
        spot_price,
        risk_free_rate,
        dividend_yield,
        volatility,
        num_steps_per_year,
        num_paths,
        time_to_expiry,
        opt_type.value,
        strike_price,
        poly_degree,
        BoundaryFitTypes.LAGUERRE.value,
        0,
        0,
    )

    assert v_ls == approx(v0, 1e-1)


########################################################################################


def test_sobol_draws_do_not_depend_on_the_seed():
    """use_sobol must select the Sobol sequence, which ignores the seed."""

    kwargs = dict(
        spot_price=100.0,
        risk_free_rate=0.05,
        dividend_yield=0.0,
        sigma=0.2,
        num_paths=2000,
        num_steps_per_year=10,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=100.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.POLYNOMIAL.value,
    )

    sobol_one = equity_lsmc(seed=101, use_sobol=True, **kwargs)
    sobol_two = equity_lsmc(seed=202, use_sobol=True, **kwargs)

    assert sobol_one == sobol_two

    pseudo_one = equity_lsmc(seed=101, use_sobol=False, **kwargs)
    pseudo_two = equity_lsmc(seed=202, use_sobol=False, **kwargs)

    assert pseudo_one != pseudo_two


def test_sobol_price_is_close_to_the_pseudo_random_price():
    """The Sobol sequence must price the same option, not a different one."""

    kwargs = dict(
        spot_price=100.0,
        risk_free_rate=0.05,
        dividend_yield=0.0,
        sigma=0.2,
        num_paths=20000,
        num_steps_per_year=50,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=100.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.POLYNOMIAL.value,
    )

    sobol = equity_lsmc(seed=101, use_sobol=True, **kwargs)
    pseudo = equity_lsmc(seed=101, use_sobol=False, **kwargs)

    assert sobol == approx(pseudo, rel=0.03)


########################################################################################


def test_all_boundary_fit_types_and_degrees():
    """All 6 polynomial bases and degrees 0, 1, 3, 5 price American put/call cleanly."""
    spot = 50.0
    strike = 50.0
    r = 0.06
    q = 0.04
    sigma = 0.40
    t_exp = 1.0
    num_paths = 4096
    num_steps = 25

    ref_put = crr_tree_val_avg(
        spot, r, q, sigma, 100, t_exp, OptionTypes.AMERICAN_PUT.value, strike, True
    )["value"]

    fit_types = [
        BoundaryFitTypes.HERMITE_E,
        BoundaryFitTypes.LAGUERRE,
        BoundaryFitTypes.HERMITE,
        BoundaryFitTypes.LEGENDRE,
        BoundaryFitTypes.CHEBYCHEV,
        BoundaryFitTypes.POLYNOMIAL,
    ]

    for fit_type in fit_types:
        for deg in [0, 1, 2, 3, 5]:
            v_put = equity_lsmc(
                spot_price=spot,
                risk_free_rate=r,
                dividend_yield=q,
                sigma=sigma,
                num_paths=num_paths,
                num_steps_per_year=num_steps,
                time_to_expiry=t_exp,
                opt_type_value=OptionTypes.AMERICAN_PUT.value,
                strike_price=strike,
                poly_degree=deg,
                fit_type_value=fit_type.value,
                use_sobol=False,
                seed=42,
            )
            if deg == 0:
                assert 6.0 < v_put < ref_put
            else:
                assert v_put == approx(ref_put, abs=0.25)

        v_call_sobol = equity_lsmc(
            spot_price=spot,
            risk_free_rate=r,
            dividend_yield=q,
            sigma=sigma,
            num_paths=num_paths,
            num_steps_per_year=num_steps,
            time_to_expiry=t_exp,
            opt_type_value=OptionTypes.AMERICAN_CALL.value,
            strike_price=strike,
            poly_degree=3,
            fit_type_value=fit_type.value,
            use_sobol=True,
            seed=42,
        )
        assert v_call_sobol >= 7.5
        assert v_call_sobol <= 8.5


########################################################################################


def test_lsmc_edge_cases_and_validation():
    """Edge cases: odd num_paths, single step, T=0, deep ITM/OTM, zero vol, errors."""
    # Odd num_paths rounds up cleanly
    v_odd = equity_lsmc(
        spot_price=50.0,
        risk_free_rate=0.06,
        dividend_yield=0.04,
        sigma=0.30,
        num_paths=1001,
        num_steps_per_year=10,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=50.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.LAGUERRE.value,
        use_sobol=False,
        seed=7,
    )
    v_even = equity_lsmc(
        spot_price=50.0,
        risk_free_rate=0.06,
        dividend_yield=0.04,
        sigma=0.30,
        num_paths=1002,
        num_steps_per_year=10,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=50.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.LAGUERRE.value,
        use_sobol=False,
        seed=7,
    )
    assert v_odd == v_even

    # Single time step skips backward induction
    v_1step = equity_lsmc(
        spot_price=50.0,
        risk_free_rate=0.06,
        dividend_yield=0.04,
        sigma=0.30,
        num_paths=2048,
        num_steps_per_year=1,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=50.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.HERMITE_E.value,
        use_sobol=False,
        seed=42,
    )
    assert v_1step > 5.0

    # Zero time to expiry returns intrinsic value
    v_t0_put = equity_lsmc(
        spot_price=45.0,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        sigma=0.25,
        num_paths=1024,
        num_steps_per_year=10,
        time_to_expiry=0.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=50.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.POLYNOMIAL.value,
        use_sobol=False,
        seed=42,
    )
    assert v_t0_put == approx(5.0, abs=1e-12)

    # Deep ITM American call respects immediate exercise lower bound S - K
    v_deep_itm = equity_lsmc(
        spot_price=150.0,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        sigma=0.20,
        num_paths=2048,
        num_steps_per_year=10,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_CALL.value,
        strike_price=50.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.LAGUERRE.value,
        use_sobol=False,
        seed=42,
    )
    assert v_deep_itm >= 100.0

    # Deep OTM option has fewer ITM paths than poly_degree + 1
    v_deep_otm = equity_lsmc(
        spot_price=50.0,
        risk_free_rate=0.05,
        dividend_yield=0.0,
        sigma=0.10,
        num_paths=1024,
        num_steps_per_year=5,
        time_to_expiry=0.25,
        opt_type_value=OptionTypes.AMERICAN_CALL.value,
        strike_price=500.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.HERMITE.value,
        use_sobol=False,
        seed=42,
    )
    assert v_deep_otm == 0.0

    # Zero volatility deterministic path (xmax == xmin -> u = 0.0)
    v_zero_vol = equity_lsmc(
        spot_price=50.0,
        risk_free_rate=0.06,
        dividend_yield=0.02,
        sigma=0.0,
        num_paths=1024,
        num_steps_per_year=10,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=60.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.LEGENDRE.value,
        use_sobol=False,
        seed=42,
    )
    assert v_zero_vol == approx(10.0, abs=1e-12)

    # Deterministic seed reproducibility
    kwargs = dict(
        spot_price=100.0,
        risk_free_rate=0.05,
        dividend_yield=0.02,
        sigma=0.25,
        num_paths=2048,
        num_steps_per_year=12,
        time_to_expiry=1.0,
        opt_type_value=OptionTypes.AMERICAN_PUT.value,
        strike_price=100.0,
        poly_degree=3,
        fit_type_value=BoundaryFitTypes.CHEBYCHEV.value,
        use_sobol=False,
    )
    v_a = equity_lsmc(seed=123, **kwargs)
    v_b = equity_lsmc(seed=123, **kwargs)
    v_c = equity_lsmc(seed=456, **kwargs)
    assert v_a == v_b
    assert v_a != v_c

    # Validation errors
    with pytest.raises(ValueError):
        equity_lsmc(
            spot_price=50.0,
            risk_free_rate=0.05,
            dividend_yield=0.0,
            sigma=0.20,
            num_paths=100,
            num_steps_per_year=5,
            time_to_expiry=1.0,
            opt_type_value=OptionTypes.AMERICAN_PUT.value,
            strike_price=50.0,
            poly_degree=3,
            fit_type_value=999,
            use_sobol=False,
            seed=42,
        )

    with pytest.raises(FinError):
        equity_lsmc(
            spot_price=50.0,
            risk_free_rate=0.05,
            dividend_yield=0.0,
            sigma=0.20,
            num_paths=0,
            num_steps_per_year=5,
            time_to_expiry=1.0,
            opt_type_value=OptionTypes.AMERICAN_PUT.value,
            strike_price=50.0,
            poly_degree=3,
            fit_type_value=BoundaryFitTypes.POLYNOMIAL.value,
            use_sobol=False,
            seed=42,
        )

    with pytest.raises(FinError):
        equity_lsmc(
            spot_price=50.0,
            risk_free_rate=0.05,
            dividend_yield=0.0,
            sigma=0.20,
            num_paths=100,
            num_steps_per_year=5,
            time_to_expiry=1.0,
            opt_type_value=OptionTypes.AMERICAN_PUT.value,
            strike_price=50.0,
            poly_degree=-1,
            fit_type_value=BoundaryFitTypes.POLYNOMIAL.value,
            use_sobol=False,
            seed=42,
        )

    with pytest.raises(FinError):
        equity_lsmc(
            spot_price=50.0,
            risk_free_rate=0.05,
            dividend_yield=0.0,
            sigma=0.20,
            num_paths=100,
            num_steps_per_year=5,
            time_to_expiry=-0.5,
            opt_type_value=OptionTypes.AMERICAN_PUT.value,
            strike_price=50.0,
            poly_degree=3,
            fit_type_value=BoundaryFitTypes.POLYNOMIAL.value,
            use_sobol=False,
            seed=42,
        )

