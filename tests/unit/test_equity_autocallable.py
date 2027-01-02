import numpy as np
import pytest

from financepy.utils.date import Date
from financepy.utils.error import FinError
from financepy.utils.frequency import FrequencyTypes
from financepy.utils.global_types import BarrierTypes, DigitalOptionTypes, KnockInTypes, OptionTypes
from financepy.market.curves.flat_discount_curve import FlatDiscountCurve
from financepy.models.black_scholes import BlackScholes
from financepy.products.equity.equity_autocallable import EquityAutocallable
from financepy.products.equity.equity_barrier_option import EquityBarrierOption
from financepy.products.equity.equity_digital_option import EquityDigitalOption

START_DT = Date(1, 2, 2021)
MATURITY_DT = Date(1, 2, 2024)
S0 = 100.0
DISCOUNT_CURVE = FlatDiscountCurve(START_DT, 0.03)
DIVIDEND_CURVE = FlatDiscountCurve(START_DT, 0.01)
MODEL = BlackScholes(0.25)


def note(**kwargs):
    return EquityAutocallable(START_DT, MATURITY_DT, FrequencyTypes.QUARTERLY, **kwargs)


def value(product, model=MODEL):
    return product.value_mc(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, model)


def assert_close_mc(result, expected):
    # Within four standard errors, plus a small absolute tolerance
    assert abs(result.value - expected) < 4.0 * result.std_err + 1.0e-4


def test_never_called_without_coupons_is_a_zero_coupon_bond():
    product = note(coupon=0.0, autocall_barrier=np.inf)
    result = value(product)
    assert result.value == pytest.approx(DISCOUNT_CURVE.df(product.observation_dts[-1]), abs=1e-12)
    assert result.std_err == pytest.approx(0.0, abs=1e-14)


def test_called_on_the_first_date():
    product = note(coupon=0.02, autocall_barrier=0.0, notional=1000.0)
    result = value(product)
    assert result.value == pytest.approx(1020.0 * DISCOUNT_CURVE.df(product.observation_dts[0]), abs=1e-10)


def test_continuous_knock_in_matches_down_and_in_put():
    # Never called and no coupons: notional at maturity minus a down-and-in put
    # struck at the initial price, per unit of the initial price.
    product = note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7)
    expiry_dt = product.observation_dts[-1]
    put = EquityBarrierOption(expiry_dt, S0, BarrierTypes.DOWN_AND_IN_PUT, 0.7 * S0, num_obs_per_year=10**9)
    put_value = put.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    assert_close_mc(value(product), DISCOUNT_CURVE.df(expiry_dt) - put_value / S0)


def test_knock_in_at_maturity_matches_digital_puts():
    # Loss (1 - S_T / S0) when S_T is below the barrier: a cash-or-nothing put
    # minus an asset-or-nothing put per unit of the initial price.
    product = note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7, knock_in_type=KnockInTypes.AT_MATURITY)
    expiry_dt = product.observation_dts[-1]
    cash = EquityDigitalOption(expiry_dt, 70.0, OptionTypes.EUROPEAN_PUT, DigitalOptionTypes.CASH_OR_NOTHING)
    asset = EquityDigitalOption(expiry_dt, 70.0, OptionTypes.EUROPEAN_PUT, DigitalOptionTypes.ASSET_OR_NOTHING)
    loss = cash.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL) - asset.value(
        START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL
    ) / S0
    assert_close_mc(value(product), DISCOUNT_CURVE.df(expiry_dt) - loss)


def test_coupons_match_a_strip_of_digital_calls():
    product = note(coupon=0.01, autocall_barrier=np.inf, coupon_barrier=0.8)
    strip = sum(
        EquityDigitalOption(dt, 80.0, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING).value(
            START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL
        )
        for dt in product.observation_dts
    )
    expected = DISCOUNT_CURVE.df(product.observation_dts[-1]) + 0.01 * strip
    assert_close_mc(value(product), expected)


def forward(dt):
    """Forward price per unit of the initial price"""
    return DIVIDEND_CURVE.df(dt) / DISCOUNT_CURVE.df(dt)


def test_memory_pays_missed_coupons():
    # With almost no volatility the stock follows its forward, which rises. A
    # coupon barrier between the first two forwards misses the first coupon.
    tiny_vol = BlackScholes(1e-10)
    dts = note(coupon=0.0).observation_dts
    barrier = 0.5 * (forward(dts[0]) + forward(dts[1]))
    df = [DISCOUNT_CURVE.df(dt) for dt in dts]

    plain = value(note(coupon=0.01, autocall_barrier=np.inf, coupon_barrier=barrier), tiny_vol)
    memory = value(note(coupon=0.01, autocall_barrier=np.inf, coupon_barrier=barrier, memory=True), tiny_vol)

    assert plain.value == pytest.approx(df[-1] + 0.01 * sum(df[1:]), abs=1e-9)
    assert memory.value == pytest.approx(df[-1] + 0.01 * (2 * df[1] + sum(df[2:])), abs=1e-9)


def test_step_down_barrier_and_snowball_coupon():
    # Not callable on the first two dates, then a barrier the stock reaches on
    # the third: called there, with three coupons when they accumulate.
    tiny_vol = BlackScholes(1e-10)
    dts = note(coupon=0.0).observation_dts
    barriers = [np.inf, np.inf] + [forward(dts[2]) - 1e-6] * (len(dts) - 2)
    df3 = DISCOUNT_CURVE.df(dts[2])

    single = value(note(coupon=0.02, autocall_barrier=barriers), tiny_vol)
    snowball = value(note(coupon=0.02, autocall_barrier=barriers, memory=True), tiny_vol)

    assert single.value == pytest.approx(1.02 * df3, abs=1e-9)
    assert snowball.value == pytest.approx(1.06 * df3, abs=1e-9)


def test_phoenix_lies_between_bond_and_par_and_is_reproducible():
    product = note(coupon=0.02, autocall_barrier=1.0, coupon_barrier=0.7, memory=True, knock_in_barrier=0.6)
    result = value(product)
    assert 0.8 < result.value < 1.1
    assert result.std_err < 2e-3
    assert value(product) == result
    assert product.value(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL) == result.value


def yearly_note(maturity_dt=MATURITY_DT, **kwargs):
    # A late first date and few dates keep the noise of delta and gamma small
    return EquityAutocallable(START_DT, maturity_dt, FrequencyTypes.ANNUAL, notional=1000.0, **kwargs)


def assert_delta_and_gamma(product, expected_value, tol_delta, tol_gamma, model=MODEL, s0=S0):
    # Against central differences of the closed-form value, in which the stock
    # price moves and the barriers stay. The tolerances are about five standard
    # deviations of the simulation noise.
    h = 0.001 * s0
    v_dn, v, v_up = (expected_value(s) for s in (s0 - h, s0, s0 + h))
    args = (START_DT, s0, DISCOUNT_CURVE, DIVIDEND_CURVE, model)
    delta = product.delta(*args, num_paths=500_000)
    gamma = product.gamma(*args, num_paths=500_000)
    assert delta == pytest.approx((v_up - v_dn) / (2.0 * h), abs=tol_delta)
    assert gamma == pytest.approx((v_up - 2.0 * v + v_dn) / h**2, abs=tol_gamma)


@pytest.mark.parametrize(
    "maturity_dt, tol_delta, tol_gamma", [(MATURITY_DT, 0.02, 0.0003), (Date(5, 2, 2024), 0.3, 0.05)]
)
def test_delta_and_gamma_with_a_coupon_barrier(maturity_dt, tol_delta, tol_gamma):
    # Never called: a zero-coupon bond and a strip of digital calls. The second
    # note has its first date after four days, so its noise is larger.
    product = yearly_note(maturity_dt, coupon=0.05, autocall_barrier=np.inf, coupon_barrier=0.95)
    digitals = [
        EquityDigitalOption(dt, 0.95 * S0, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING)
        for dt in product.observation_dts
    ]

    def expected_value(s):
        strip = sum(d.value(START_DT, s, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL) for d in digitals)
        return 1000.0 * DISCOUNT_CURVE.df(product.observation_dts[-1]) + 50.0 * strip

    assert_delta_and_gamma(product, expected_value, tol_delta, tol_gamma)


def test_delta_and_gamma_with_a_continuous_knock_in():
    # A zero-coupon bond minus down-and-in puts struck at the initial price
    product = yearly_note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7)
    expiry_dt = product.observation_dts[-1]
    put = EquityBarrierOption(expiry_dt, S0, BarrierTypes.DOWN_AND_IN_PUT, 0.7 * S0, num_obs_per_year=10**9)

    def expected_value(s):
        put_value = put.value(START_DT, s, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
        return 1000.0 * (DISCOUNT_CURVE.df(expiry_dt) - put_value / S0)

    assert_delta_and_gamma(product, expected_value, tol_delta=0.07, tol_gamma=0.003)


def test_delta_and_gamma_when_coupon_and_loss_cancel():
    # One date. The gammas of the digital call for the coupon and of the
    # down-and-in put for the loss almost cancel.
    expiry_dt = START_DT.add_days(91)
    product = yearly_note(expiry_dt, coupon=0.05, autocall_barrier=1.05, knock_in_barrier=0.916)
    digital = EquityDigitalOption(
        expiry_dt, 105.0, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING
    )
    put = EquityBarrierOption(expiry_dt, S0, BarrierTypes.DOWN_AND_IN_PUT, 91.6, num_obs_per_year=10**9)
    model = BlackScholes(0.08)

    def expected_value(s):
        args = (START_DT, s, DISCOUNT_CURVE, DIVIDEND_CURVE, model)
        return 1000.0 * DISCOUNT_CURVE.df(expiry_dt) + 50.0 * digital.value(*args) - 10.0 * put.value(*args)

    assert_delta_and_gamma(product, expected_value, tol_delta=0.08, tol_gamma=0.02, model=model)


@pytest.mark.parametrize(
    "index, barrier, volatility, s0", [(0, 0.98, 0.1, 10000.0), (1, 1.0, 0.25, 0.01), (0, 1.0, 0.01, 100.0)]
)
def test_delta_gamma_and_vanna_with_an_autocall_barrier(index, barrier, volatility, s0):
    # Callable on one date only, and the coupon is only paid with the call: a
    # zero-coupon bond plus a digital call that pays par and the coupon early
    # instead of par at maturity
    barriers = [np.inf, np.inf, np.inf]
    barriers[index] = barrier
    product = yearly_note(coupon=0.05, autocall_barrier=barriers, coupon_barrier=np.inf)
    call_dt = product.observation_dts[index]
    df_call, df_last = DISCOUNT_CURVE.df(call_dt), DISCOUNT_CURVE.df(product.observation_dts[-1])
    payoff = 1000.0 * (1.05 - df_last / df_call)
    digital = EquityDigitalOption(
        call_dt, barrier * s0, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING
    )
    model = BlackScholes(volatility)

    def expected_value(s):
        return 1000.0 * df_last + payoff * digital.value(START_DT, s, DISCOUNT_CURVE, DIVIDEND_CURVE, model)

    # The noise is in proportion to the delta of the digital call at its
    # barrier, where the normal density is 0.4
    sd = volatility * s0 * np.sqrt(index + 1.0)
    size = 0.4 * payoff * df_call / sd
    assert_delta_and_gamma(product, expected_value, 0.012 * size, 0.012 * size / sd, model, s0)

    args = (START_DT, s0, DISCOUNT_CURVE, DIVIDEND_CURVE, model)
    assert product.vanna(*args) == pytest.approx(payoff * digital.vanna(*args), abs=0.05 * size / volatility)


def test_delta_and_gamma_of_a_phoenix_with_memory():
    # Two dates: integrate over the stock price on the first one. On the second
    # one the coupons are digital calls and the loss is made of digital puts.
    product = yearly_note(
        Date(1, 2, 2023),
        coupon=0.06,
        autocall_barrier=1.0,
        coupon_barrier=0.8,
        memory=True,
        knock_in_barrier=0.7,
        knock_in_type=KnockInTypes.AT_MATURITY,
    )
    dt1, dt2 = product.observation_dts
    log_s1 = np.linspace(np.log(S0) - 1.5, np.log(S0) + 1.5, 3001)
    s1 = np.exp(log_s1)

    def digital(barrier, option_type, payoff):
        option = EquityDigitalOption(dt2, barrier, option_type, payoff)
        return option.value(dt1, s1, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)

    coupon = 0.06 * digital(80.0, OptionTypes.EUROPEAN_CALL, DigitalOptionTypes.CASH_OR_NOTHING)
    loss = digital(70.0, OptionTypes.EUROPEAN_PUT, DigitalOptionTypes.CASH_OR_NOTHING)
    loss -= digital(70.0, OptionTypes.EUROPEAN_PUT, DigitalOptionTypes.ASSET_OR_NOTHING) / S0
    df2 = DISCOUNT_CURVE.df(dt2) / DISCOUNT_CURVE.df(dt1)
    not_called = np.where(s1 >= 80.0, 0.06 + coupon, 2.0 * coupon) + df2 - loss
    value_1 = np.where(s1 >= 100.0, 1.06, not_called)
    variance = MODEL.volatility**2 * (dt1 - START_DT) / 365.0

    def expected_value(s):
        x = log_s1 - np.log(s * forward(dt1)) + 0.5 * variance
        density = np.exp(-0.5 * x**2 / variance) / np.sqrt(2.0 * np.pi * variance)
        return 1000.0 * DISCOUNT_CURVE.df(dt1) * np.sum(density * value_1) * (log_s1[1] - log_s1[0])

    assert_close_mc(value(product), expected_value(S0))
    assert_delta_and_gamma(product, expected_value, tol_delta=0.07, tol_gamma=0.005)


@pytest.mark.parametrize("greek", ["delta", "gamma", "vanna"])
def test_greeks_pass_their_keywords_on(greek):
    calculate = getattr(yearly_note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7), greek)
    args = (START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    result = calculate(*args, num_paths=1000)
    assert calculate(*args, num_paths=1000, seed=4242) == result
    assert calculate(*args, num_paths=1000, seed=1) != result
    assert calculate(*args, num_paths=2000) != result


def test_rounding_does_not_disturb_delta_and_gamma():
    # One date after one year and one pair of paths, with a simulated price that
    # is exactly on the barrier. It must stay there when the stock moves,
    # otherwise gamma is above 1e10.
    curve = FlatDiscountCurve(START_DT, 0.0)
    for seed in range(20):
        z = np.random.default_rng(seed).standard_normal()
        product = yearly_note(Date(1, 2, 2022), coupon=0.05, autocall_barrier=np.exp(-0.03125 + 0.25 * z))
        assert abs(product.gamma(START_DT, 1.0, curve, curve, MODEL, num_paths=2, seed=seed)) < 1.0e6

    product = yearly_note(coupon=0.05, autocall_barrier=np.inf, coupon_barrier=0.95)
    for greek in (product.delta, product.gamma):
        expected = greek(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
        assert greek(START_DT, np.float32(S0), DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL) == expected


def test_delta_and_gamma_draw_their_paths_once():
    # A generator as the seed, like seed=None, gives other paths on every draw
    product = yearly_note(coupon=0.0, autocall_barrier=np.inf, knock_in_barrier=0.7)
    args = (START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    for greek in (product.delta, product.gamma):
        result = greek(*args, num_paths=1000)
        assert greek(*args, num_paths=1000, seed=np.random.default_rng(4242)) == result


def test_bad_inputs_raise():
    with pytest.raises(FinError):
        note(coupon=0.01, autocall_barrier=[1.0, 1.0])
    with pytest.raises(FinError):
        note(coupon=0.01, knock_in_barrier=1.2)
    with pytest.raises(FinError):
        EquityAutocallable(MATURITY_DT, START_DT, FrequencyTypes.QUARTERLY, 0.01)
    product = note(coupon=0.01)
    with pytest.raises(FinError):
        product.value_mc(START_DT.add_days(1), S0, DISCOUNT_CURVE, DIVIDEND_CURVE, MODEL)
    for model in (None, BlackScholes(0.0001)):
        with pytest.raises(FinError):
            product.delta(START_DT, S0, DISCOUNT_CURVE, DIVIDEND_CURVE, model)
