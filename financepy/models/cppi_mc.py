# Copyright (C) 2026 Dominic O'Kane

from typing import Union

import numpy as np
from scipy.special import ndtr

from ..utils.global_vars import G_SMALL

########################################################################################


def shortfall_put(stock, strike, std_dev):
    """Black-Scholes value of a put on the stock, which pays the shortfall at the
    end of a period. The strike is given as its present value."""

    strike = np.maximum(strike, 0.0)
    std_dev = np.maximum(std_dev, G_SMALL)
    ratio = np.maximum(stock, G_SMALL) / np.maximum(strike, G_SMALL)
    d1 = np.log(ratio) / std_dev + 0.5 * std_dev
    return strike * ndtr(std_dev - d1) - stock * ndtr(-d1)


########################################################################################


def cppi_value_no_limit(
    times: np.ndarray,
    dfs: np.ndarray,
    portfolio_value: float,
    stock_value: Union[float, None],
    guarantee: float,
    multiplier: float,
    volatility: float,
) -> float:
    """Exact value of the higher of the portfolio value at the last time and the
    guarantee, if the exposure has no limit. See cppi_mc for the strategy and the
    arguments.

    The payoff is the guarantee plus the cushion if that is positive. The present
    value of the cushion C is the same at the end of a period on average, so its
    positive part is worth C plus the put on the shortfall. On a rebalancing date
    the stock is multiplier x C. So if a negative cushion is counted as zero then
    the cushion grows on average by the factor

        1 + put with stock = multiplier and strike = multiplier - 1

    in each period, and the factors are multiplied. The first period can start
    with another value of the stock. Balder, Brandl and Mahayni (2009) treat the
    same strategy."""

    floor = guarantee * dfs[-1]
    cushion = portfolio_value - floor

    if stock_value is None:
        stock_value = max(multiplier * cushion, 0.0)

    std_devs = volatility * np.sqrt(np.diff(times, prepend=0.0))
    cushion += shortfall_put(stock_value, stock_value - cushion, std_devs[0])
    growth = 1.0 + shortfall_put(multiplier, multiplier - 1.0, std_devs[1:])

    return floor + cushion * np.prod(growth)


########################################################################################


def cppi_mc(
    times: np.ndarray,
    dfs: np.ndarray,
    portfolio_value: float,
    stock_value: Union[float, None],
    guarantee: float,
    multiplier: float,
    max_exposure: Union[float, None],
    volatility: float,
    num_paths: int,
    seed: int,
):
    """Simulate a portfolio that follows constant proportion portfolio
    insurance (CPPI). Returns two arrays with one entry per path: the portfolio
    value at the last time, and an estimate of the present value of its
    shortfall below the guarantee.

    The portfolio V holds a stock and a riskless bond. On each rebalancing date
    the rule of Black and Perold (1992) sets

        floor    F = guarantee x discount factor to the last time
        cushion  C = V - F
        exposure E = multiplier x C, but at least 0 and at most max_exposure x V

    where E is the value of the stock and V - E that of the bond. If E is above
    V then the difference is borrowed at the riskless rate. The holdings do not
    change until the next date, so a large fall of the stock can take V below
    F. Then E is zero, and V stays below F because both grow at the same rate.

    times are the ends of the periods in years and dfs the discount factors to
    them. The portfolio is rebalanced at time 0 and at all times but the last.
    If stock_value is given then the first period starts with that value of the
    stock instead of E.

    The stock is lognormal and its dividends are reinvested, so it grows at the
    riskless rate on average. It is simulated exactly over each period.

    If few paths fall below the floor then an average over them is noisy. So
    each path adds in every period the Black-Scholes value of the shortfall at
    the end of the period instead, until the portfolio is below the floor. The
    expected value is the same. The shortfall is a put on the stock, and
    the present value of its strike is E - C."""

    rng = np.random.default_rng(seed)
    portfolio = np.full(num_paths, float(portfolio_value))
    shortfall = np.zeros(num_paths)
    t_prev = 0.0
    df_prev = 1.0

    for i, (t, df) in enumerate(zip(times, dfs)):

        cushion = portfolio - guarantee * dfs[-1] / df_prev

        if i == 0 and stock_value is not None:
            stock = np.full(num_paths, float(stock_value))
        else:
            stock = multiplier * cushion
            if max_exposure is not None:
                stock = np.minimum(stock, max_exposure * portfolio)
            stock = np.maximum(stock, 0.0)

        std_dev = volatility * np.sqrt(t - t_prev)
        put = shortfall_put(stock, stock - cushion, std_dev)

        # A path that fell below the floor in an earlier period is counted already
        if i > 0:
            put = np.where(cushion > 0.0, put, 0.0)

        shortfall += df_prev * put

        z = rng.standard_normal(num_paths)
        bond_growth = df_prev / df
        stock_growth = bond_growth * np.exp(std_dev * z - 0.5 * std_dev**2)
        portfolio = stock * stock_growth + (portfolio - stock) * bond_growth

        t_prev = t
        df_prev = df

    return portfolio, shortfall


########################################################################################
