##############################################################################
# Copyright (C) 2018, 2019, 2020 Dominic O'Kane
##############################################################################

# A lookback can only be valued with the spot on one side of its running
# minimum or maximum. side is 1 if the spot must be at or above that extreme
# and -1 if it must be at or below it. When a central spot bump would cross the
# extreme, these use second order one sided differences with the extreme fixed.


def lookback_delta(value, stock_price: float, extreme: float, side: int):
    """Delta of a lookback, where value(s) is its value at spot s."""

    bump = stock_price * 1e-3

    if side * (stock_price - extreme) >= bump:
        return (value(stock_price + bump) - value(stock_price - bump)) / (2.0 * bump)

    h = side * bump
    v0, v1, v2 = (value(stock_price + i * h) for i in range(3))
    return (-3.0 * v0 + 4.0 * v1 - v2) / (2.0 * h)


def lookback_gamma(value, stock_price: float, extreme: float, side: int):
    """Gamma of a lookback, where value(s) is its value at spot s."""

    bump = stock_price * 1e-3

    if side * (stock_price - extreme) >= bump:
        stencil = (-1, 0, 1)
    else:
        stencil = (0, side, 2 * side)

    v0, v1, v2 = (value(stock_price + i * bump) for i in stencil)
    return (v0 - 2.0 * v1 + v2) / bump**2
