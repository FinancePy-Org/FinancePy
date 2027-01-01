"""Curve-fitted two-factor Gaussian short-rate model (G2++)."""

from math import erf, exp, expm1, isfinite, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from ..utils.error import FinError


def _b(speed, dt):
    """Integral of exp(-speed * u) from zero to dt, including the zero limit."""
    return -expm1(-speed * dt) / speed if speed else dt


def _mixed(a, b, t):
    """Integral of exp(-a*u) B(b,u) du. Two forms avoid a small divisor."""
    if (a + b) * t < 0.1:
        # Divided difference of B when both speeds are small. The nth
        # coefficient is the sum of z**j * w**(n-j) divided by (n+2)!.
        z, w = -a * t, -(a + b) * t
        coefficient = power = 1.0
        factorial = 2.0
        value = 0.5
        for n in range(1, 11):
            power *= w
            coefficient = z * coefficient + power
            factorial *= n + 2
            value += coefficient / factorial
        return t * t * value
    if b >= a:
        return (_b(a, t) - _b(a + b, t)) / b
    return (_b(a + b, t) - exp(-a * t) * _b(b, t)) / a


# The outer integral of _basket_put uses these points and weights for a standard
# normal variable. Beyond 8 standard deviations its density is below 1e-14.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_NODES = 8.0 * _NODES
_WEIGHTS = 8.0 * _WEIGHTS * np.exp(-_NODES**2 / 2) / sqrt(2 * np.pi)


def _basket_put(forwards, loadings):
    """Expected value of max(1 - S, 0) where S is a sum of lognormal variables

        S = sum_j forwards[j] * exp(-g_j.z - g_j.g_j / 2),  g_j = loadings[j]

    with positive forwards and z a pair of independent standard normals.

    The axes of z are rotated to (s, w), with s along the direction in which S
    changes most at z = 0. Given w, log(S) is a convex function of s, so S < 1
    on one interval of s, whose ends are roots, and the integral over s is then a
    sum of normal probabilities. The integral over w is done numerically. Its
    integrand is smooth because S does not depend on w to first order, also when
    the two factors are almost perfectly correlated."""

    direction = forwards @ loadings
    length = np.hypot(*direction)
    c, d = direction / length if length > 0.0 else (1.0, 0.0)
    along = loadings @ np.array([c, d])
    across = loadings @ np.array([-d, c])

    # Expected value of each term given w, one row for each w
    terms = forwards * np.exp(-np.outer(_NODES, across) - across**2 / 2)
    log_terms = np.log(terms) - along**2 / 2
    limit = 9.0 + np.max(np.abs(along))

    def end_of_interval(side):
        """Newton iterations for log(S) = 0 from the end of the range of s on the
        given side. They do not pass the root, because log(S) is convex."""
        s = np.full(len(_NODES), side * limit)
        for _ in range(100):
            exponents = log_terms - np.outer(s, along)
            largest = exponents.max(axis=1)
            scaled = np.exp(exponents - largest[:, None])
            total = scaled.sum(axis=1)
            log_sum = largest + np.log(total)
            slope = -(scaled @ along) / total
            outside = log_sum > 0.0
            # If log(S) > 0 rises towards the other side then there is no root
            towards_root = side * slope > 0.0
            step = np.zeros_like(s)
            solve = outside & towards_root
            step[solve] = log_sum[solve] / slope[solve]
            step[outside & ~towards_root] = side * 2.0 * limit
            new_s = np.clip(s - step, -limit, limit)
            converged = np.max(np.abs(new_s - s)) < 1e-13 * limit
            s = new_s
            if converged:
                break
        return s

    lower, upper = end_of_interval(-1.0), end_of_interval(1.0)
    upper = np.maximum(lower, upper)
    values = ndtr(upper) - ndtr(lower)
    shifted = ndtr(upper[:, None] + along) - ndtr(lower[:, None] + along)
    values -= np.sum(terms * shifted, axis=1)
    return max(float(_WEIGHTS @ values), 0.0)


class G2PlusPlus:
    """Two correlated Ornstein-Uhlenbeck factors with deterministic curve fit.

    Under the pricing measure, dx = -a*x*dt + sigma*dW1 and
    dy = -b*y*dt + eta*dW2, with instantaneous correlation rho.
    The short rate is x+y+phi(t), with x(0)=y(0)=0; phi fits the supplied
    initial discount curve. Times are measured in years and the curve must
    provide discount factors through df_t(time). Zero mean reversion and
    perfectly correlated factors are supported.
    """

    def __init__(self, a: float, sigma: float, b: float, eta: float, rho: float):
        if not all(isfinite(v) for v in (a, sigma, b, eta, rho)):
            raise FinError("G2++ parameters must be finite.")
        if min(a, b, sigma, eta) < 0.0 or abs(rho) > 1.0:
            raise FinError("Expected nonnegative speeds and volatilities and |rho| <= 1.")
        self.a, self.sigma, self.b, self.eta, self.rho = a, sigma, b, eta, rho

    def _covariance(self, t):
        vx = self.sigma**2 * _b(2 * self.a, t)
        vy = self.eta**2 * _b(2 * self.b, t)
        cxy = self.rho * self.sigma * self.eta * _b(self.a + self.b, t)
        return vx, vy, cxy

    def transition_moments(self, dt: float, x: float = 0.0, y: float = 0.0):
        """Mean vector and covariance of the exact conditional Gaussian transition."""
        if not isfinite(dt) or dt < 0.0:
            raise FinError("Expected a nonnegative time interval.")
        vx, vy, cxy = self._covariance(dt)
        return (np.array([exp(-self.a * dt) * x, exp(-self.b * dt) * y]),
                np.array([[vx, cxy], [cxy, vy]]))

    def _bond_variance(self, t, bx, by):
        # Variance of bx*x(t)+by*y(t). Both factors can nearly cancel.
        u, v = self.sigma * bx, self.eta * by
        if self.a == self.b:
            return ((u - v)**2 + 2 * (1 + self.rho) * u * v) * _b(2 * self.a, t)
        vx, vy, cxy = self._covariance(t)
        diagonal = bx**2 * vx + by**2 * vy
        variance = diagonal + 2 * bx * by * cxy
        if variance >= 1e-7 * diagonal:
            return variance
        # Evaluate the sum of squares directly, including near rho=-1.
        # Scaling by the slower decay keeps the integration interval useful
        # when both factors mean-revert well before expiry.
        slow, fast = sorted(((self.a, u), (self.b, v)))
        rate, amp = slow
        delta, other = fast[0] - rate, fast[1]
        scale = max(rate, 1 / t)

        def integrand(s):
            z = s / scale
            residual = (amp - other) - other * expm1(-delta * z)
            return exp(-2 * rate * z) * (
                residual**2 + 2 * (1 + self.rho) * amp * other * exp(-delta * z)
            )

        return quad(integrand, 0, min(t * scale, 100), epsabs=0, epsrel=1e-10)[0] / scale

    @staticmethod
    def _times(t, maturity):
        if not (isfinite(t) and isfinite(maturity) and 0 <= t <= maturity):
            raise FinError("Expected 0 <= time <= bond maturity.")

    def zcb(self, t: float, maturity: float, x: float, y: float, discount_curve):
        """Price at time t of a unit zero-coupon bond, given both current factors."""
        self._times(t, maturity)
        if t == maturity:
            return 1.0
        a, b, s, e = self.a, self.b, self.sigma, self.eta
        bx, by = _b(a, maturity - t), _b(b, maturity - t)
        # Under the t-forward measure the factors' mean is minus their
        # covariance with the time integral of x+y. This enforces curve fit
        # without differentiating the curve or subtracting large variances.
        cross = self.rho * s * e
        cx = s*s * _mixed(a, a, t) + cross * _mixed(a, b, t)
        cy = e*e * _mixed(b, b, t) + cross * _mixed(b, a, t)
        adjustment = bx * (x + cx) + by * (y + cy) + self._bond_variance(t, bx, by) / 2
        return discount_curve.df_t(maturity) / discount_curve.df_t(t) * exp(-adjustment)

    def option_on_zcb(self, expiry: float, maturity: float, strike: float,
                      face_amount: float, discount_curve):
        """Time-zero European call and put prices; strike is a cash amount."""
        self._times(expiry, maturity)
        if not (isfinite(strike) and isfinite(face_amount) and strike >= 0 and face_amount > 0):
            raise FinError("Expected a nonnegative strike and positive face amount.")
        spot = face_amount * discount_curve.df_t(maturity)
        cash = strike * discount_curve.df_t(expiry)
        bx, by = _b(self.a, maturity - expiry), _b(self.b, maturity - expiry)
        vol = sqrt(self._bond_variance(expiry, bx, by))
        return self._exchange_option(spot, cash, vol)

    @staticmethod
    def _exchange_option(spot, cash, vol):
        """Call and put on a lognormal bond, given present values of the bond and
        the strike and the standard deviation of the log price at expiry."""
        if not vol or not cash:
            return max(spot - cash, 0.0), max(cash - spot, 0.0)
        if spot == cash:
            atm = spot * erf(vol / (2 * sqrt(2)))
            return atm, atm
        d1 = log(spot / cash) / vol + vol / 2
        d2 = d1 - vol
        if spot < cash:
            call = spot * ndtr(d1) - cash * ndtr(d2)
            return call, call + (cash - spot)
        put = cash * ndtr(-d2) - spot * ndtr(-d1)
        return put + (spot - cash), put

    def european_swaption(self, expiry: float, cpn_times, cpn_flows,
                          expiry_df: float, cpn_dfs):
        """Time-zero payer and receiver European swaption prices per unit notional.

        The swap starts at expiry and exchanges the fixed coupons, amounts
        cpn_flows paid at cpn_times, for a floating leg worth par. To pay fixed is
        worth 1 - sum_j c_j * P(T, T_j) - P(T, T_n) at expiry T. A caplet is a
        payer swaption with one payment, and a floorlet a receiver swaption.

        expiry_df and cpn_dfs are the discount factors of today's curve at
        expiry and at cpn_times. Coupons can be negative, but not of mixed sign.

        One payment has a closed form. Otherwise the price is a one-dimensional
        integral, as in Brigo and Mercurio, Interest Rate Models: Theory and
        Practice, section 4.2, with the integration variables rotated as _basket_put
        describes."""
        times = np.atleast_1d(np.asarray(cpn_times, dtype=float))
        flows = np.atleast_1d(np.array(cpn_flows, dtype=float))
        dfs = np.atleast_1d(np.asarray(cpn_dfs, dtype=float))
        if not (times.ndim == 1 and times.size and times.shape == flows.shape == dfs.shape):
            raise FinError("Expected one coupon and discount factor for each time.")
        if not (np.all(np.isfinite(flows)) and np.all(np.isfinite(dfs)) and isfinite(expiry_df)
                and np.all(dfs > 0.0) and expiry_df > 0.0):
            raise FinError("Expected finite coupons and positive discount factors.")
        for time in (times[0], times[-1]):
            self._times(expiry, time)
        if times[0] == expiry or np.any(np.diff(times) <= 0.0):
            raise FinError("Expected increasing coupon times after expiry.")
        if np.any(flows > 0.0) and np.any(flows < 0.0):
            raise FinError("Expected coupons of the same sign.")
        negative_cpns = np.any(flows < 0.0)
        flows[-1] += 1.0
        if flows[-1] <= 0.0:
            raise FinError("Expected a positive last payment with principal.")

        bond_pvs = flows * dfs
        swap_value = expiry_df - bond_pvs.sum()
        b = np.array([[_b(self.a, t - expiry), _b(self.b, t - expiry)] for t in times])

        if len(times) == 1:
            vol = sqrt(self._bond_variance(expiry, *b[0]))
            receiver, payer = self._exchange_option(bond_pvs[0], expiry_df, vol)
            return payer, receiver

        # Loadings of the log bond prices on two independent standard normals
        vx, vy, cxy = self._covariance(expiry)
        sx, sy = sqrt(vx), sqrt(vy)
        corr = min(max(cxy / (sx * sy), -1.0), 1.0) if sx * sy > 0.0 else 0.0
        loadings = b @ np.array([[sx, 0.0], [sy * corr, sy * sqrt(1.0 - corr**2)]])

        # Value the side whose payoff is one bond less a sum of positive amounts,
        # in units of that bond. The other side follows from put-call parity.
        if not negative_cpns:
            # Receive par at expiry and pay the coupons and principal
            paid = bond_pvs > 0.0
            payer = expiry_df * _basket_put(bond_pvs[paid] / expiry_df, loadings[paid])
            return payer, max(payer - swap_value, 0.0)

        # Receive the last payment, and pay par at expiry and the negative coupons
        pvs = np.append(expiry_df, -bond_pvs[:-1])
        loadings = np.vstack((np.zeros(2), loadings))
        relative = loadings[:-1] - loadings[-1]
        paid = pvs > 0.0
        receiver = bond_pvs[-1] * _basket_put(pvs[paid] / bond_pvs[-1], relative[paid])
        return max(receiver + swap_value, 0.0), receiver
