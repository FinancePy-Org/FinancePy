# Copyright (C) 2018, 2019, 2020 Dominic O'Kane

from typing import Sequence
from numba import njit, float64, int64
import numpy as np


from ..utils.math import norminvcdf, normcdf, INV_ROOT_2_PI
from ..utils.error import FinError
from .indep_loss_dbn_builder import indep_loss_dbn_recursion_gcd
from .indep_loss_dbn_builder import indep_loss_dbn_hetero_adj_binomial
from .indep_loss_dbn_builder import portfolio_gcd


MIN_Z = -7.0

# This implements the one-factor latent variable formulation of the Gaussian
# Copula model as well as some approximations

########################################################################################

@njit(fastmath=True, cache=True)
def _validate_recovery_rates(recovery_rates):

    for recovery in recovery_rates:

        if recovery < 0.0 or recovery > 1.0:
            raise FinError(
                "Recovery rate must be between 0 and 1."
            )
            
########################################################################################


@njit(fastmath=True, cache=True)
def _prepare_conditional_parameters(num_credits, default_probs, beta_vector):
    """Precompute the affine arguments of the conditional normal CDF."""
    if num_credits <= 0 or len(default_probs) != num_credits or len(beta_vector) != num_credits:
        raise FinError("Inconsistent credit array sizes.")
    thresholds = np.zeros(num_credits)
    a = np.zeros(num_credits)
    b = np.zeros(num_credits)
    for i in range(num_credits):
        p = default_probs[i]
        beta = beta_vector[i]
        if p < 0.0 or p > 1.0 or abs(beta) > 1.0:
            raise FinError("Invalid default probability or beta.")
        if 0.0 < p < 1.0 and beta != 0.0:
            thresholds[i] = norminvcdf(p)
            if abs(beta) < 1.0:
                inv_denom = 1.0 / np.sqrt(1.0 - beta * beta)
                a[i] = thresholds[i] * inv_denom
                b[i] = beta * inv_denom
    return thresholds, a, b

########################################################################################

@njit(fastmath=True, cache=True, inline="always")
def _conditional_probability(p, beta, threshold, a, b, z):
    if p == 0.0 or p == 1.0 or beta == 0.0:
        return p
    if beta == 1.0:
        return 1.0 if z < threshold else 0.0
    if beta == -1.0:
        return 1.0 if z > -threshold else 0.0
    return normcdf(a - b * z)

########################################################################################


@njit(fastmath=True, cache=True)
def gauss_loss_dbn_recursion_gcd(
    num_credits: int,
    default_probs: Sequence[float],
    loss_units: Sequence[float],
    beta_vector: Sequence[float],
    num_integration_steps: int
) -> np.ndarray:
    """Full construction of the loss distribution of a portfolio of credits
    where losses have been calculate as number of units based on the GCD."""

    if len(default_probs) != num_credits:
        raise FinError("Default probability length must equal num credits.")

    if len(loss_units) != num_credits:
        raise FinError("Loss units length must equal num credits.")

    if len(beta_vector) != num_credits:
        raise FinError("Beta vector length must equal num credits.")

    if num_integration_steps <= 0:
        raise FinError("Number of integration steps must be positive.")

    num_loss_units = 1
    for lu in loss_units:
        num_loss_units += int(round(lu))

    thresholds, a, b = _prepare_conditional_parameters(
        num_credits, default_probs, beta_vector
    )

    # Treat 100% correlation separately
    if abs(beta_vector[0]) == 1.0 and np.all(
        beta_vector == beta_vector[0]
    ):
    
        pmf = np.zeros(num_loss_units)
    
        k = num_loss_units - 1
        prev = 0.0
    
        for i in np.argsort(default_probs):
    
            pmf[k] += default_probs[i] - prev
    
            k -= int(round(loss_units[i]))
    
            prev = default_probs[i]
    
        pmf[0] += 1.0 - prev
    
        return pmf

    uncond_loss_dbn = np.zeros(num_loss_units)

    dz = 2.0 * abs(MIN_Z) / num_integration_steps
    z = MIN_Z + 0.5 * dz  # Composite midpoint rule

    cond_default_probs = np.zeros(num_credits)

    for _ in range(num_integration_steps):
        for i in range(num_credits):
            cond_default_probs[i] = _conditional_probability(
                default_probs[i], beta_vector[i], thresholds[i], a[i], b[i], z
            )

        indep_dbn = indep_loss_dbn_recursion_gcd(
            num_credits, cond_default_probs, loss_units
        )

        gauss_wt = np.exp(-(z * z) / 2.0)

        for i_unit in range(0, num_loss_units):
            uncond_loss_dbn[i_unit] += indep_dbn[i_unit] * gauss_wt

        z += dz

    for i_unit in range(0, int(num_loss_units)):
        uncond_loss_dbn[i_unit] *= INV_ROOT_2_PI * dz

    return uncond_loss_dbn


########################################################################################

def gauss_homog_basket_loss_dbn_adaptive(
    survival_probs,
    recovery_rates,
    beta_vector,
    initial_steps=25,
    tol=1e-8,
    max_steps=12800,
):
    if initial_steps <= 0 or max_steps < 2 * initial_steps or tol <= 0.0:
        raise FinError("Invalid adaptive integration parameters.")
    num_steps = initial_steps

    _validate_recovery_rates(recovery_rates)

    prev = gauss_homog_basket_loss_dbn(
        survival_probs,
        recovery_rates,
        beta_vector,
        num_steps,
    )

    while num_steps * 2 <= max_steps:

        num_steps *= 2

        curr = gauss_homog_basket_loss_dbn(
            survival_probs,
            recovery_rates,
            beta_vector,
            num_steps,
        )

        # Compare both the individual probabilities
        # and the cumulative loss distribution.
        err_pmf = np.max(np.abs(curr - prev))
        err_cdf = np.max(
            np.abs(np.cumsum(curr) - np.cumsum(prev))
        )

        err = max(err_pmf, err_cdf)

        if err < tol:
            return curr

        prev = curr

    raise FinError(
        f"Loss distribution failed to converge: "
        f"steps={num_steps}, error={err:.3e}"
    )

########################################################################################

@njit(fastmath=True, cache=True)
def gauss_homog_basket_loss_dbn(
    survival_probs: Sequence[float],
    recovery_rates: Sequence[float],
    beta_vector: Sequence[float],
    num_integration_steps: int
) -> np.ndarray:
    """Calculate the loss distribution of a CDS default basket where the
    portfolio is equally weighted and the losses in the portfolio are homo-
    geneous i.e. the credits have the same recovery rates."""

    num_credits = len(survival_probs)

    if num_credits == 0:
        raise FinError("Number of credits equals zero")

    if len(beta_vector) != num_credits:
        raise FinError("Number of beta values must equal number of credits")

    if len(recovery_rates) != num_credits:
        raise FinError("Number of recovery rates must equal number of credits")

    for i_credit in range(num_credits):
        if recovery_rates[i_credit] < 0.0 or recovery_rates[i_credit] > 1.0:
            raise FinError("Recovery rate must be between 0 and 1.")

        if recovery_rates[i_credit] != recovery_rates[0]:
            raise FinError("Losses are not homogeneous")

    loss_units = np.ones(num_credits)
    default_probs = np.zeros(num_credits)

    for i_credit in range(0, num_credits):
        default_probs[i_credit] = 1.0 - survival_probs[i_credit]

    loss_dbn = gauss_loss_dbn_recursion_gcd(
        num_credits,
        default_probs,
        loss_units,
        beta_vector,
        num_integration_steps,
    )

    return loss_dbn

########################################################################################


@njit(
    fastmath=True,
    cache=True,
)
def gauss_tranche_surv_prob_recursion(
    k1: float,
    k2: float,
    num_credits: int,
    survival_probs: Sequence[float],
    recovery_rates: Sequence[float],
    beta_vector: Sequence[float],
    num_integration_steps: int
) -> float:
    """Get the tranche survival probability of a portfolio of credits in the
    one-factor GC model using a full recursion calculation of the loss
    distribution and survival probabilities to some time horizon."""

    if k1 == 0.0 and k2 == 0.0:
        return 0.0

    if k1 >= k2:
        raise FinError("k_1 >= k_2")
    if num_credits <= 0 or len(survival_probs) != num_credits or len(recovery_rates) != num_credits or len(beta_vector) != num_credits:
        raise FinError("Inconsistent credit array sizes.")
    if num_integration_steps <= 0:
        raise FinError("Number of integration steps must be positive.")

    _validate_recovery_rates(recovery_rates)

    common_recovery_flag = 1

    loss_amounts = np.zeros(num_credits)
    for i_credit in range(0, num_credits):
        loss_amounts[i_credit] = (1.0 - recovery_rates[i_credit]) / num_credits
        if loss_amounts[i_credit] != loss_amounts[0]:
            common_recovery_flag = 0

    gcd = 0.0

    if common_recovery_flag == 1:
        gcd = loss_amounts[0]
    else:
        gcd = portfolio_gcd(loss_amounts)

    if gcd == 0.0:
        return 1.0

    if common_recovery_flag == 1:
        loss_units = np.ones(num_credits)
    else:
        loss_units = np.zeros(num_credits)

        for i_credit in range(num_credits):
            loss_units[i_credit] = round(loss_amounts[i_credit] / gcd)

    default_probs = np.zeros(num_credits)

    for i_credit in range(0, num_credits):
        default_probs[i_credit] = 1.0 - survival_probs[i_credit]

    loss_dbn = gauss_loss_dbn_recursion_gcd(
        num_credits,
        default_probs,
        loss_units,
        beta_vector,
        num_integration_steps,
    )

    tranche_el = 0.0
    for i_loss_unit in range(len(loss_dbn)):
        loss = i_loss_unit * gcd
        tranche_loss = min(loss, k2) - min(loss, k1)
        tranche_el = tranche_el + tranche_loss * loss_dbn[i_loss_unit]

    q = 1.0 - tranche_el / (k2 - k1)
    return q


########################################################################################


@njit(fastmath=True, cache=True)
def gauss_approx_tranche_loss(
    k1: float,
    k2: float,
    mu: float,
    sigma: float
) -> float:

    if abs(sigma) < 1e-12:
        tranche_loss = (
            max(mu - k1, 0.0)
            - max(mu - k2, 0.0)
        )

    else:

        d1 = (mu - k1) / sigma
        d2 = (mu - k2) / sigma

        expd1 = np.exp(-0.5 * d1 * d1)
        expd2 = np.exp(-0.5 * d2 * d2)

        tranche_loss = (
            (mu - k1) * normcdf(d1)
            - (mu - k2) * normcdf(d2)
            + sigma * expd1 * INV_ROOT_2_PI
            - sigma * expd2 * INV_ROOT_2_PI
        )

    return tranche_loss


########################################################################################


@njit(
    fastmath=True,
    cache=True,
)
def gauss_tranch_surv_prob_gauss_fit(
    k1: float,
    k2: float,
    num_credits: int,
    survival_probs: Sequence[float],
    recovery_rates: Sequence[float],
    beta_vector: Sequence[float],
    num_integration_steps: int
) -> float:
    """Get the approximated tranche survival probability of a portfolio
    of credits in the one-factor GC model using a Gaussian fit of the
    conditional loss distribution and survival probabilities to some time
    horizon. Note that the losses in this fit are allowed to be negative."""

    if k1 == 0.0 and k2 == 0.0:
        return 0.0

    if k1 >= k2:
        raise FinError("k_1 >= k_2")
    if num_credits <= 0 or len(survival_probs) != num_credits or len(recovery_rates) != num_credits or len(beta_vector) != num_credits:
        raise FinError("Inconsistent credit array sizes.")
    if num_integration_steps <= 0:
        raise FinError("Number of integration steps must be positive.")

    _validate_recovery_rates(recovery_rates)

    default_probs = 1.0 - survival_probs
    thresholds, a, b = _prepare_conditional_parameters(
        num_credits, default_probs, beta_vector
    )
    dz = 2.0 * abs(MIN_Z) / num_integration_steps
    z = MIN_Z + 0.5 * dz
    losses = (1.0 - recovery_rates) / num_credits
    losses_squared = losses * losses

    v = 0.0
    for _ in range(0, num_integration_steps):

        mu = 0.0
        var = 0.0

        # calculate the mean and variance of the conditional loss distribution
        for i_credit in range(0, num_credits):
            condprob = _conditional_probability(
                default_probs[i_credit], beta_vector[i_credit],
                thresholds[i_credit], a[i_credit], b[i_credit], z
            )
            mu += condprob * losses[i_credit]
            var += losses_squared[i_credit] * condprob * (1.0 - condprob)

        sigma = np.sqrt(var)
        el = gauss_approx_tranche_loss(k1, k2, mu, sigma)
        gauss_wt = np.exp(-(z**2) / 2.0)

        v += el * gauss_wt
        z += dz

    v *= INV_ROOT_2_PI * dz
    q = 1.0 - v / (k2 - k1)
    return q


########################################################################################


@njit(
    fastmath=True,
    cache=True,
)
def gauss_loss_dbn_hetero_adj_binomial(
    num_credits: int,
    default_probs: Sequence[float],
    loss_ratio: Sequence[float],
    beta_vector: Sequence[float],
    num_integration_steps: int
) -> np.ndarray:
    """Get the portfolio loss distribution using the adjusted binomial
    approximation to the conditional loss distribution."""

    if num_integration_steps <= 0 or len(loss_ratio) != num_credits:
        raise FinError("Invalid integration steps or loss ratio size.")
    num_loss_units = num_credits + 1
    cond_default_probs = np.zeros(num_credits)
    uncond_loss_dbn = np.zeros(num_loss_units)
    thresholds, a, b = _prepare_conditional_parameters(
        num_credits, default_probs, beta_vector
    )

    dz = 2.0 * abs(MIN_Z) / num_integration_steps
    z = MIN_Z + 0.5 * dz

    for _ in range(num_integration_steps):
        for i in range(num_credits):
            cond_default_probs[i] = _conditional_probability(
                default_probs[i], beta_vector[i], thresholds[i], a[i], b[i], z
            )

        indep_dbn = indep_loss_dbn_hetero_adj_binomial(
            num_credits, cond_default_probs, loss_ratio
        )

        gauss_wt = np.exp(-z * z / 2.0)

        for i_loss_unit in range(0, num_loss_units):
            uncond_loss_dbn[i_loss_unit] += indep_dbn[i_loss_unit] * gauss_wt

        z = z + dz

    for i_loss_unit in range(0, num_loss_units):
        uncond_loss_dbn[i_loss_unit] *= INV_ROOT_2_PI * dz

    return uncond_loss_dbn


########################################################################################


@njit(
    fastmath=True,
    cache=True,
)
def gauss_tranche_surv_prob_adj_binomial(
    k1: float,
    k2: float,
    num_credits: int,
    survival_probs: Sequence[float],
    recovery_rates: Sequence[float],
    beta_vector: Sequence[float],
    num_integration_steps: int
) -> float:
    """Get the approximated tranche survival probability of a portfolio of
    credits in the one-factor GC model using the adjusted binomial fit of the
    conditional loss distribution and survival probabilities to some time
    horizon. This approach is both fast and highly accurate."""

    if k1 == 0.0 and k2 == 0.0:
        return 0.0

    if k1 >= k2:
        raise FinError("k_1 >= k_2")
    if num_credits <= 0 or len(survival_probs) != num_credits or len(recovery_rates) != num_credits or len(beta_vector) != num_credits:
        raise FinError("Inconsistent credit array sizes.")
    if num_integration_steps <= 0:
        raise FinError("Number of integration steps must be positive.")

    _validate_recovery_rates(recovery_rates)

    default_probs = np.zeros(num_credits)
    for i_credit in range(0, num_credits):
        default_probs[i_credit] = 1.0 - survival_probs[i_credit]

    total_loss = 0.0
    for i_credit in range(0, num_credits):
        total_loss += 1.0 - recovery_rates[i_credit]
    total_loss /= num_credits
    if total_loss == 0.0:
        return 1.0

    avg_loss = total_loss / num_credits

    loss_ratio = np.zeros(num_credits)
    total_loss = num_credits * avg_loss
    for i_credit in range(0, num_credits):
        loss_ratio[i_credit] = (1.0 - recovery_rates[i_credit]) / total_loss

    loss_dbn = gauss_loss_dbn_hetero_adj_binomial(
        num_credits,
        default_probs,
        loss_ratio,
        beta_vector,
        num_integration_steps,
    )
    tranche_el = 0.0
    num_loss_units = num_credits + 1
    for i_loss_unit in range(0, num_loss_units):
        loss = i_loss_unit * avg_loss
        tranche_loss = min(loss, k2) - min(loss, k1)
        tranche_el += tranche_loss * loss_dbn[i_loss_unit]

    q = 1.0 - tranche_el / (k2 - k1)
    return q


