"""The SSVI volatility function returns implied volatilities."""

import numpy as np
import pytest

from financepy.models.black import Black
from financepy.models.volatility_fns import density_ssvi, phi_ssvi, vol_function_ssvi
from financepy.utils.global_types import OptionTypes

FORWARD = 100.0

SMILES = [
    # gamma, sigma, rho, t
    (0.40, 0.25, 0.40, 1.0),
    (0.30, 0.20, -0.30, 0.5),
    (0.45, 0.35, 0.60, 2.0),
]


@pytest.mark.parametrize("gamma", [0.0, 1e-9, -1e-7, 1e-5, 1e-3])
@pytest.mark.parametrize("theta", [0.0, 0.0025, 0.04, 1.0])
def test_phi_is_accurate_for_small_gamma_theta(theta, gamma):
    """phi tends to 1/2 when gamma * theta tends to zero."""

    z = gamma * theta

    assert phi_ssvi(theta, gamma) == pytest.approx(0.5 - z / 6.0 + z * z / 24.0, abs=1e-10)


@pytest.mark.parametrize("gamma, sigma, rho, t", SMILES)
def test_sigma_is_the_volatility_at_the_forward(gamma, sigma, rho, t):
    params = np.array([gamma, sigma, rho])

    assert vol_function_ssvi(params, FORWARD, FORWARD, t) == pytest.approx(sigma)


@pytest.mark.parametrize("gamma, sigma, rho, t", SMILES)
@pytest.mark.parametrize("strike", [70.0, 100.0, 140.0])
def test_ssvi_vols_reprice_calls_on_the_ssvi_density(gamma, sigma, rho, t, strike):
    """density_ssvi is the density of log(S/F), a function of log(K/F), so its
    rho has the opposite sign to the one of vol_function_ssvi."""

    x = np.linspace(-6.0, 6.0, 12001)
    density = np.array([density_ssvi(y, gamma, sigma, -rho, t) for y in x])
    payoff = np.maximum(FORWARD * np.exp(x) - strike, 0.0)
    expected = np.trapezoid(density * payoff, x)

    vol = vol_function_ssvi(np.array([gamma, sigma, rho]), FORWARD, strike, t)
    value = Black(vol).value(FORWARD, strike, t, 1.0, OptionTypes.EUROPEAN_CALL)

    assert value == pytest.approx(expected, abs=1e-3)
