import numpy as np
import pytest

from financepy.models.process_simulator import (
    HestonNumericalSchemeTypes,
    ProcessSimulator,
    ProcessTypes,
)

########################################################################################


@pytest.mark.parametrize(
    "kappa, sigma, rho",
    [
        (2.0, 0.3, -0.7),
        (2.0, 0.3, 0.0),
        (2.0, 0.3, 0.5),
        (0.5, 1.0, -0.9),  # variance often near zero: uses the psi > psic branch
    ],
)
def test_heston_quadexp_terminal_mean_is_the_forward(kappa, sigma, rho):

    s0, drift, t = 100.0, 0.05, 1.0
    v0 = theta = 0.04
    num_paths = 50000

    model_params = (
        s0, drift, v0, kappa, theta, sigma, rho, HestonNumericalSchemeTypes.QUADEXP
    )

    paths = ProcessSimulator().get_process(
        ProcessTypes.HESTON_PROCESS, t, model_params, 50, num_paths, 1919
    )

    s_t = paths[:, -1]
    std_error = s_t.std() / np.sqrt(num_paths)

    assert std_error < 0.2
    assert abs(s_t.mean() - s0 * np.exp(drift * t)) < 4.0 * std_error
