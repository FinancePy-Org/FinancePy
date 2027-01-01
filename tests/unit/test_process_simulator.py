import numpy as np
import pytest
from scipy.stats import kstest, ncx2

from financepy.models.process_simulator import (
    CIRNumericalSchemeTypes,
    GBMNumericalSchemeTypes,
    HestonNumericalSchemeTypes,
    ProcessSimulator,
    ProcessTypes,
    VasicekNumericalSchemeTypes,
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


########################################################################################


@pytest.mark.parametrize("t, num_annual_steps, num_steps", [(0.2, 12, 2), (0.4, 4, 2), (0.05, 4, 1), (0.5, 12, 6)])
def test_paths_end_at_the_horizon(t, num_annual_steps, num_steps):

    # Without volatility the last point of each path is known. The number of
    # steps in t is a whole number in the last case only.
    s0, drift = 100.0, 0.05
    r0, kappa, theta = 0.03, 0.5, 0.06

    processes = [
        (
            ProcessTypes.GBM_PROCESS,
            (s0, drift, 0.0, GBMNumericalSchemeTypes.NORMAL),
            s0 * np.exp(drift * t),
        ),
        (
            ProcessTypes.HESTON_PROCESS,
            (s0, drift, 0.0, kappa, 0.0, 0.0, 0.0, HestonNumericalSchemeTypes.EULERLOG),
            s0 * np.exp(drift * t),
        ),
        (
            ProcessTypes.CIR_PROCESS,
            (r0, kappa, theta, 0.0, CIRNumericalSchemeTypes.LOGNORMAL),
            theta + (r0 - theta) * np.exp(-kappa * t),
        ),
        (
            ProcessTypes.VASICEK_PROCESS,
            (r0, kappa, theta, 0.0, VasicekNumericalSchemeTypes.NORMAL),
            theta + (r0 - theta) * (1.0 - kappa * t / num_steps) ** num_steps,
        ),
    ]

    for process_type, model_params, expected in processes:
        paths = ProcessSimulator().get_process(process_type, t, model_params, num_annual_steps, 2, 1919)
        assert paths.shape == (2, num_steps + 1)
        assert paths[:, -1] == pytest.approx(expected, rel=1e-12)


########################################################################################


@pytest.mark.parametrize(
    "sigma",
    [
        0.1,  # 2 kappa theta > sigma^2, so the rate stays above zero
        0.5,  # 2 kappa theta < sigma^2, so the rate can reach zero
    ],
)
def test_cir_exact_scheme_has_the_noncentral_chi_square_distribution(sigma):

    r0, kappa, theta, t = 0.05, 0.5, 0.08, 1.0
    num_paths = 20000

    model_params = (r0, kappa, theta, sigma, CIRNumericalSchemeTypes.EXACT)
    paths = ProcessSimulator().get_process(ProcessTypes.CIR_PROCESS, t, model_params, 4, num_paths, 1919)

    assert np.all(paths[:, 0] == r0)

    # Cox, Ingersoll and Ross (1985). The scheme has no time step error, so the
    # distribution is that of a single step at every date
    for i_step in range(1, 5):
        x = np.exp(-kappa * t * i_step / 4)
        c = sigma**2 * (1.0 - x) / (4.0 * kappa)
        dbn = ncx2(4.0 * kappa * theta / sigma**2, x * r0 / c, scale=c)
        assert kstest(paths[:, i_step], dbn.cdf).pvalue > 1e-3


def test_cir_exact_scheme_without_volatility():

    r0, kappa, theta, t = 0.03, 0.5, 0.06, 1.0

    model_params = (r0, kappa, theta, 0.0, CIRNumericalSchemeTypes.EXACT)
    paths = ProcessSimulator().get_process(ProcessTypes.CIR_PROCESS, t, model_params, 4, 2, 1919)

    expected = theta + (r0 - theta) * np.exp(-kappa * np.linspace(0.0, t, 5))
    assert paths == pytest.approx(np.array([expected, expected]), rel=1e-12)
