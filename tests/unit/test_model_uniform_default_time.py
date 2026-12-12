import numpy as np
import pytest

from financepy.models.default_times import uniform_to_default_time


def test_uniform_to_default_time_extrapolates_with_last_forward_hazard():
    times = np.array([0.0, 1.0, 2.0])
    survival = np.array([1.0, 0.9, 0.8])

    default_time = uniform_to_default_time(0.5, times, survival)

    expected = 2.0 + np.log(0.8 / 0.5) / np.log(0.9 / 0.8)
    assert default_time == pytest.approx(expected)


def test_uniform_to_default_time_interpolates_inside_curve():
    times = np.array([0.0, 1.0, 2.0])
    survival = np.array([1.0, 0.9, 0.8])

    default_time = uniform_to_default_time(0.85, times, survival)

    expected = 1.0 + np.log(0.9 / 0.85) / np.log(0.9 / 0.8)
    assert default_time == pytest.approx(expected)


def test_uniform_to_default_time_returns_no_default_for_flat_tail():
    times = np.array([0.0, 1.0, 2.0])
    survival = np.array([1.0, 0.9, 0.9])

    assert uniform_to_default_time(0.5, times, survival) == 99999.0


@pytest.mark.parametrize("times", [[0.0], [3.0], [0.0, 1.0, 4.0]])
def test_default_free_survival(times):
    survival = np.ones(len(times))
    for u in (0.0, 0.25, np.nextafter(1.0, 0.0)):
        assert uniform_to_default_time(u, np.array(times), survival) == 99999.0


@pytest.mark.parametrize("years", [0.25, 3.0, 7.0])
def test_single_future_node_implies_constant_hazard(years):
    # Q(0) = 1 and Q(3) = exp(-0.06) imply a 2% annual hazard.
    u = np.exp(-0.02 * years)
    actual = uniform_to_default_time(u, np.array([3.0]), np.array([np.exp(-0.06)]))
    assert actual == pytest.approx(years, rel=1e-12)


def test_zero_hazard_intervals():
    # Hazards of 0%, 4%, 0%, 10%, then 0% beyond year 6.
    times = np.array([0.0, 1.0, 3.0, 5.0, 6.0, 8.0])
    survival = np.exp(-np.array([0.0, 0.0, 0.08, 0.08, 0.18, 0.18]))
    for u, expected in [
        (np.exp(-0.04), 2.0),
        (survival[2], 5.0),  # The first subsequent decline starts at year 5.
        (np.exp(-0.13), 5.5),
        (survival[-1], 99999.0),
        (0.5, 99999.0),
    ]:
        actual = uniform_to_default_time(u, times, survival)
        assert actual == pytest.approx(expected, rel=1e-13)


def test_uniform_boundaries():
    for times in (np.array([0.0]), np.array([0.0, 2.0])):
        survival = np.exp(-0.25 * times)
        assert uniform_to_default_time(0.0, times, survival) == 99999.0
        assert uniform_to_default_time(1.0, times, survival) == 0.0


@pytest.mark.parametrize("u", [np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)])
def test_interior_uniform_near_boundary(u):
    times = np.array([0.0, 2.0])
    survival = np.exp(-0.25 * times)
    actual = uniform_to_default_time(u, times, survival)
    assert actual == pytest.approx(-np.log(u) / 0.25, rel=1e-13, abs=0.0)


def test_adjacent_survival_nodes_at_underflow_boundary():
    tiny = np.finfo(float).tiny
    survival = np.array([1.0, tiny, np.nextafter(tiny, 0.0)])
    times = np.arange(3.0)
    for i in (1, 2):
        assert uniform_to_default_time(survival[i], times, survival) == times[i]
