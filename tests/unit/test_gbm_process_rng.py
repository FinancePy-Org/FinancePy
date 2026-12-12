"""Verify that importing GBM does not seed the caller's NumPy RNG."""

import subprocess
import sys

import numpy as np


def test_gbm_import_preserves_numpy_random_stream():
    script = """
import numpy as np

seed = 1729
np.random.seed(seed)
expected = np.random.RandomState(seed).random_sample(8)

from financepy.models import gbm_process_simulator

np.testing.assert_array_equal(np.random.random_sample(8), expected)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_gbm_paths_remain_reproducible_with_explicit_seed():
    from financepy.models.gbm_process_simulator import get_paths_times

    args = (8, 4, 1.0, 0.03, 100.0, 0.2)
    times, paths = get_paths_times(*args, seed=1729)
    other_times, other_paths = get_paths_times(*args, seed=1730)
    repeat_times, repeat_paths = get_paths_times(*args, seed=1729)

    np.testing.assert_array_equal(times, repeat_times)
    np.testing.assert_array_equal(paths, repeat_paths)
    np.testing.assert_array_equal(times, other_times)
    assert not np.array_equal(paths, other_paths)
