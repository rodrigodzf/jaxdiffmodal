"""Regression tests for the plate curriculum masks."""

import numpy as np

from benchmark.steel_curriculum import amplitudes, selection


def test_local_amplitude_is_normalised_and_ignores_velocity():
    states = np.zeros((8000, 2, 2))
    states[:, 0] = [3, 4]
    states[:, 1] = 1000
    np.testing.assert_allclose(amplitudes(states), 5)
    states[4000:, 0] = 0
    a = amplitudes(states)
    assert a[0] == 5 and a[-1] == 0 and np.all(np.diff(a) <= 0)


def test_quiet_and_late_differ_at_equal_sample_budget():
    levels = np.arange(1024)
    quiet, intermediate = selection(levels, False)
    late, _ = selection(levels, True)
    assert quiet.sum() == late.sum() == 256
    assert intermediate.sum() == 640
    assert np.all(intermediate[quiet])
    assert np.all(late.reshape(-1, 32)[:, 24:])
    assert not np.array_equal(quiet, late)
