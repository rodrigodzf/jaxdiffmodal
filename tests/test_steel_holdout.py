"""Tests for noisy grid measurements and full-field performance metrics."""

import numpy as np

from benchmark.steel_holdout import grid_relative, noisy
from benchmark.strang_plate import relative


def test_grid_relative_includes_out_of_span_error():
    rng = np.random.default_rng(42)
    shapes = np.linalg.qr(rng.normal(size=(12, 3)))[0]
    phi = np.linalg.qr(rng.normal(size=(12, 6)))[0]
    a = rng.normal(size=(20, 2, 3))
    b = rng.normal(size=(20, 2, 6))
    np.testing.assert_allclose(
        grid_relative(a, b, shapes.T @ phi), relative(a @ shapes.T, b @ phi.T)
    )


def test_measurement_noise_scales_separately():
    rng = np.random.default_rng(42)
    a = np.ones((500, 2, 192))
    a[:, 1] *= 1000
    noise = noisy(a, rng, 40) - a
    np.testing.assert_allclose(noise.std(axis=(0, 2)), [0.01, 10], rtol=0.01)
    initial = a[0, 0]
    assert noisy(initial, rng, 40).shape == initial.shape
