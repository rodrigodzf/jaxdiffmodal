"""Checks for joint plate identification."""

import jax
import numpy as np

from benchmark.steel_blind import linear_solver, observations
from benchmark.strang_plate import RATE


def test_identify_rotated_stiffness_and_shared_damping():
    rng = np.random.default_rng(42)
    rotation, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    root = (rotation * [3.0, 5.0, 8.0, 17.0]) @ rotation.T
    stiffness = root @ root
    q, v = rng.normal(size=(2, 100, 4))
    y = q @ stiffness + 0.006 * v @ root
    with jax.enable_x64():
        estimated, eta, residual = linear_solver(q, v)(y)
    np.testing.assert_allclose(estimated, stiffness, atol=1e-8)
    np.testing.assert_allclose(eta, 0.006, rtol=1e-7)
    np.testing.assert_allclose(residual, 0.0, atol=1e-8)


def test_grid_observations_recover_acceleration_in_pod_coordinates():
    t = np.arange(RATE // 2)[:, None] / RATE
    w = np.array([60.0, 120.0])
    q = np.cos(t * w)
    v = -w * np.sin(t * w)
    fields = np.stack([q, v], axis=1)
    basis, (x, speed, y) = observations(lambda: iter([fields]), modes=2)
    times = np.linspace(4, len(t) - 5, 32, dtype=int)
    np.testing.assert_allclose(x @ basis.T, q[times])
    np.testing.assert_allclose(speed @ basis.T, v[times])
    np.testing.assert_allclose(y @ basis.T, q[times] * w**2, atol=1e-7)
