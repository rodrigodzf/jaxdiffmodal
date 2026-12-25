"""Regression checks for differentiable plate rollouts."""

import jax
import jax.numpy as jnp
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_rollout import decode, loss, rollout


def test_rollout_matches_forecast_and_restart():
    rng = np.random.default_rng(42)
    with jax.enable_x64():
        k = jnp.array([280.0, 530.0, 900.0]) ** 2
        d = 0.004 * jnp.sqrt(k)
        b = jnp.asarray(rng.normal(size=(4, 3, 3)) * 1e5)
        b = b + b.transpose(0, 2, 1)
        initial = rng.normal(size=(4, 3)) * 1e-4
        expected = simulate(d, k, b, initial, 2, frames=33)
        for start in (0, 10):
            pred = rollout(k, d, b, jnp.asarray(expected[:, start]), 32 - start)
            np.testing.assert_allclose(pred, expected[:, start + 1 :], atol=1e-13)


def test_rollout_gradients_and_frozen_couplings():
    rng = np.random.default_rng(32)
    with jax.enable_x64():
        k = jnp.array([300.0, 500.0]) ** 2
        d = 0.004 * jnp.sqrt(k)
        b = jnp.asarray(rng.normal(size=(3, 2, 2)) * 1e6)
        b = b + b.transpose(0, 2, 1)
        z = jnp.asarray(rng.normal(size=(4, 9, 2, 2))) * jnp.array([1e-4, 0.1])[:, None]
        np.testing.assert_array_equal(decode(jnp.ones(3), k, d, b)[2], b)
        x = jnp.zeros(3 + b.size)
        np.testing.assert_allclose(decode(x, k, d, b)[2], b)
        direction = jnp.asarray(rng.normal(size=x.shape))

        def objective(delta):
            return loss(delta, k, d, b, z)

        analytic = jax.grad(objective)(x) @ direction
        h = 1e-3
        finite = (objective(x + h * direction) - objective(x - h * direction)) / (2 * h)
        np.testing.assert_allclose(analytic, finite, rtol=1e-6)
