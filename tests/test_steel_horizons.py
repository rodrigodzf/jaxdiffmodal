"""Regression tests for the joint weak and rollout objective."""

import jax
import jax.numpy as jnp
import numpy as np

from benchmark.steel_fit import predict
from benchmark.steel_horizons import forecast, make_loss
from benchmark.steel_rollout import rollout


def test_long_forecast_matches_strang():
    rng = np.random.default_rng(42)
    with jax.enable_x64():
        k = jnp.array([280.0, 530.0, 900.0]) ** 2
        d = 0.004 * jnp.sqrt(k)
        b = jnp.asarray(rng.normal(size=(4, 3, 3)) * 1e5)
        b = b + b.transpose(0, 2, 1)
        initial = (
            jnp.asarray(rng.normal(size=(5, 2, 3))) * jnp.array([1e-4, 0.1])[:, None]
        )
        expected = rollout(k, d, b, initial, 512)
        np.testing.assert_allclose(
            forecast(k, d, b, initial, 512), expected, rtol=1e-10, atol=1e-12
        )


def test_rotated_weak_equations_and_combined_gradient():
    rng = np.random.default_rng(21)
    with jax.enable_x64():
        k = np.array([280.0, 530.0, 900.0]) ** 2
        d = 0.004 * np.sqrt(k)
        b = rng.normal(size=(4, 3, 3)) * 1e6
        b = b + b.transpose(0, 2, 1)
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        x = rng.normal(size=(16, 9, 3)) * 1e-4
        weights = rng.random((16, 9))
        q = np.einsum("nt,ntm->nm", weights, x)
        v = rng.normal(size=q.shape)
        y = rng.normal(size=q.shape)
        fn = make_loss((q, v, y, x, weights))
        states = rng.normal(size=(6, 12, 2, 3)) * np.array([1e-4, 0.1])[:, None]
        initial = np.zeros(4 + b.size)
        args = ((k, d, b), states, rotation)
        (_, scales), _ = fn(initial, *args, np.ones(2))
        force = predict(b, (x @ rotation).reshape(-1, 3)).reshape(x.shape)
        residual = (
            y @ rotation
            - (q @ rotation) * k
            - (v @ rotation) * d
            - np.einsum("nt,ntm->nm", weights, force)
        )
        np.testing.assert_allclose(scales[0], np.mean(residual**2), rtol=1e-12)
        (val, _), grad = fn(initial, *args, scales)
        np.testing.assert_allclose(val, 1.0)
        direction = rng.normal(size=initial.shape)
        h = 1e-4
        finite = (
            fn(h * direction, *args, scales)[0][0]
            - fn(-h * direction, *args, scales)[0][0]
        ) / (2 * h)
        np.testing.assert_allclose(grad @ direction, finite, rtol=1e-6, atol=1e-10)
