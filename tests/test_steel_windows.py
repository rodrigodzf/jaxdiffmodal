"""Verify the window contraction used in long-window identification."""

import jax
import jax.numpy as jnp
import numpy as np

from benchmark.steel_blind import cubic_average


def test_cubic_moments_match_direct_values_and_gradients():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(35, 47, 5))
    weights = rng.random(x.shape[:2])
    weights /= weights.sum(axis=1, keepdims=True)
    b = rng.normal(size=(7, 5, 5))
    target = rng.normal(size=(35, 5))
    with jax.enable_x64():
        average = cubic_average(x, weights)

        def direct(raw):
            forms = (raw + raw.transpose(0, 2, 1)) / 2
            bx = jnp.einsum("rij,ntj->ntri", forms, x)
            return jnp.einsum(
                "nt,ntri,ntr->ni", weights, bx, jnp.einsum("ntri,nti->ntr", bx, x)
            )

        def compressed(raw):
            return average((raw + raw.transpose(0, 2, 1)) / 2)

        np.testing.assert_allclose(compressed(b), direct(b), atol=1e-11)

        def gradient(f):
            return jax.grad(lambda raw: jnp.sum(f(raw) * target))(jnp.asarray(b))

        np.testing.assert_allclose(gradient(compressed), gradient(direct), atol=1e-11)
