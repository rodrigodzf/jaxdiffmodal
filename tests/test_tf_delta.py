import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdiffmodal.time_integrators import solve_tf, solve_tf_delta


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("steps", [1, 101])
def test_delta_matches_driven_nonlinear_iit(mirror, steps):
    with jax.enable_x64():

        def force(q):
            return q * (q @ q)

        args = (jnp.array([0.3, 0.1]), jnp.array([100.0, 14400.0]), 0.02)
        kwargs = dict(
            nl_fn=force,
            u0=jnp.array([0.2, -0.5]),
            v0=jnp.array([1.0, -2.0]),
            xs=jnp.cos(jnp.arange(steps * 2).reshape(steps, 2)),
        )
        expected = solve_tf(*args, **kwargs)
        actual = solve_tf_delta(*args, **kwargs, mirror=mirror)
        for target, result in zip(expected, actual, strict=True):
            np.testing.assert_allclose(result, target, atol=1e-11, rtol=1e-11)


def test_delta_resolves_band_edges_in_float32():
    rate = 48000
    frequency = np.array([1.0, rate / 2 - 1])
    stiffness = jnp.asarray((2 * np.pi * frequency) ** 2, dtype=jnp.float32)
    _, q, v = solve_tf_delta(
        jnp.zeros_like(stiffness),
        stiffness,
        1 / rate,
        rate + 1,
        u0=jnp.ones_like(stiffness),
        mirror=True,
    )
    time = np.arange(rate + 1)[:, None] / rate
    expected = np.cos(2 * np.pi * time * frequency)
    assert q.dtype == v.dtype == jnp.float32
    np.testing.assert_allclose(q[:, 0], expected[:, 0], atol=1e-4)
    np.testing.assert_allclose(q[:, 1], expected[:, 1], atol=0.02)
    assert np.isfinite(v).all()


def test_delta_gradient():
    with jax.enable_x64():

        def objective(k, solver):
            return solver(jnp.array([0.1]), k, 0.01, 101, jnp.sin, jnp.ones(1))[1][
                -1, 0
            ]

        k = jnp.array([9.0])
        expected = jax.grad(objective)(k, solve_tf)
        actual = jax.grad(objective)(k, solve_tf_delta)
        np.testing.assert_allclose(actual, expected, atol=1e-11)


@pytest.mark.parametrize("solver", [solve_tf, solve_tf_delta])
def test_critical_mode_gradients(solver):
    with jax.enable_x64():
        damping = jnp.array([0.0, 2.0, 2.0])
        stiffness = jnp.array([0.0, 1.0, 1.0 + 1e-8])
        q0 = jnp.array([1.0, 0.3, -0.5])
        v0 = jnp.array([0.2, -0.4, 0.6])

        def objective(d, k):
            _, q, v = solver(d, k, 0.1, 10, u0=q0, v0=v0)
            return jnp.sum(q[-1] + v[-1])

        def reference(d, k):
            def mode(damping, stiffness, q, v):
                matrix = jnp.array([[0.0, 1.0], [-stiffness, -damping]])
                return jax.scipy.linalg.expm(0.9 * matrix) @ jnp.array([q, v])

            return jnp.sum(jax.vmap(mode)(d, k, q0, v0))

        for derivative in (jax.jacfwd, jax.jacrev):
            actual = derivative(objective, (0, 1))(damping, stiffness)
            expected = derivative(reference, (0, 1))(damping, stiffness)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
