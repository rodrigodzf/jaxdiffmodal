import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdiffmodal.time_integrators import solve_strang, solve_tf


@pytest.mark.parametrize("driven", [False, True])
def test_velocity_matches_damped_half_impulses(driven):
    with jax.enable_x64():
        dt = 0.02
        damping = jnp.array([0.2, 1.0])
        stiffness = jnp.array([25.0, 2500.0])
        q0 = jnp.array([0.4, -0.5])
        v0 = jnp.array([-0.1, 0.2])
        xs = jnp.cos(jnp.arange(100).reshape(50, 2)) if driven else jnp.zeros((50, 2))

        def force(q):
            return q * (q @ q)

        state, q, v = solve_tf(
            damping, stiffness, dt, len(xs), force, q0, v0, xs if driven else None
        )
        if not driven:
            _, qs, vs = solve_strang(damping, stiffness, dt, len(xs), force, q0, v0)
            np.testing.assert_allclose(q, qs, atol=1e-12, rtol=0)
            np.testing.assert_allclose(v, vs, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(v[0], v0)
        np.testing.assert_array_equal(state[0], q[-1])
        np.testing.assert_array_equal(state[2], v[-1])

        gamma = damping / 2
        omega = jnp.sqrt(stiffness - gamma**2)
        radius = jnp.exp(-gamma * dt)
        b = radius * jnp.sin(omega * dt) / omega
        real = radius * jnp.cos(omega * dt)
        outgoing0 = v0 + dt / 2 * (xs[0] - force(q0))
        first = (real + gamma * b) * q0 + b * outgoing0
        np.testing.assert_allclose(q[1], first, atol=1e-14, rtol=0)
        kicks = dt * (xs[1:] - jax.vmap(force)(q[1:]))
        future = jnp.concatenate([q[2:], state[1][None]])
        expected = 2 * real * q[1:] - radius**2 * q[:-1] + b * kicks
        np.testing.assert_allclose(future, expected, atol=1e-13)
        outgoing = v[1:] + kicks / 2
        np.testing.assert_allclose(
            future, (real + gamma * b) * q[1:] + b * outgoing, atol=1e-13
        )


def test_removes_centred_difference_attenuation():
    with jax.enable_x64():
        t = jnp.arange(101) * 0.01
        _, q, v = solve_tf(
            jnp.zeros(1), jnp.array([2500.0]), 0.01, len(t), u0=jnp.ones(1)
        )
        np.testing.assert_allclose(q[:, 0], np.cos(50 * t), atol=1e-12, rtol=0)
        np.testing.assert_allclose(v[:, 0], -50 * np.sin(50 * t), atol=2e-12, rtol=0)


@pytest.mark.parametrize("samples", [1, 20])
def test_velocity_at_nyquist(samples):
    with jax.enable_x64():
        dt = 0.01
        k = jnp.array([0.0, (np.pi / dt) ** 2])
        _, q, v = solve_tf(jnp.zeros(2), k, dt, samples, u0=jnp.ones(2), v0=jnp.ones(2))
        np.testing.assert_allclose(
            q[:, 1], (-1.0) ** np.arange(samples), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(v[:, 0], 1.0, atol=1e-12)
        np.testing.assert_allclose(v[:, 1], (-1.0) ** np.arange(samples), atol=1e-12)
