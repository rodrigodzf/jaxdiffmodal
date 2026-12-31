import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from jaxdiffmodal.time_integrators import solve_strang


@pytest.mark.parametrize("samples", [1, 101])
def test_linear_damping_regimes(samples):
    with jax.enable_x64():
        damping = jnp.array([0.0, 0.1, 4.0, 7.0])
        stiffness = jnp.array([0.0, 9.0, 4.0, 4.0])
        q0 = jnp.array([1.0, 2.0, 3.0, 4.0])
        v0 = jnp.array([2.0, 0.0, -1.0, 1.0])
        final, q, v = solve_strang(damping, stiffness, 0.02, samples, u0=q0, v0=v0)
        np.testing.assert_array_equal(final, (q[-1], v[-1]))
        for i in range(len(damping)):
            matrix = np.array([[0, 1], [-stiffness[i], -damping[i]]])
            expected = [
                expm(matrix * t) @ [q0[i], v0[i]] for t in np.arange(samples) * 0.02
            ]
            np.testing.assert_allclose(
                np.column_stack((q[:, i], v[:, i])), expected, atol=1e-12
            )


def test_nonlinear_second_order():
    with jax.enable_x64():
        k = (np.pi * np.arange(1, 3)) ** 2
        damping = 0.1 + 0.01 * k
        stiffness = k + 0.01 * k**2

        def force(q):
            return 0.5 * k * q * (k @ q**2)

        def rhs(t, state):
            q, v = state[:2], state[2:]
            return np.r_[v, -damping * v - stiffness * q - force(q)]

        initial = np.array([0.2, 0.1, 0.0, 0.0])
        target = solve_ivp(
            rhs,
            (0, 1),
            initial,
            t_eval=np.arange(65) / 64,
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        errors = []
        for n in (1, 2, 4):
            _, q, v = solve_strang(
                jnp.array(damping),
                jnp.array(stiffness),
                1 / 64,
                65,
                force,
                jnp.array(initial[:2]),
                substeps=n,
            )
            errors.append(np.linalg.norm(np.column_stack((q, v)) - target.y.T))
        np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.01)


def test_gradient_through_flow():
    with jax.enable_x64():

        def displacement(stiffness):
            return solve_strang(jnp.zeros(1), stiffness, 0.01, 101, u0=jnp.ones(1))[1][
                -1, 0
            ]

        np.testing.assert_allclose(
            jax.grad(displacement)(jnp.array([4.0])), [-np.sin(2) / 4], atol=1e-12
        )


def test_mixed_precision_initial_state():
    with jax.enable_x64():
        _, q, v = solve_strang(
            jnp.zeros(1), jnp.ones(1), 0.1, 2, u0=jnp.ones(1, dtype=jnp.float32)
        )
        np.testing.assert_allclose(q[-1], [np.cos(0.1)], rtol=1e-12)
        np.testing.assert_allclose(v[-1], [-np.sin(0.1)], rtol=1e-12)


@pytest.mark.parametrize("samples,substeps", [(0, 1), (2, 0)])
def test_invalid_step_counts(samples, substeps):
    with pytest.raises(ValueError, match="positive"):
        solve_strang(jnp.zeros(1), jnp.ones(1), 0.1, samples, substeps=substeps)
