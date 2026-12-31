import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from jaxdiffmodal.time_integrators import solve_strang, solve_tf_fourth_order


@pytest.mark.parametrize("solver", [solve_strang, solve_tf_fourth_order])
@pytest.mark.parametrize("interpolation", ["zoh", "linear", "cubic"])
def test_piecewise_driven_flow(solver, interpolation):
    with jax.enable_x64():
        dt = 0.125
        damping = np.array([0.0, 0.5, 4.0, 7.0])
        stiffness = np.array([0.0, 9.0, 4.0, 4.0])
        xs = np.random.default_rng(42).normal(size=(7, 4))
        initial = np.arange(8) / 8
        expected = [initial]
        for i in range(len(xs) - 1):
            start = max(0, min(i - 1, len(xs) - 4))
            nodes = np.arange(start, start + 4)
            polynomial = np.polynomial.polynomial.polyfit(nodes - i, xs[nodes], 3)

            def rhs(t, state):
                q, v = np.split(state, 2)
                if interpolation == "zoh":
                    x = xs[i]
                elif interpolation == "linear":
                    x = xs[i] + t / dt * (xs[i + 1] - xs[i])
                else:
                    x = np.polynomial.polynomial.polyval(t / dt, polynomial)
                return np.r_[v, x - damping * v - stiffness * q]

            ref = solve_ivp(
                rhs, (0, dt), expected[-1], method="DOP853", rtol=1e-13, atol=1e-15
            )
            assert ref.success
            expected.append(ref.y[:, -1])

        final, q, v = solver(
            jnp.array(damping),
            jnp.array(stiffness),
            dt,
            u0=jnp.array(initial[:4]),
            v0=jnp.array(initial[4:]),
            xs=jnp.array(xs),
            interpolation=interpolation,
            substeps=3,
        )
        np.testing.assert_array_equal(final, (q[-1], v[-1]))
        np.testing.assert_allclose(
            np.column_stack((q, v)), expected, atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("samples", [1, 2, 3])
def test_short_input(samples):
    with jax.enable_x64():
        t = jnp.arange(samples, dtype=float)[:, None]
        _, q, v = solve_tf_fourth_order(
            jnp.zeros(1), jnp.zeros(1), 1.0, xs=t ** (samples - 1)
        )
        np.testing.assert_allclose(v, t**samples / samples, atol=1e-13)
        np.testing.assert_allclose(
            q, t ** (samples + 1) / (samples * (samples + 1)), atol=1e-13
        )


def test_driven_duffing_convergence():
    with jax.enable_x64():

        def rhs(t, state):
            q, v = state
            return v, 12 * np.cos(13 * t) - 0.4 * v - 25 * q - 30 * q**3

        target = solve_ivp(
            rhs,
            (0, 2),
            [0.4, 0.0],
            method="DOP853",
            rtol=1e-13,
            atol=1e-15,
            dense_output=True,
        )
        assert target.success
        errors = []
        for rate in (128, 256):
            t = np.arange(2 * rate + 1) / rate
            _, q, v = solve_tf_fourth_order(
                jnp.array([0.4]),
                jnp.array([25.0]),
                1 / rate,
                nl_fn=lambda q: 30 * q**3,
                u0=jnp.array([0.4]),
                xs=jnp.asarray(12 * np.cos(13 * t[:, None])),
            )
            reference = target.sol(t).T
            errors.append(
                np.linalg.norm(np.column_stack((q, v)) - reference, axis=0)
                / np.linalg.norm(reference, axis=0)
            )
        np.testing.assert_allclose(errors[0] / errors[1], 16, rtol=0.1)


def test_input_and_stiffness_gradients():
    with jax.enable_x64():

        def objective(x):
            return solve_tf_fourth_order(
                jnp.array([0.2]), x[:1], 0.2, nl_fn=jnp.sin, xs=x[1:, None], substeps=2
            )[1][-1, 0]

        x = jnp.arange(6.0) + 1
        eps = 1e-5
        finite = [
            (objective(x + step) - objective(x - step)) / (2 * eps)
            for step in eps * jnp.eye(len(x))
        ]
        np.testing.assert_allclose(jax.grad(objective)(x), finite, atol=1e-9)
