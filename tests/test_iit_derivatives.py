import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxdiffmodal import time_integrators as ti
from jaxdiffmodal.time_integrators import solve_iit


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("plate", [False, True])
def test_derivatives_match_original_solver(order, plate):
    with jax.enable_x64():
        h = jnp.array([2.0, 3.0, 1.0])
        if plate:
            h = jnp.array(
                [
                    [[2.0, 0.3, -0.2], [0.3, 1.0, 0.5], [-0.2, 0.5, 3.0]],
                    [[1.0, 0.0, 0.1], [0.0, 4.0, 0.2], [0.1, 0.2, 1.0]],
                ]
            )
        dt, steps = 0.02, 33
        observations = jnp.cos(jnp.arange(6 * (steps - 1)).reshape(steps - 1, 2, 3))
        theta = jnp.array(
            [
                0.3,
                0.5,
                0.1,
                25.0,
                14400.0,
                (jnp.pi / dt) ** 2 + 0.05**2,
                0.3,
                -0.2,
                0.4,
                0.5,
                0.2,
                -0.8,
                1.2,
            ]
        )

        def sample(q, v, target):
            return jnp.sum((q - target[0]) ** 2 + 0.001 * (v - target[1]) ** 2)

        def evaluate(params, method):
            damping, stiffness, q, v = params[:-1].reshape(4, 3)
            strength = params[-1]
            args = (damping, stiffness, dt, steps)
            if method == "original":

                def force(x):
                    if plate:
                        return strength * ti.make_vk_nl_fn(h)(x)
                    return strength * (h * x * (h @ (x * x)))

                solver = ti.solve_tf_delta if order == 2 else ti.solve_tf_fourth_order
                options = {"mirror": True} if order == 2 else {"mirrored_delta": True}
                _, x, y = solver(*args, nl_fn=force, u0=q, v0=v, **options)
                return jnp.sum(jax.vmap(sample)(x[1:], y[1:], observations))
            return solve_iit(
                *args,
                h,
                q,
                v,
                strength=strength,
                order=order,
                differentiation=method,
                sample_loss=sample,
                observations=observations,
            )

        expected, gradient = jax.value_and_grad(evaluate)(theta, "original")
        for method in ("autodiff", "adjoint", "forward"):
            np.testing.assert_allclose(evaluate(theta, method), expected, rtol=1e-12)
            derive = jax.jacfwd if method == "forward" else jax.grad
            actual = derive(evaluate)(theta, method)
            np.testing.assert_allclose(actual, gradient, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("order", [2, 4])
def test_single_sample(order):
    x = jnp.array([0.3])

    def loss(q):
        positions, velocities = solve_iit(x, x, 0.01, 1, x, q, order=order)
        return jnp.sum(positions + velocities)

    np.testing.assert_array_equal(jax.grad(loss)(x), jnp.ones_like(x))


@pytest.mark.parametrize("order", [2, 4])
def test_batched_trajectory_derivative(order):
    with jax.enable_x64():

        def probe(theta, method):
            damping, stiffness, strength, amplitude = jnp.exp(theta)
            q, v = solve_iit(
                damping * jnp.array([0.5, 0.2]),
                stiffness * jnp.array([10.0, 50.0]),
                0.01,
                51,
                jnp.array([1.0, 3.0]),
                amplitude * jnp.array([0.7, -0.2]),
                order=order,
                strength=strength,
                differentiation=method,
            )
            return q[0, 0] + q[20, 1] + v[-1, 0]

        theta = jnp.array([[0.2, -0.1, 0.4, 0.2], [-0.3, 0.1, -0.2, 0.4]])
        direction = jnp.array([1.0, 0.3, -0.8, -0.1])

        def objective(x):
            return probe(x, "autodiff")

        eps = 1e-5
        evaluate = jax.vmap(objective)
        expected = (
            evaluate(theta + eps * direction) - evaluate(theta - eps * direction)
        ) / (2 * eps)
        for method, transform in [("adjoint", jax.grad), ("forward", jax.jacfwd)]:
            gradient = jax.jit(jax.vmap(transform(lambda x: probe(x, method))))(theta)
            np.testing.assert_allclose(
                gradient @ direction, expected, rtol=1e-8, atol=1e-9
            )
