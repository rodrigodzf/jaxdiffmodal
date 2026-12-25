import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from jaxdiffmodal.time_integrators import (
    make_tm_nl_fn,
    make_vk_nl_fn,
    solve_strang,
    solve_tf_fourth_order,
)


@pytest.mark.parametrize("model", ["string", "plate"])
@pytest.mark.parametrize("mirrored_delta", [False, True])
def test_fourth_order_displacement_and_velocity(model, mirrored_delta):
    with jax.enable_x64():
        damping = np.array([0.2, 0.7])
        stiffness = np.array([9.0, 40.0])
        initial = np.array([0.3, -0.2, 0.5, 0.1])
        if model == "string":
            k = np.array([1.0, 4.0])
            force = make_tm_nl_fn(jnp.array(k), jnp.tile(k, (2, 1)))

            def reference_force(q):
                return k * q * (k @ q**2)

        else:
            h = np.array([[[1.0, 2.0], [2.0, 3.0]], [[4.0, -1.0], [-1.0, 2.0]]])
            force = make_vk_nl_fn(jnp.array(h))

            def reference_force(q):
                return ((h @ q) @ q) @ (h @ q)

        def rhs(_, state):
            q, v = state[:2], state[2:]
            return np.r_[v, -damping * v - stiffness * q - reference_force(q)]

        target = solve_ivp(
            rhs,
            (0, 1),
            initial,
            t_eval=np.linspace(0, 1, 33),
            method="DOP853",
            rtol=1e-13,
            atol=1e-15,
        )
        assert target.success
        errors = []
        for n in (1, 2, 4):
            final, q, v = solve_tf_fourth_order(
                jnp.array(damping),
                jnp.array(stiffness),
                1 / 32,
                33,
                force,
                jnp.array(initial[:2]),
                jnp.array(initial[2:]),
                substeps=n,
                mirrored_delta=mirrored_delta,
            )
            np.testing.assert_array_equal(final, (q[-1], v[-1]))
            error = (np.column_stack((q, v)) - target.y.T).reshape(33, 2, 2)
            errors.append(np.linalg.norm(error, axis=(0, 2)))
        np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 16, rtol=0.05)


@pytest.mark.parametrize("samples", [1, 51])
@pytest.mark.parametrize("mirrored_delta", [False, True])
def test_exact_linear_flow(samples, mirrored_delta):
    with jax.enable_x64():
        args = (
            jnp.array([0.0, 0.1, 4.0, 7.0]),
            jnp.array([0.0, 9.0, 4.0, 4.0]),
            0.02,
            samples,
        )
        initial = dict(u0=jnp.arange(4.0), v0=jnp.ones(4))
        expected = solve_strang(*args, **initial)
        actual = solve_tf_fourth_order(*args, **initial, mirrored_delta=mirrored_delta)
        np.testing.assert_allclose(actual[1:], expected[1:], atol=1e-12)


@pytest.mark.parametrize("mirrored_delta", [False, True])
def test_differentiate_nonlinear_parameter(mirrored_delta):
    with jax.enable_x64():

        def displacement(scale):
            return solve_tf_fourth_order(
                jnp.zeros(1),
                jnp.ones(1),
                0.02,
                51,
                lambda q: scale * jnp.sin(q),
                jnp.ones(1),
                substeps=2,
                mirrored_delta=mirrored_delta,
            )[1][-1, 0]

        eps = 1e-5
        expected = (displacement(1 + eps) - displacement(1 - eps)) / (2 * eps)
        np.testing.assert_allclose(jax.grad(displacement)(1.0), expected, rtol=1e-7)


@pytest.mark.parametrize("interpolation", ["zoh", "linear", "cubic"])
@pytest.mark.parametrize("substeps", [1, 2])
def test_driven_mirrored_delta_matches_state_space(interpolation, substeps):
    with jax.enable_x64():

        def force(q):
            return q * (q @ q)

        def simulate(mirror):
            return solve_tf_fourth_order(
                jnp.array([0.2, 0.1, 4.0, 7.0]),
                jnp.array([9.0, 14400.0, 4.0, 4.0]),
                0.02,
                nl_fn=force,
                u0=0.1 * jnp.ones(4),
                v0=jnp.ones(4),
                xs=jnp.cos(jnp.arange(404).reshape(101, 4)),
                interpolation=interpolation,
                substeps=substeps,
                mirrored_delta=mirror,
            )

        expected, actual = simulate(False), simulate(True)
        np.testing.assert_allclose(actual[1:], expected[1:], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(actual[0], (actual[1][-1], actual[2][-1]))


def test_fourth_order_delta_float32_edges():
    rate = 48000
    freq = np.array([1.0, 23999.0])
    k = jnp.asarray((2 * np.pi * freq) ** 2, dtype=jnp.float32)
    _, q, v = solve_tf_fourth_order(
        jnp.zeros_like(k),
        k,
        1 / rate,
        rate + 1,
        u0=jnp.ones_like(k),
        mirrored_delta=True,
    )
    t = np.arange(rate + 1)[:, None] / rate
    expected = np.cos(2 * np.pi * freq * t)
    assert q.dtype == v.dtype == jnp.float32
    np.testing.assert_allclose(q[:, 0], expected[:, 0], atol=1e-4)
    np.testing.assert_allclose(q[:, 1], expected[:, 1], atol=0.02)
    assert np.isfinite(v).all()
