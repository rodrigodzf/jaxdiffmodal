from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from jaxdiffmodal.ftm import (
    forward_STL,
    stiffness_term,
    string_eigenvalues,
    StringParameters,
)
from jaxdiffmodal.kc import string_fd_eigenvalues
from jaxdiffmodal.time_integrators import solve_kc


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


@pytest.mark.parametrize("order", [2, 4])
def test_dense_grid_reference(order):
    p = StringParameters()
    n, dt = 16, 1 / 48000
    h, mass = p.length / n, p.density
    j = np.arange(1, n)
    eye = np.eye(n - 1)
    off = np.eye(n - 1, k=1)
    lap = (off + off.T - 2 * eye) / h**2
    if order == 4:
        lap -= h**2 * (lap @ lap) / 12
    basis = np.sin(np.pi * np.outer(j, j) / n)
    prev = 0.003 * np.exp(-(((j - 6) / 3) ** 2))
    linear = p.Ts0 * lap - p.E * p.I * (lap @ lap)
    curvature = lap @ prev
    stretch = h * p.E * p.A / (2 * p.length)
    # Match the reference's extra h in its start-up step.
    now = prev + 0.5 * dt**2 * h / mass * (
        linear @ prev - stretch * (prev @ curvature) * curvature
    )
    grid = [prev, now]
    for _ in range(255):
        direction = lap @ now
        coupling = 0.5 * dt**2 * stretch * np.outer(direction, direction)
        rhs = (
            2 * mass * now
            + dt**2 * linear @ now
            + (dt * p.d1 / 2 - mass) * prev
            + dt * p.d3 * lap @ (now - prev)
            - coupling @ prev
        )
        prev, now = now, np.linalg.solve((mass + dt * p.d1 / 2) * eye + coupling, rhs)
        grid.append(now)
    initial = forward_STL(basis, np.array(grid[:2]).T, h)
    _, q, _ = solve_kc(
        p,
        string_fd_eigenvalues(n, p.length, order),
        dt,
        len(grid),
        u0=initial[:, 0],
        u1=initial[:, 1],
    )
    np.testing.assert_allclose(q @ basis * (2 / p.length), grid, atol=2e-14, rtol=0)


def test_energy():
    p = StringParameters(d1=0.0, d3=0.0)
    k = string_eigenvalues(16, p.length)
    dt = 1 / 48000
    u0 = 0.002 / jnp.arange(1, 17) ** 1.5
    _, q, _ = solve_kc(p, k, dt, 8193, u0)
    products = q[:-1] * q[1:]
    energy = (
        0.5 * jnp.sum((jnp.diff(q, axis=0) / dt) ** 2, axis=1)
        + 0.5 * products @ stiffness_term(p, k)
        + p.E / (4 * p.rho * p.length**2) * (products @ k) ** 2
    )
    np.testing.assert_allclose(energy, energy[0], rtol=2e-11)


def problem():
    rng = np.random.default_rng(42)
    return tuple(
        map(
            jnp.asarray,
            (
                np.ones(8),
                np.arange(1.0, 6.0) ** 2 * 24,
                rng.normal(size=5) * 0.001,
                rng.normal(size=5),
                rng.normal(size=(27, 5)) * 300,
                rng.normal(size=(2, 5)),
            ),
        )
    )


def loss(inputs, adjoint, checkpoint):
    multipliers, k, q0, v0, xs, weights = inputs
    base = StringParameters()
    fields = ("A", "I", "rho", "E", "d1", "d3", "Ts0", "length")
    params = replace(
        base,
        **{
            name: getattr(base, name) * factor
            for name, factor in zip(fields, multipliers, strict=True)
        },
    )
    (end, speed), q, v = solve_kc(
        params,
        k,
        1 / 48000,
        u0=q0,
        v0=v0,
        xs=xs,
        readout=weights,
        adjoint=adjoint,
        checkpoint=checkpoint,
    )
    return jnp.sum(q**2) * 1e6 + jnp.sum(v**2) + end.sum() + speed.sum()


@pytest.mark.parametrize("checkpoint", [None, 5, 13])
def test_adjoint(checkpoint):
    inputs = problem()
    expected = jax.value_and_grad(loss)(inputs, "autodiff", None)
    actual = jax.jit(jax.value_and_grad(lambda x: loss(x, "custom", checkpoint)))(
        inputs
    )
    for result, target in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(result, target, rtol=1e-8, atol=1e-9)


def test_directional_derivative():
    inputs = problem()
    direction = jax.tree.map(
        lambda x: x * jnp.cos(jnp.arange(x.size).reshape(x.shape)), inputs
    )

    def evaluate(t, mode):
        varied = jax.tree.map(lambda x, d: x + t * d, inputs, direction)
        return loss(varied, mode, 7)

    h = 1e-5
    expected = (evaluate(h, "autodiff") - evaluate(-h, "autodiff")) / (2 * h)
    actual = jax.grad(evaluate)(0.0, "custom")
    np.testing.assert_allclose(actual, expected, rtol=1e-7)


@pytest.mark.parametrize("samples", [1, 2, 9, 10])
def test_unforced_readout(samples):
    p = StringParameters()
    k = string_eigenvalues(3, p.length)
    weights = jnp.array([1.0, -2.0, 3.0])

    def run(u, mode, readout):
        return solve_kc(
            p, k, 1 / 48000, samples, u, adjoint=mode, checkpoint=4, readout=readout
        )

    u = jnp.array([0.001, 0.002, 0.003])
    (end, speed), q, v = run(u, "autodiff", None)
    np.testing.assert_array_equal(end, q[-1])
    np.testing.assert_array_equal(speed, v[-1])

    def objective(x):
        _, y, z = run(x, "custom", weights)
        return y.sum() + z.sum()

    def reference(x):
        _, y, z = run(x, "autodiff", None)
        return (y @ weights).sum() + (z @ weights).sum()

    actual = jax.jit(jax.vmap(jax.value_and_grad(objective)))(jnp.stack([u, 2 * u]))
    expected = jax.vmap(jax.value_and_grad(reference))(jnp.stack([u, 2 * u]))
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)


def test_forced_second_order_convergence():
    p = StringParameters(d3=0.0)
    k = np.asarray(string_eigenvalues(3, p.length))
    omega2 = stiffness_term(p, k)
    initial = np.array([0.002, -0.001, 0.0005, 0.1, 0.2, -0.3])
    duration = 0.002

    def force(t):
        return np.cos(2500 * t) * np.array([1000.0, -200.0, 400.0])

    def ode(t, state):
        q, v = state[:3], state[3:]
        stretch = p.E / (p.rho * p.length**2) * (k @ (q**2))
        acceleration = force(t) - (omega2 + stretch * k) * q - p.d1 / p.density * v
        return np.concatenate([v, acceleration])

    solution = solve_ivp(
        ode,
        (0, duration),
        initial,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    errors = []
    for steps in (64, 128, 256):
        t = np.linspace(0, duration, steps + 1)
        _, q, v = solve_kc(
            p, k, duration / steps, u0=initial[:3], v0=initial[3:], xs=force(t[:, None])
        )
        reference = solution.sol(t).T
        errors.append(
            [np.max(abs(q - reference[:, :3])), np.max(abs(v - reference[:, 3:]))]
        )
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4, rtol=0.02)
