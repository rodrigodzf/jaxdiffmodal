"""Experimental polarised string and plate updates for the IIT tracking task."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve

from benchmark import iit_training as training
from benchmark.modal_tracking import measure_tracking, run_tracking


def simulate(scales, damping, stiffness, coupling, initial, frames, corrected):
    """Underdamped free release from rest. Vector coupling denotes one stress."""
    dt = 1 / training.RATE
    damp, stiff, nonlinear, amplitude = jnp.exp(scales)
    gamma = damping * damp / 2
    k = stiffness * stiff
    h = coupling * jnp.sqrt(nonlinear)
    q0 = initial * amplitude
    if corrected:
        theta = dt * jnp.sqrt(k - gamma**2)
        decay = jnp.expm1(-gamma * dt)
        radius = 1 + decay
        b = dt * radius * jnp.sinc(theta / jnp.pi)
        curvature = decay**2 + 4 * radius * jnp.sin(theta / 2) ** 2
        loss = -jnp.expm1(-2 * gamma * dt)
        offset = 2 * gamma * b - loss
        start = (offset - curvature) / 2
    else:
        b = dt / (1 + gamma * dt)
        loss = 2 * gamma * b
        curvature = dt * b * k
        offset = jnp.zeros_like(k)
        start = -0.5 * dt**2 * k

    half = dt * b / 2
    root = jnp.sqrt(half)
    string = h.ndim == 1

    def change(q, delta):
        # Solve s + diag(half) Z.T Z (2q + s) = -curvature*q - loss*delta.
        free = -curvature * q - loss * delta
        if string:
            z = h * q
            return free - half * z * (z @ (2 * q + free)) / (1 + z @ (half * z))
        z = h @ q
        scaled = z * root
        factor = jnp.linalg.cholesky(jnp.eye(len(q)) + scaled.T @ scaled)
        force = scaled.T @ (z @ (2 * q + free))
        return free - root * cho_solve((factor, True), force)

    z0 = h * q0 if string else h @ q0
    force0 = z0 * (z0 @ q0) if string else z0.T @ (z0 @ q0)
    delta0 = start * q0 - (half if corrected else dt**2 / 2) * force0

    def step(state, _):
        q, delta = state
        next_delta = delta + change(q, delta)
        velocity = (next_delta + delta - loss * delta - offset * q) / (2 * b)
        if not corrected:
            velocity = (next_delta + delta) / (2 * dt)
        return (q + next_delta, next_delta), (q, velocity)

    _, (q, v) = jax.lax.scan(
        jax.checkpoint(step), (q0 + delta0, delta0), None, length=frames - 1
    )
    return jnp.vstack((q0, q)), jnp.vstack((jnp.zeros_like(q0), v))


def benchmark(folder, string, corrected, frames, dtype, repeats=7):
    def forward(*args):
        return simulate(*args, frames, corrected)

    yield from measure_tracking(
        forward, folder, string, frames, dtype, repeats, corrected=corrected
    )


if __name__ == "__main__":
    run_tracking(__doc__, benchmark, ({"corrected": True}, {"corrected": False}))
