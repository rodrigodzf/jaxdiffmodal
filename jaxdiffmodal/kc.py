"""Modal Kirchhoff–Carrier integration in forward_STL coordinates."""

from functools import partial

import jax
import jax.numpy as jnp

from jaxdiffmodal.ftm import damping_term, stiffness_term, StringParameters


def string_fd_eigenvalues(intervals: int, length: float, order: int = 4):
    """Positive eigenvalues of -Dxx for a string with intervals - 1 modes."""
    if intervals < 2 or order not in (2, 4):
        raise ValueError("use at least two intervals and spatial order 2 or 4")
    modes = jnp.arange(1, intervals)
    sine_squared = jnp.sin(jnp.pi * modes / (2 * intervals)) ** 2
    spectrum = 4 * (intervals / length) ** 2 * sine_squared
    return spectrum if order == 2 else spectrum * (1 + sine_squared / 3)


def _solve_rank_one(rhs, direction, strength):
    """Solve (I + strength * direction direction.T) y = rhs."""
    scale = strength / (1 + strength * jnp.dot(direction, direction))
    return rhs - direction * (scale * jnp.dot(direction, rhs))


def _scan(count, coefficients, initial, forces):
    a, b, eigenvalues, strength = coefficients

    def step(state, force):
        previous, current = state
        linear = a * current + b * previous
        if force is not None:
            linear = linear + force
        direction = eigenvalues * current
        rhs = linear - strength * direction * jnp.dot(direction, previous)
        following = _solve_rank_one(rhs, direction, strength)
        return (current, following), following

    return jax.lax.scan(step, initial, forces, length=count)[1]


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def _adjoint_scan(count, coefficients, initial, forces):
    return _scan(count, coefficients, initial, forces)


def _forward(count, coefficients, initial, forces):
    following = _scan(count, coefficients, initial, forces)
    return following, (coefficients, initial, following, forces is not None)


def _backward(count, residual, cotangent):
    coefficients, initial, following, driven = residual
    a, b, eigenvalues, strength = coefficients
    trajectory = jnp.concatenate((jnp.stack(initial), following))

    def reverse(carry, inputs):
        previous_bar, current_bar, (da, db, de, ds) = carry
        previous, current, next_q, direct = inputs
        direction = eigenvalues * current
        # The implicit residual has the same symmetric Jacobian in both solves.
        eta = _solve_rank_one(current_bar + direct, direction, strength)
        total = previous + next_q
        projection = jnp.dot(direction, total)
        dual_projection = jnp.dot(direction, eta)
        direction_bar = -strength * (projection * eta + dual_projection * total)
        gradients = (
            da + eta * current,
            db + eta * previous,
            de + direction_bar * current,
            ds - dual_projection * projection,
        )
        carry = (
            b * eta - strength * dual_projection * direction,
            previous_bar + a * eta + eigenvalues * direction_bar,
            gradients,
        )
        return carry, eta if driven else None

    zero = jnp.zeros_like(initial[0])
    carry = zero, zero, jax.tree.map(jnp.zeros_like, coefficients)
    inputs = trajectory[:-2], trajectory[1:-1], following, cotangent
    (dp, du, gradients), df = jax.lax.scan(reverse, carry, inputs, reverse=True)
    return gradients, (dp, du), df


_adjoint_scan.defvjp(_forward, _backward)


def solve_kc(
    string_params: StringParameters,
    lambda_mu: jax.Array,
    dt: float,
    n_steps: int | None = None,
    u0: jax.Array | None = None,
    v0: jax.Array | None = None,
    xs: jax.Array | None = None,
    *,
    adjoint: str = "autodiff",
    checkpoint: int | None = None,
    readout: jax.Array | None = None,
    u1: jax.Array | None = None,
):
    """Integrate a stiff string with the non-SAV Kirchhoff–Carrier scheme.

    Pass positive spectral or difference eigenvalues of -Dxx and forward_STL
    modal coordinates. xs[t] is mass-normalised modal acceleration at t*dt.
    A Taylor step uses xs[0] unless u1 supplies the second displacement.
    In that case v0 only sets the reported initial velocity.

    Returns ((last_q, last_v), q, v), including sample zero. Velocities use
    centred differences after sample zero. Optional readout weights of shape
    (modes,) or (channels, modes) project both histories, leaving the final
    state modal. With checkpoint=C, rematerialise blocks of C steps in reverse.
    Use adjoint="custom" for the analytical reverse scan or "autodiff" for
    native JAX differentiation including forward mode.

    The reference uses backward frequency-dependent damping. Choose dt so
    dt**2 * omega_squared + 2 * dt * d3 * lambda_mu / (rho*A) < 4 per mode.
    """
    if adjoint not in ("autodiff", "custom"):
        raise ValueError("adjoint must be 'autodiff' or 'custom'")
    if checkpoint is not None and (not isinstance(checkpoint, int) or checkpoint < 1):
        raise ValueError("checkpoint must be a positive integer")
    if lambda_mu.ndim != 1 or not lambda_mu.size:
        raise ValueError("lambda_mu must be a non-empty vector")
    if n_steps is None and xs is not None:
        n_steps = xs.shape[0]
    if n_steps is None or n_steps < 1:
        raise ValueError("provide positive n_steps or xs")
    if xs is not None and xs.shape != (n_steps, lambda_mu.size):
        raise ValueError("xs must have shape (n_steps, n_modes)")
    for value in (u0, v0, u1):
        if value is not None and value.shape != lambda_mu.shape:
            raise ValueError("initial conditions must have shape (n_modes,)")
    if readout is not None and (
        readout.ndim not in (1, 2) or readout.shape[-1] != lambda_mu.size
    ):
        raise ValueError("readout must have shape (modes,) or (channels, modes)")

    p = string_params
    stiffness = stiffness_term(p, lambda_mu)
    damping = damping_term(p, lambda_mu)
    beta = p.E / (p.rho * p.length**2)
    values = (u0, v0, u1, xs)
    dtype = jnp.result_type(
        stiffness, damping, beta, dt, *(x for x in values if x is not None)
    )
    eigenvalues = jnp.asarray(lambda_mu, dtype)
    zero = jnp.zeros_like(eigenvalues)
    q0 = zero if u0 is None else jnp.asarray(u0, dtype)
    velocity = zero if v0 is None else jnp.asarray(v0, dtype)

    def project(q):
        return q if readout is None else q @ readout.T

    first = project(q0[None]), project(velocity[None])
    if n_steps == 1:
        return (q0, velocity), *first

    if u1 is None:
        direction = eigenvalues * q0
        acceleration = -stiffness * q0 - damping * velocity
        acceleration -= beta * direction * jnp.dot(direction, q0)
        if xs is not None:
            acceleration += xs[0]
        q1 = q0 + dt * velocity + 0.5 * dt**2 * acceleration
    else:
        q1 = jnp.asarray(u1, dtype)

    loss = dt * p.d3 * eigenvalues / p.density
    offset = dt * p.d1 / (2 * p.density)
    scale = 1 / (1 + offset)
    coefficients = (
        scale * (2 - dt**2 * stiffness - loss),
        scale * (offset - 1 + loss),
        eigenvalues,
        jnp.asarray(scale * dt**2 * beta / 2, dtype),
    )
    forces = None if xs is None else scale * dt**2 * xs[1:].astype(dtype)
    scan = _adjoint_scan if adjoint == "custom" else _scan

    def segment(state, inputs, count):
        following = scan(count, coefficients, state, inputs)
        path = jnp.concatenate((jnp.stack(state), following))
        speeds = (following - path[:-2]) / (2 * dt)
        return (path[-2], path[-1]), (project(path[1:-1]), project(speeds), speeds[-1])

    state = q0, q1
    remaining = n_steps - 1
    positions, velocities = [first[0]], [first[1]]
    if checkpoint is not None:
        blocks, remaining = divmod(remaining, checkpoint)
        if blocks:
            split = blocks * checkpoint
            chunks = None
            if forces is not None:
                chunks = forces[:split].reshape(blocks, checkpoint, -1)
                forces = forces[split:]
            block = jax.checkpoint(partial(segment, count=checkpoint))
            state, (q, v, last) = jax.lax.scan(block, state, chunks, length=blocks)
            positions.append(q.reshape(split, *q.shape[2:]))
            velocities.append(v.reshape(split, *v.shape[2:]))
            velocity = last[-1]
    if remaining:
        state, (q, v, velocity) = segment(state, forces, remaining)
        positions.append(q)
        velocities.append(v)
    return (state[0], velocity), jnp.concatenate(positions), jnp.concatenate(velocities)
