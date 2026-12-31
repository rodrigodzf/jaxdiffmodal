from collections.abc import Callable
from functools import partial
from math import comb

import einops
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from jaxdiffmodal import _iit
from jaxdiffmodal.ftm import PlateParameters, StringParameters
from jaxdiffmodal.kc import solve_kc as solve_kc


def A_inv_vector(
    h: float,
    damping: Float[Array, " N"],
) -> Float[Array, " N"]:
    return 2.0 * h**2 / (2.0 + damping * h)


def B_vector(
    h: float,
    stiffness: Float[Array, " N"],
) -> Float[Array, " N"]:
    return 2.0 / h**2 - stiffness


def C_vector(
    h: float,
    damping: Float[Array, " N"],
) -> Float[Array, " N"]:
    return -1.0 / h**2 + (damping / (2.0 * h))


def make_identity_nl_fn() -> Callable[[Float[Array, " N"]], Float[Array, " N"]]:
    def nl_fn(q: Float[Array, " N"]) -> Float[Array, " N"]:
        return q

    return nl_fn


def make_vk_nl_fn(
    H: Float[Array, "N N N"],
) -> Callable[[Float[Array, " N"]], Float[Array, " N"]]:
    r"""
    Create nonlinear function for von Kármán plate dynamics.

    Constructs a function that computes the nonlinear coupling term
    in the von Kármán plate equations using the H-tensor.

    Parameters
    ----------
    H : jax.numpy.ndarray
        Nonlinear coupling tensor of shape (n_modes, n_modes, n_modes)

    Returns
    -------
    callable
        Function that computes nonlinear term: nl_fn(q) -> jax.numpy.ndarray
        The returned function takes modal amplitudes q and returns the
        nonlinear coupling terms.

    Notes
    -----
    The nonlinear term is computed as:

    $$\text{nl}_s = \sum_{n,p,q,r} H_{npq} H_{nrs} q_p q_q q_r$$

    This represents the cubic nonlinearity in the von Kármán plate equations
    arising from geometric nonlinearities.
    """

    def nl_fn(q: Float[Array, " N"]) -> Float[Array, " N"]:
        # Type ignore for einops.einsum as it has complex overload matching
        return einops.einsum(  # type: ignore
            H,
            H,
            q,
            q,
            q,
            "n p q, n r s, p, q, r -> s",
        )

    return nl_fn


def make_tm_nl_fn(
    lambda_mu: Float[Array, " N"], factors: Float[Array, "N N"]
) -> Callable[[Float[Array, " N"]], Float[Array, " N"]]:
    r"""
    Create nonlinear function for Timoshenko beam dynamics.

    Constructs a function that computes the nonlinear coupling term
    for Timoshenko beam equations with geometric nonlinearities.

    Parameters
    ----------
    lambda_mu : jax.numpy.ndarray
        Modal coupling coefficients for nonlinear terms
    factors : jax.numpy.ndarray
        Coupling matrix between modes

    Returns
    -------
    callable
        Function that computes nonlinear term: nl_fn(q) -> jax.numpy.ndarray
        The returned function takes modal amplitudes q and returns
        nonlinear coupling terms.

    Notes
    -----
    The nonlinear term is computed as:

    $$\text{nl}_\mu = \lambda_\mu q_\mu \sum_\nu F_{\mu\nu} q_\nu^2$$

    where $F_{\mu\nu}$ are the coupling factors between modes.
    """

    def nl_fn(q: Float[Array, " N"]) -> Float[Array, " N"]:
        return lambda_mu * q * (factors @ q**2)

    return nl_fn


def plate_tau_with_density(plate_params: PlateParameters) -> float:
    r"""
    Compute normalized time constant for plate dynamics.

    Calculates the characteristic time scale for plate vibrations
    normalized by the material density.

    Parameters
    ----------
    plate_params : PlateParameters
        Plate parameters containing material properties and dimensions

    Returns
    -------
    float
        Normalized time constant $\tau/\rho$ where $\tau$ is the
        characteristic time scale and $\rho$ is the density

    Notes
    -----
    The time constant is computed as:

    $$\frac{\tau}{\rho} = \frac{Eh}{2\rho l_1 l_2 (1-\nu^2)}$$

    where $E$ is Young's modulus, $h$ is thickness, $l_1, l_2$ are
    plate dimensions, $\nu$ is Poisson's ratio, and $\rho$ is density.
    """
    plate_tau = (plate_params.E * plate_params.h) / (
        2 * plate_params.l1 * plate_params.l2 * (1 - plate_params.nu**2)
    )
    return plate_tau / plate_params.density


def string_tau_with_density(string_params: StringParameters) -> float:
    r"""
    Compute normalized time constant for string dynamics.

    Calculates the characteristic time scale for string vibrations
    normalized by the material density.

    Parameters
    ----------
    string_params : StringParameters
        String parameters containing material properties and dimensions

    Returns
    -------
    float
        Normalized time constant $\tau/\rho$ where $\tau$ is the
        characteristic time scale and $\rho$ is the density

    Notes
    -----
    The time constant is computed as:

    $$\frac{\tau}{\rho} = \frac{EA}{2\rho L}$$

    where $E$ is Young's modulus, $A$ is cross-sectional area,
    $L$ is string length, and $\rho$ is density.
    """
    string_tau = (
        string_params.E * string_params.A / (string_params.length * 2)
    ) / string_params.density
    return string_tau


def rk4_step(
    u0: Float[Array, " N"],
    v0: Float[Array, " N"],
    dt: float,
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    excitation: Float[Array, " N"] | None = None,
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    """
    One step of RK4 for the second-order damped oscillator.
    Returns: (u1, v1)
    """
    n_modes = u0.shape[0]
    apply_nl = nl_fn if nl_fn is not None else lambda q: 0.0
    exc = excitation if excitation is not None else 0.0

    def f(x):
        u = x[:n_modes]
        v = x[n_modes:]
        return jnp.concatenate(
            [v, -gamma2_mu * v - omega_mu_squared * u - apply_nl(u) + exc]
        )

    x = jnp.concatenate([u0, v0])
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)

    x_next = x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    u1 = x_next[:n_modes]
    v1 = x_next[n_modes:]
    return u1, v1


def _excitation_intervals(xs, interpolation):
    """Polynomial coefficients in powers of the fraction of an output interval."""
    left, right = xs[:-1], xs[1:]
    if interpolation == "zoh" or len(xs) < 2:
        return (left,)
    delta = right - left
    if interpolation == "linear" or len(xs) == 2:
        return left, delta
    curvature = jnp.diff(delta, axis=0)
    if len(xs) == 3:
        quadratic = jnp.broadcast_to(curvature / 2, left.shape)
        return left, delta - quadratic, quadratic
    # Extend the first and last four-point polynomials to the boundary intervals.
    cubic = jnp.pad(jnp.diff(curvature, axis=0) / 6, ((1, 1), (0, 0)), mode="edge")
    quadratic = jnp.concatenate([curvature[:1] / 2 - 3 * cubic[:1], curvature / 2])
    return left, delta - quadratic - cubic, quadratic, cubic


def _linear_flow(damping, stiffness, dt, pieces, terms):
    """Exact modal flow and input weights for each piece of an output interval."""
    h = dt / pieces
    # Normalise time to one piece and use coordinates (q, h*v, h²*x, ...).
    k = stiffness * h**2
    generator = jnp.zeros((len(k), 2 + terms, 2 + terms), dtype=k.dtype)
    generator = generator.at[:, 0, 1].set(1)
    generator = generator.at[:, 1, 0].set(-k)
    generator = generator.at[:, 1, 1].set(-damping * h)
    if terms:
        generator = generator.at[:, 1, 2].set(1)
        for power in range(1, terms):
            generator = generator.at[:, power + 1, power + 2].set(power)
    flow = jax.vmap(jax.scipy.linalg.expm)(generator)
    a, b = flow[:, 0, 0], flow[:, 0, 1] * h
    c, d = -stiffness * b, flow[:, 1, 1]

    if terms:
        # Translate each monomial ((piece + local_time) / pieces)**power.
        piece = jnp.arange(pieces, dtype=k.dtype)
        weights = []
        for power in range(terms):
            response = sum(
                comb(power, j)
                * piece[:, None, None] ** (power - j)
                * flow[None, :, :2, 2 + j]
                for j in range(power + 1)
            )
            weights.append(response / pieces**power)

    def propagate(q, v, inputs, index):
        q, v = a * q + b * v, c * q + d * v
        if terms:
            for weight, value in zip(weights, inputs, strict=True):
                q = q + h**2 * weight[index, :, 0] * value
                v = v + h * weight[index, :, 1] * value
        return q, v

    return propagate


def _modal_response(gamma, stiffness, dt, mirror):
    """Evaluate the modal poles and impulse response at and near critical damping."""
    frequency_squared = stiffness - gamma**2
    z = dt**2 * frequency_squared
    small = jnp.abs(z) <= jnp.sqrt(jnp.finfo(z.dtype).eps)
    # Mask before sqrt so its singular derivative cannot enter the reverse pass.
    theta = dt * jnp.sqrt(jnp.where(small, 1, frequency_squared))
    theta = jnp.where(small, 0, theta)
    radius = jnp.exp(-gamma * dt)
    one_minus_cos = z * (0.5 - z / 24)
    cosine = jnp.where(small, 1 - one_minus_cos, jnp.cos(theta))
    sinc = jnp.where(small, 1 - z * (1 / 6 - z / 120), jnp.sinc(theta / jnp.pi))
    # Measure the pole angle from 0 or pi.
    sign = jnp.where(theta > jnp.pi / 2, -1, 1) if mirror else 1
    half_sine = jnp.sin(theta / 2)
    if mirror:
        half_sine = jnp.where(sign < 0, jnp.cos(theta / 2), half_sine)
    half_angle = radius * jnp.where(small, one_minus_cos, 2 * half_sine**2)
    return sign, radius, radius * cosine, dt * radius * sinc, half_angle


def _delta_coefficients(gamma2_mu, omega_mu_squared, dt, mirror):
    gamma = gamma2_mu / 2
    sign, _, real, b, half_angle = _modal_response(gamma, omega_mu_squared, dt, mirror)
    decay = jnp.expm1(-gamma * dt)
    loss = jnp.expm1(-gamma2_mu * dt)
    stiffness = decay**2 + 2 * half_angle
    offset = sign * (decay - half_angle) + gamma * b
    return sign, loss, stiffness, b, offset, real - gamma * b


def _fourth_order_delta(
    damping, stiffness, h, substeps, steps, q0, v0, force, intervals, half_step
):
    """Evolve delta = (a - sign) q + b v using the full-step linear flow."""
    oscillatory = stiffness > (damping / 2) ** 2
    safe_k = jnp.where(oscillatory, stiffness, (damping / 2) ** 2 + 1)
    sign, loss, curvature, b, offset, d = _delta_coefficients(damping, safe_k, h, True)
    singular = jnp.abs(b) <= h * jnp.sqrt(jnp.finfo(b.dtype).eps)
    safe_b = jnp.where(singular, 1, b)
    zeros = jnp.zeros_like(q0)

    def sample(state, inputs):
        def advance(i, state):
            q, v, delta, f = state
            start_kick = -(h / 6) * f
            outgoing = v + start_kick
            mid, mid_v = half_step(q, outgoing, inputs, 2 * i)
            shifted = mid - (h**2 / 24) * force(mid)
            mid_kick = -(2 * h / 3) * force(shifted)

            # Superpose the driven response and midpoint impulse on the free step.
            xq, xv = half_step(zeros, zeros, inputs, 2 * i)
            xq, xv = half_step(xq, xv + mid_kick, inputs, 2 * i + 1)
            delta = delta + b * start_kick
            free_q = sign * q + delta
            change = loss * delta - curvature * free_q
            free_delta = sign * (delta + change)

            # Non-oscillating modes retain the exact matrix exponential.
            direct_q, direct_v = half_step(mid, mid_v + mid_kick, inputs, 2 * i + 1)
            next_q = jnp.where(oscillatory, free_q + xq, direct_q)
            f = force(next_q)
            end_kick = -(h / 6) * f
            next_delta = free_delta + (offset * xq + b * (xv + end_kick))
            free_v = jnp.where(
                singular,
                d * outgoing - stiffness * b * q,
                (free_delta - offset * free_q) / safe_b,
            )
            next_v = jnp.where(oscillatory, free_v + xv, direct_v) + end_kick
            return next_q, next_v, next_delta, f

        state = jax.lax.fori_loop(0, substeps, advance, state, unroll=min(substeps, 8))
        return state, state[:2]

    initial = q0, v0, offset * q0 + b * v0, force(q0)
    final, (q, v) = jax.lax.scan(sample, initial, intervals, length=steps - 1)
    return final[:2], jnp.concatenate([q0[None], q]), jnp.concatenate([v0[None], v])


def _solve_split(
    damping,
    stiffness,
    dt,
    n_steps,
    nl_fn,
    u0,
    v0,
    xs,
    substeps,
    interpolation,
    *,
    fourth_order,
    mirrored_delta=False,
):
    if interpolation not in ("zoh", "linear", "cubic"):
        raise ValueError("interpolation must be 'zoh', 'linear' or 'cubic'")
    if xs is not None:
        if n_steps is None:
            n_steps = xs.shape[0]
        if xs.shape != (n_steps, len(stiffness)):
            raise ValueError("xs must have shape (n_steps, n_modes)")
    if n_steps is None or n_steps < 1 or substeps < 1:
        raise ValueError("n_steps and substeps must be positive")

    dtype = jnp.result_type(
        damping, stiffness, dt, 1.0, *(x for x in (u0, v0, xs) if x is not None)
    )
    zeros = jnp.zeros_like(stiffness, dtype=dtype)
    q0 = zeros if u0 is None else u0.astype(dtype)
    v0 = zeros if v0 is None else v0.astype(dtype)
    intervals = (
        () if xs is None else _excitation_intervals(xs.astype(dtype), interpolation)
    )
    pieces = 2 * substeps if fourth_order else substeps
    propagate = _linear_flow(
        damping, stiffness.astype(dtype), dt, pieces, len(intervals)
    )
    force = jnp.zeros_like if nl_fn is None else nl_fn
    h = dt / substeps
    if mirrored_delta:
        return _fourth_order_delta(
            damping,
            stiffness.astype(dtype),
            h,
            substeps,
            n_steps,
            q0,
            v0,
            force,
            intervals,
            propagate,
        )
    kick = h / 6 if fourth_order else h / 2

    def sample(state, inputs):
        def advance(i, state):
            q, v, f = state
            v = v - kick * f
            if fourth_order:
                q, v = propagate(q, v, inputs, 2 * i)
                shifted = q - (h**2 / 24) * force(q)
                v = v - (2 * h / 3) * force(shifted)
                q, v = propagate(q, v, inputs, 2 * i + 1)
            else:
                q, v = propagate(q, v, inputs, i)
            f = force(q)
            return q, v - kick * f, f

        state = jax.lax.fori_loop(0, substeps, advance, state, unroll=min(substeps, 8))
        return state, state[:2]

    initial = q0, v0, force(q0)
    final, (q, v) = jax.lax.scan(sample, initial, intervals, length=n_steps - 1)
    return final[:2], jnp.concatenate([q0[None], q]), jnp.concatenate([v0[None], v])


@partial(jax.jit, static_argnames=("n_steps", "nl_fn", "substeps", "interpolation"))
def solve_strang(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
    *,
    substeps: int = 1,
    interpolation: str = "cubic",
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    """Integrate damped modes with nonlinear restoring force nl_fn(q).

    Solves q'' + gamma2_mu * q' + omega_mu_squared * q + nl_fn(q) = x(t).
    Optional xs contains modal accelerations at the output times and sets
    n_steps when omitted. Each linear flow integrates the reconstructed input
    exactly. Choose "zoh" (left hold), "linear" or "cubic" (default, offline
    four-point interpolation with reduced degree for fewer than four samples).
    Each substep brackets the exact linear flow with two half velocity kicks.
    The n_steps outputs include the initial state and are spaced dt apart.
    Only the output grid is stored. Use float64 for long phase-sensitive runs.
    """
    return _solve_split(
        gamma2_mu,
        omega_mu_squared,
        dt,
        n_steps,
        nl_fn,
        u0,
        v0,
        xs,
        substeps,
        interpolation,
        fourth_order=False,
    )


@partial(
    jax.jit,
    static_argnames=("n_steps", "nl_fn", "substeps", "interpolation", "mirrored_delta"),
)
def solve_tf_fourth_order(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
    *,
    substeps: int = 1,
    interpolation: str = "cubic",
    mirrored_delta: bool = False,
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    """Fourth-order impulse invariant integration for damped modes.

    Solves q'' + gamma2_mu * q' + omega_mu_squared * q + nl_fn(q) = x(t).
    Optional xs contains modal accelerations at the output times and sets
    n_steps when omitted. Each linear flow integrates the reconstructed input
    exactly. Choose "zoh" (left hold), "linear" or "cubic" (default, offline
    four-point interpolation with reduced degree for fewer than four samples).
    The restoring force must be a smooth function of displacement alone.
    The shifted midpoint approximates the force gradient without a Jacobian.
    Set mirrored_delta=True to evolve oscillatory modes in full-step delta
    coordinates, mirrored above a quarter of the internal sampling rate.
    Other modes keep the matrix exponential. The default uses state space.

    Returns ((q_last, v_last), q, v) on a grid including the initial state.
    Each substep uses three new force evaluations after initialisation.
    Use float64 for phase-sensitive simulations.
    """
    return _solve_split(
        gamma2_mu,
        omega_mu_squared,
        dt,
        n_steps,
        nl_fn,
        u0,
        v0,
        xs,
        substeps,
        interpolation,
        fourth_order=True,
        mirrored_delta=mirrored_delta,
    )


@partial(
    jax.jit,
    static_argnames=(
        "n_steps",
        "nl_fn",
    ),
)
def solve_sv_one_step(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    r"""
    Solve using one-step "leapfrog" Verlet scheme with initial conditions
    and external forces.

    Implements the one-step Verlet scheme using an integer time grid
    where positions and velocities are at integer steps.
    See:
    - Hairer et al. (2003), "Geometric numerical integration illustrated by
      the Stoermer-Verlet method"
    - Zheleznov et al. (2025), "Learning Nonlinear Dynamics in Physical
      Modelling Synthesis using Neural Ordinary Differential Equations"

    Parameters
    ----------
    gamma2_mu : jax.numpy.ndarray
        Damping coefficients (2*gamma), shape (n_modes,)
    omega_mu_squared : jax.numpy.ndarray
        Squared natural frequencies, shape (n_modes,)
    u0 : jax.numpy.ndarray
        Initial displacement, shape (n_modes,)
    v0 : jax.numpy.ndarray
        Initial velocity, shape (n_modes,)
    xs: jax.numpy.ndarray
        External force, shape (T, n_modes)
    dt : float
        Time step size
    n_steps : int
        Number of time steps
    nl_fn : callable
        Nonlinear function

    Returns
    -------
    tuple
        Final state, time series of positions, and time series of velocities
    """
    n_modes = gamma2_mu.shape[0]

    # Set defaults for optional parameters
    u0 = u0 if u0 is not None else jnp.zeros(n_modes)
    v0 = v0 if v0 is not None else jnp.zeros(n_modes)

    # Determine number of steps
    if xs is not None:
        n_steps = n_steps if n_steps is not None else xs.shape[0]
        # Create scan inputs for the external force
        # we need the (f_n, f_{n+1}) pairs for the scheme
        # Pad xs with final value to ensure we process n_steps
        xs_padded = jnp.concatenate([xs, xs[-1:]], axis=0)
        scan_inputs = (xs_padded[:-1], xs_padded[1:])
    elif n_steps is None:
        raise ValueError("Either xs or n_steps must be provided")

    damping_factor = 1.0 + gamma2_mu * dt / 2.0

    apply_nl = nl_fn if nl_fn is not None else lambda q: 0.0

    def advance_state(
        state: tuple[Float[Array, " N"], Float[Array, " N"]],
        excitation,  # External force (array or None)
    ) -> tuple[
        tuple[Float[Array, " N"], Float[Array, " N"]],
        tuple[Float[Array, " N"], Float[Array, " N"]],
    ]:
        q, v = state
        if excitation is not None:
            f_curr, f_next = excitation
        else:
            f_curr, f_next = 0.0, 0.0

        # kick
        v_half_next = v + 0.5 * dt * (
            -gamma2_mu * v - omega_mu_squared * q - apply_nl(q) + f_curr
        )

        # drift
        q_next = q + dt * v_half_next

        # kick
        a = (-omega_mu_squared * q_next) - apply_nl(q_next) + f_next
        v_next = (v_half_next + 0.5 * dt * a) / damping_factor

        return (q_next, v_next), (q_next, v_next)

    if xs is not None:
        state, outputs = jax.lax.scan(
            advance_state,
            (u0, v0),
            scan_inputs,
            unroll=8,
        )
        final_positions, final_velocities = outputs
    else:
        assert n_steps is not None
        state, outputs = jax.lax.scan(
            advance_state,
            (u0, v0),
            None,
            length=n_steps - 1,
            unroll=8,
        )
        final_positions, final_velocities = outputs

    # Always concatenate initial state and slice to exactly n_steps
    full_positions = jnp.concatenate([u0[None], final_positions], axis=0)
    positions = full_positions[:n_steps]

    # For velocities, we need the initial velocity v0
    full_velocities = jnp.concatenate([v0[None], final_velocities], axis=0)
    velocities = full_velocities[:n_steps]

    return state, positions, velocities


@partial(
    jax.jit,
    static_argnames=(
        "n_steps",
        "nl_fn",
    ),
)
def solve_sv_one_step_staggered(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    r"""
    Solve using one-step "leapfrog" Verlet scheme with initial conditions
    and external forces.

    Implements the one-step Verlet scheme using staggered time grid
    where positions are at integer steps and velocities at half-steps.
    See "Geometric numerical integration illustrated by the Stoermer-Verlet method",
    Hairer et al. 2003

    Parameters
    ----------
    gamma2_mu : jax.numpy.ndarray
        Damping coefficients (2*gamma), shape (n_modes,)
    omega_mu_squared : jax.numpy.ndarray
        Squared natural frequencies, shape (n_modes,)
    u0 : jax.numpy.ndarray
        Initial displacement, shape (n_modes,)
    v0 : jax.numpy.ndarray
        Initial velocity, shape (n_modes,)
    xs: jax.numpy.ndarray
        External force, shape (T, n_modes)
    dt : float
        Time step size
    n_steps : int
        Number of time steps
    nl_fn : callable
        Nonlinear function

    Returns
    -------
    tuple
        Final state, time series of positions, and time series of velocities
    """
    n_modes = gamma2_mu.shape[0]

    # Set defaults for optional parameters
    u0 = u0 if u0 is not None else jnp.zeros(n_modes)
    v0 = v0 if v0 is not None else jnp.zeros(n_modes)

    # Determine number of steps
    if xs is not None:
        n_steps = n_steps if n_steps is not None else xs.shape[0]
    elif n_steps is None:
        raise ValueError("Either xs or n_steps must be provided")

    apply_nl = nl_fn if nl_fn is not None else lambda q: 0.0

    # Initial conditions for leapfrog scheme
    f0 = (xs[0] if xs is not None else 0.0) - omega_mu_squared * u0 - apply_nl(u0)
    a0 = -gamma2_mu * v0 + f0
    v_half_prev = v0 - 0.5 * dt * a0

    # Leapfrog coefficients
    damping_factor = 1.0 + gamma2_mu * dt / 2.0
    alpha = (1.0 - gamma2_mu * dt / 2.0) / damping_factor
    beta = dt / damping_factor

    def advance_state(
        state: tuple[Float[Array, " N"], Float[Array, " N"]],
        excitation,  # External force (array or None)
    ) -> tuple[
        tuple[Float[Array, " N"], Float[Array, " N"]],
        tuple[Float[Array, " N"], Float[Array, " N"]],
    ]:
        q, v_half = state

        # Force calculation: F = excitation - k*q - nl(q)
        f = (
            (excitation if excitation is not None else 0.0)
            - omega_mu_squared * q
            - apply_nl(q)
        )

        # Leapfrog update
        v_half_next = alpha * v_half + beta * f
        q_next = q + dt * v_half_next

        # Average the adjacent half-step velocities to obtain v_n.
        v_next = (v_half + v_half_next) / 2.0

        return (q_next, v_half_next), (q_next, v_next)

    if xs is not None:
        state, outputs = jax.lax.scan(
            advance_state,
            (u0, v_half_prev),
            xs,
            unroll=8,
        )
        final_positions, final_velocities = outputs
    else:
        assert n_steps is not None
        state, outputs = jax.lax.scan(
            advance_state,
            (u0, v_half_prev),
            None,
            length=n_steps,
            unroll=8,
        )
        final_positions, final_velocities = outputs

    # Always concatenate initial state and slice to exactly n_steps
    full_positions = jnp.concatenate(
        [u0[None], final_positions[:-1]],
        axis=0,
    )
    positions = full_positions[:n_steps]

    # The initial velocity is calculated in the loop
    velocities = final_velocities[:n_steps]

    return state, positions, velocities


@partial(
    jax.jit,
    static_argnames=(
        "n_steps",
        "nl_fn",
    ),
)
def solve_sv_two_step(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    r"""
    Solve using two-step Störmer-Verlet scheme with same interface as solve_sv_leapfrog.

    Implements the two-step Verlet scheme that can handle both initial conditions
    and external excitations. Combines the functionality of solve_sv_excitation
    and solve_sv_ic.

    Parameters
    ----------
    gamma2_mu : jax.numpy.ndarray
        Damping coefficients (2*gamma), shape (n_modes,)
    omega_mu_squared : jax.numpy.ndarray
        Squared natural frequencies, shape (n_modes,)
    dt : float
        Time step size
    n_steps : int | None
        Number of time steps (optional if xs is provided)
    nl_fn : callable | None
        Nonlinear function (optional, defaults to zero)
    u0 : jax.numpy.ndarray | None
        Initial displacement, shape (n_modes,) (optional, defaults to zeros)
    v0 : jax.numpy.ndarray | None
        Initial velocity, shape (n_modes,) (optional, defaults to zeros)
    xs : jax.numpy.ndarray | None
        External excitation, shape (T, n_modes) (optional)

    Returns
    -------
    tuple
        Final state, time series of positions, and time series of velocities
    """
    n_modes = gamma2_mu.shape[0]

    # Set defaults for optional parameters
    u0 = u0 if u0 is not None else jnp.zeros(n_modes)
    v0 = v0 if v0 is not None else jnp.zeros(n_modes)
    apply_nl = nl_fn if nl_fn is not None else lambda q: jnp.zeros_like(q)

    # Determine number of steps
    if xs is not None:
        n_steps = n_steps if n_steps is not None else xs.shape[0]
    elif n_steps is None:
        raise ValueError("Either xs or n_steps must be provided")

    # Discretisation using Stoermer-Verlet method
    gamma_mu = gamma2_mu * 0.5
    b1 = dt**2 / (1.0 + gamma_mu * dt)
    a1 = (2.0 - dt**2 * omega_mu_squared) / (1.0 + gamma_mu * dt)
    a2 = (gamma_mu * dt - 1.0) / (1.0 + gamma_mu * dt)

    # q0 is at t=0 and q1 includes the first excitation.
    q0 = u0
    first_excitation = xs[0] if xs is not None else None

    # Compute q1 using RK4 with nonlinearity and excitation
    q1, v1 = rk4_step(
        u0,
        v0,
        dt,
        gamma2_mu,
        omega_mu_squared,
        nl_fn=nl_fn,
        excitation=first_excitation,
    )

    def advance_state(
        state: tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, " N"]],
        x: Float[Array, " N"] | None,
    ) -> tuple[
        tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, " N"]],
        tuple[Float[Array, " N"], Float[Array, " N"]],
    ]:
        q_prev, q, v = state
        nl = apply_nl(q)
        excitation = x if x is not None else jnp.zeros(n_modes)
        q_next = a1 * q + a2 * q_prev - b1 * nl + excitation
        # Compute velocity as (q_next - q_prev) / (2 * dt)
        v_next = (q_next - q_prev) / (2.0 * dt)
        return (q, q_next, v_next), (q_next, v_next)

    if xs is not None:
        # Step zero already includes the first excitation.
        remaining_xs = xs[1:] * b1
        state, outputs = jax.lax.scan(
            advance_state,
            (q0, q1, v1),
            remaining_xs,
            unroll=8,
        )
        # Extract positions and velocities from outputs
        final_positions, final_velocities = outputs
        # Concatenate initial state + all computed states (including q1 and final)
        full_positions = jnp.concatenate(
            [q0[None], q1[None], final_positions[:-1]],
            axis=0,
        )
        full_velocities = jnp.concatenate([v0[None], final_velocities], axis=0)
    else:
        # No external excitation - use None as input
        state, outputs = jax.lax.scan(
            advance_state,
            (q0, q1, v1),
            None,
            length=n_steps - 1,
            unroll=8,
        )
        # Extract positions and velocities from outputs
        final_positions, final_velocities = outputs
        # Concatenate initial states with computed trajectory
        full_positions = jnp.concatenate(
            [q0[None], q1[None], final_positions[:-1]],
            axis=0,
        )
        full_velocities = jnp.concatenate(
            [v0[None], final_velocities],
            axis=0,
        )

    # Ensure output matches requested n_steps, but don't truncate if we have excitation
    if xs is not None:
        # For excitation case, return full result to match solve_sv_excitation behavior
        final_positions_output = full_positions
        final_velocities_output = full_velocities
    else:
        # For n_steps case, truncate to exactly n_steps
        final_positions_output = full_positions[:n_steps]
        final_velocities_output = full_velocities[:n_steps]

    return state, final_positions_output, final_velocities_output


@partial(
    jax.jit,
    static_argnames=(
        "n_steps",
        "nl_fn",
    ),
)
def solve_tf(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    """Impulse-invariant recurrence with velocity at the same times as q.

    Start with a half impulse from xs[0] - nl_fn(q0), then propagate the
    damped linear system exactly. Subsequent samples use the same impulse
    convention. For underdamped modes the two adjacent displacements
    determine the velocity between the two half impulses. Near a zero of the
    impulse response this inversion is ill-conditioned, so propagate the
    velocity directly instead. The returned state is (q_last, q_next, v_last).
    """
    if n_steps is None:
        if xs is None:
            raise ValueError("Either xs or n_steps must be provided")
        n_steps = xs.shape[0]
    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    zeros = jnp.zeros_like(omega_mu_squared)
    q0 = zeros if u0 is None else u0
    v0 = zeros if v0 is None else v0
    force = jnp.zeros_like if nl_fn is None else nl_fn
    x0 = zeros if xs is None else xs[0]
    outgoing0 = v0 + (dt / 2) * (x0 - force(q0))

    gamma = gamma2_mu / 2
    _, radius, real, b, _ = _modal_response(gamma, omega_mu_squared, dt, False)
    b1 = dt * b
    a1, a2 = 2 * real, -(radius**2)
    q1 = (real + gamma * b) * q0 + b * outgoing0

    def advance(state, x):
        q_prev, q = state
        nl = force(q)
        excitation = zeros if x is None else x
        q_next = a1 * q + a2 * q_prev - b1 * nl + b1 * excitation
        return (q, q_next), (q_next, excitation - nl)

    inputs = None if xs is None else xs[1:]
    (last, ahead), (future, acceleration) = jax.lax.scan(
        advance, (q0, q1), inputs, length=n_steps - 1, unroll=8
    )
    q = jnp.concatenate([q0[None], q1[None], future])

    # q[n+1] - r² q[n-1] = 2 b (v[n] + gamma q[n]).
    singular = jnp.abs(b) <= dt * jnp.sqrt(jnp.finfo(b.dtype).eps)
    safe_b = jnp.where(singular, 1, b)
    recovered = (q[2:] + a2 * q[:-2]) / (2 * safe_b) - gamma * q[1:-1]

    def resolve_singular_modes():
        c, d = -omega_mu_squared * b, real - gamma * b

        def propagate(outgoing, inputs):
            position, kick = inputs
            incoming = c * position + d * outgoing
            return incoming + kick, incoming + kick / 2

        _, propagated = jax.lax.scan(propagate, outgoing0, (q[:-2], dt * acceleration))
        return jnp.where(singular, propagated, recovered)

    v = jax.lax.cond(jnp.any(singular), resolve_singular_modes, lambda: recovered)
    velocities = jnp.concatenate([v0[None], v])
    return (last, ahead, velocities[-1]), q[:-1], velocities


@partial(jax.jit, static_argnames=("n_steps", "nl_fn", "mirror"))
def solve_tf_delta(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    dt: float,
    n_steps: int | None = None,
    nl_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    u0: Float[Array, " N"] | None = None,
    v0: Float[Array, " N"] | None = None,
    xs: Float[Array, "T N"] | None = None,
    *,
    mirror: bool = False,
) -> tuple[
    tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, " N"]],
    Float[Array, "T N"],
    Float[Array, "T N"],
]:
    """Impulse-invariant solver in displacement and increment coordinates.

    Uses solve_tf's excitation, initial half impulse and (q_last, q_next,
    v_last) return convention. Evaluate the small change in position directly
    so a low-frequency pole does not round to a double pole at one.
    With mirror=True use delta = q_next + q above a quarter of the sample
    rate to preserve resolution near Nyquist. Supports underdamped modes
    and the zero-frequency limit.
    """
    if n_steps is None:
        if xs is None:
            raise ValueError("Either xs or n_steps must be provided")
        n_steps = xs.shape[0]
    if n_steps < 1:
        raise ValueError("n_steps must be positive")

    zeros = jnp.zeros_like(omega_mu_squared)
    q0 = zeros if u0 is None else u0
    v0 = zeros if v0 is None else v0
    force = jnp.zeros_like if nl_fn is None else nl_fn
    x0 = zeros if xs is None else xs[0]
    outgoing0 = v0 + (dt / 2) * (x0 - force(q0))

    sign, loss, stiffness, b, offset, d = _delta_coefficients(
        gamma2_mu, omega_mu_squared, dt, mirror
    )
    delta0 = offset * q0 + b * outgoing0
    singular = jnp.abs(b) <= dt * jnp.sqrt(jnp.finfo(b.dtype).eps)
    safe_b = jnp.where(singular, 1, b)
    c = -omega_mu_squared * b

    def advance(state, x):
        q, delta, outgoing = state
        q_next = sign * q + delta
        kick = dt * ((zeros if x is None else x) - force(q_next))
        change = loss * delta - stiffness * q_next + sign * b * kick
        delta_next = sign * (delta + change)
        incoming = c * q + d * outgoing
        recovered = (delta_next - offset * q_next) / safe_b - kick / 2
        v = jnp.where(singular, incoming + kick / 2, recovered)
        return (q_next, delta_next, incoming + kick), (q_next, v)

    inputs = None if xs is None else xs[1:]
    (last, delta, _), (q, v) = jax.lax.scan(
        advance, (q0, delta0, outgoing0), inputs, length=n_steps - 1, unroll=8
    )
    positions = jnp.concatenate([q0[None], q])
    velocities = jnp.concatenate([v0[None], v])
    return (last, sign * last + delta, velocities[-1]), positions, velocities


def _iit_force_pair(coupling):
    if coupling.ndim == 1:

        def force(q):
            return coupling * q * (coupling @ (q * q))

        def tangent(q, dq):
            z = coupling * q
            return (z @ q) * coupling * dq + 2 * z * (z @ dq)
    else:
        force = make_vk_nl_fn(coupling)

        def tangent(q, dq):
            z = coupling @ q
            return (z @ q) @ (coupling @ dq) + 2 * (z @ dq) @ z

    return force, tangent


def solve_iit(
    damping,
    stiffness,
    dt,
    n_steps,
    coupling,
    u0,
    v0=None,
    *,
    strength=1.0,
    order=2,
    differentiation="adjoint",
    sample_loss=None,
    observations=None,
):
    """Free underdamped release with fixed string weights or symmetric plate H.

    Return (positions, velocities), including sample zero. Differentiate damping,
    stiffness, strength and initial conditions. Hold dt and coupling fixed.
    Use jax.grad with 'adjoint' or jax.jacfwd with 'forward'. 'autodiff' uses
    ordinary JAX differentiation of the same steps. For a streaming forward
    loss, pass sample_loss(q, v, observation) and n_steps-1 observations.
    The scalar sum excludes sample zero, as in the tracking benchmarks.
    """
    if n_steps < 1 or order not in (2, 4):
        raise ValueError("Expected positive n_steps and order 2 or 4")
    if differentiation not in ("autodiff", "adjoint", "forward"):
        raise ValueError("Unknown differentiation method")
    if coupling.shape != u0.shape and not (
        coupling.ndim == 3 and coupling.shape[1:] == (u0.size, u0.size)
    ):
        raise ValueError("Expected string weights or a stack of square plate matrices")
    if (observations is None) != (sample_loss is None):
        raise ValueError("Supply both observations and sample_loss")
    if observations is not None and len(observations) != n_steps - 1:
        raise ValueError("Expected one observation per step after sample zero")
    dt, coupling = jax.lax.stop_gradient((dt, coupling))
    force, _ = _iit_force_pair(coupling)
    v0 = jnp.zeros_like(u0) if v0 is None else v0
    strength = jnp.asarray(strength, dtype=u0.dtype)
    sign, loss, curvature, b, offset, d = _delta_coefficients(
        damping, stiffness, dt, True
    )
    singular = jnp.abs(b) <= dt * jnp.sqrt(jnp.finfo(b.dtype).eps)
    params = (loss, curvature, b, offset, -stiffness * b, d, strength)
    f = strength * force(u0)
    if order == 2:
        outgoing = v0 - (dt / 2) * f
        initial = (u0, offset * u0 + b * outgoing, outgoing)
        factory = _iit._second
        unroll = 8
    else:
        half = _linear_flow(damping, stiffness, dt, 2, 0)
        ones, zeros = jnp.ones_like(u0), jnp.zeros_like(u0)
        a_half, _ = half(ones, zeros, (), 0)
        b_half, d_half = half(zeros, ones, (), 0)
        params += (a_half, b_half, d_half)
        initial = (u0, v0, offset * u0 + b * v0, f)
        factory = _iit._fourth
        unroll = 1

    fixed = (dt, sign, singular, coupling)

    def build(h, mirror, mask, weights):
        return factory(h, mirror, mask, *_iit_force_pair(weights))

    @jax.custom_jvp
    def analytical(state, coefficients, constants):
        return build(*constants)(state, coefficients)[0]

    @analytical.defjvp
    def forward(primals, tangents):
        state, coefficients, constants = primals
        primal, push = build(*constants)(state, coefficients)
        return primal, push(*tangents[:2])

    linearise = build(*fixed)

    def step(state, coefficients):
        if differentiation == "forward":
            return analytical(state, coefficients, fixed)
        return linearise(state, coefficients)[0]

    if differentiation == "forward" and sample_loss is not None:

        def stream(carry, observation):
            state, total = carry
            state, (q, v) = step(state, params)
            return (state, total + sample_loss(q, v, observation)), None

        return jax.lax.scan(
            stream, (initial, jnp.zeros((), u0.dtype)), observations, unroll=unroll
        )[0][1]

    if differentiation == "adjoint":
        q, v = _iit._adjoint_scan(linearise, initial, params, n_steps - 1, unroll)
    else:
        _, (q, v) = jax.lax.scan(
            lambda s, _: step(s, params), initial, None, n_steps - 1, unroll=unroll
        )
    if sample_loss is not None:
        return jnp.sum(jax.vmap(sample_loss)(q, v, observations))
    return jnp.concatenate((u0[None], q)), jnp.concatenate((v0[None], v))


def solve_sinusoidal(
    gamma2_mu: Float[Array, " N"],
    omega_mu_squared: Float[Array, " N"],
    u0: Float[Array, " N"],
    v0: Float[Array, " N"],
    n_steps: int,
    dt: float,
) -> Float[Array, "T N"]:
    """
    Solve the system of ODEs using complex exponentials

    Parameters
    ----------
    gamma2_mu : jnp.ndarray
        Damping coefficients
    omega_mu_squared : jnp.ndarray
        Squared frequencies
    ic : jnp.ndarray
        Initial conditions
    n_steps : int
        Number of steps
    dt : float
        Time step

    Returns
    -------
    jnp.ndarray
        Modal solution
    """
    gamma_mu = gamma2_mu * 0.5
    omega_damped = jnp.sqrt(omega_mu_squared - gamma_mu**2)
    s_mu = -gamma_mu + 1j * omega_damped
    z_mu = jnp.exp(s_mu * dt)
    C = u0 - ((v0 + gamma_mu * u0) / omega_damped) * 1j

    sol = C * z_mu ** jnp.arange(n_steps)[:, None]
    return jnp.real(sol)
