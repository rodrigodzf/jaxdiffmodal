"""Compare the three Störmer–Verlet implementations on the IIT tracking task."""

import jax.numpy as jnp

from benchmark import iit_training as training
from benchmark.modal_tracking import measure_tracking, run_tracking
from jaxdiffmodal.time_integrators import (
    make_vk_nl_fn,
    solve_sv_one_step,
    solve_sv_one_step_staggered,
    solve_sv_two_step,
)


def benchmark(folder, string, frames, dtype, solver):
    def forward(scales, d, k, h, q0):
        damping, stiffness, nonlinear, amplitude = jnp.exp(scales)
        if string:

            def force(q):
                return nonlinear * h * q * (h @ (q * q))
        else:
            plate_force = make_vk_nl_fn(h)

            def force(q):
                return nonlinear * plate_force(q)

        return solver(
            d * damping,
            k * stiffness,
            1 / training.RATE,
            frames,
            nl_fn=force,
            u0=q0 * amplitude,
        )[1:]

    yield from measure_tracking(
        forward, folder, string, frames, dtype, solver=solver.__name__
    )


if __name__ == "__main__":
    solvers = (solve_sv_one_step, solve_sv_one_step_staggered, solve_sv_two_step)
    run_tracking(__doc__, benchmark, [{"solver": solver} for solver in solvers])
