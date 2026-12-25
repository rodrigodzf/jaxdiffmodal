"""Run the string and plate tracking comparisons on a GPU."""

import argparse
import csv
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from benchmark import iit_training as training, kc_dispersion, verlet_tracking
from benchmark.modal_tracking import measure_tracking
from jaxdiffmodal import time_integrators as ti
from jaxdiffmodal.ftm import string_eigenvalues, StringParameters


SOLVERS = {
    "IIT2": partial(ti.solve_tf_delta, mirror=True),
    "IIT4": partial(ti.solve_tf_fourth_order, mirrored_delta=True),
    "Verlet": ti.solve_sv_one_step,
    "Staggered": ti.solve_sv_one_step_staggered,
    "Two-step": ti.solve_sv_two_step,
    "Strang": ti.solve_strang,
    "KC-control": False,
    "KC-corrected": True,
    "KC-custom": "custom",
    "KC-auto": "autodiff",
}


def run(folder, string, frames, name):
    method = SOLVERS[name]
    if isinstance(method, bool):
        yield from kc_dispersion.benchmark(folder, string, method, frames, jnp.float32)
    elif isinstance(method, str):
        if not string:
            raise ValueError("The public KC solver only supports strings")
        p = StringParameters()
        lam = string_eigenvalues(training.MODES, p.length)

        def forward(scales, d, k, h, q):
            damping, stiffness, nonlinear, amplitude = jnp.exp(scales)
            params = replace(
                p,
                d1=p.d1 * damping,
                d3=p.d3 * damping,
                Ts0=p.Ts0 * stiffness,
                E=p.E * nonlinear,
                I=p.I * stiffness / nonlinear,
            )
            return ti.solve_kc(
                params, lam, 1 / training.RATE, frames, q * amplitude, adjoint=method
            )[1:]

        yield from measure_tracking(forward, folder, string, frames, jnp.float32)
    else:

        def solver(*args, **kwargs):
            return method(*args, **kwargs)

        yield from verlet_tracking.benchmark(
            folder, string, frames, jnp.float32, solver
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--string", action="store_true")
    parser.add_argument(
        "--cpu", action="store_true", help="Run a matched CPU comparison"
    )
    parser.add_argument("--methods", nargs="+", choices=SOLVERS, required=True)
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        choices=training.WINDOWS,
        default=[training.FRAMES],
    )
    args = parser.parse_args()
    expected = "cpu" if args.cpu else "gpu"
    if jax.default_backend() != expected:
        raise RuntimeError(f"Expected {expected}, found {jax.default_backend()}")
    print(jax.devices(), jax.__version__, file=sys.stderr)
    writer = None
    with jax.enable_x64(False), jax.default_matmul_precision("highest"):
        for frames in args.frames:
            for name in args.methods:
                print(name, frames, file=sys.stderr, flush=True)
                for row in run(args.folder, args.string, frames, name):
                    row.pop("corrected", None)
                    row["solver"] = name
                    row["device"] = jax.devices()[0].device_kind
                    row["jax"] = jax.__version__
                    if writer is None:
                        writer = csv.DictWriter(
                            sys.stdout, fieldnames=row, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()
                jax.clear_caches()


if __name__ == "__main__":
    main()
