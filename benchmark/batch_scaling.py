"""Measure independent four-second tracking problems with one JAX vmap."""

import argparse
import csv
import gc
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmark import iit_training as training
from benchmark.gpu_tracking import SOLVERS
from benchmark.kc_dispersion import simulate
from jaxdiffmodal.ftm import string_eigenvalues, StringParameters
from jaxdiffmodal.time_integrators import make_vk_nl_fn, solve_kc


BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)


def functions(name, string, frames):
    solver = SOLVERS[name]
    dt = 1 / training.RATE
    p = StringParameters()
    lam = string_eigenvalues(training.MODES, p.length)

    def forward(scales, d, k, h, q):
        if isinstance(solver, bool):
            return simulate(scales, d, k, h, q, frames, solver)
        damping, stiffness, nonlinear, amplitude = jnp.exp(scales)
        if isinstance(solver, str):
            if not string:
                raise ValueError("Public KC only supports the string")
            params = replace(
                p,
                d1=p.d1 * damping,
                d3=p.d3 * damping,
                Ts0=p.Ts0 * stiffness,
                E=p.E * nonlinear,
                I=p.I * stiffness / nonlinear,
            )
            return solve_kc(params, lam, dt, frames, q * amplitude, adjoint=solver)[1:]

        def force(u):
            if string:
                return nonlinear * h * u * (h @ (u * u))
            return nonlinear * make_vk_nl_fn(h)(u)

        return solver(
            d * damping, k * stiffness, dt, frames, nl_fn=force, u0=q * amplitude
        )[1:]

    def loss(scales, d, k, h, q, target):
        pos, vel = forward(scales, d, k, h, q)
        error = jnp.stack((pos[1:], vel[1:]), axis=1) - target
        return 0.5 * jnp.sum(
            jnp.sum(error**2, axis=(0, 2)) / jnp.sum(target**2, axis=(0, 2))
        )

    axes = (0, None, None, None, None)
    return jax.vmap(forward, in_axes=axes), jax.vmap(
        jax.value_and_grad(loss), in_axes=(*axes, None)
    )


def measure(fn, args, repeats, training_step):
    compiled = jax.jit(fn).lower(*args).compile()
    mem = compiled.memory_analysis()
    mib = (
        mem.argument_size_in_bytes
        + mem.output_size_in_bytes
        + mem.temp_size_in_bytes
        - mem.alias_size_in_bytes
    ) / 2**20
    print(
        "compiled",
        args[0].shape,
        training_step,
        round(mib, 1),
        file=sys.stderr,
        flush=True,
    )
    times = []
    for i in range(repeats + 1):
        start = perf_counter()
        result = jax.block_until_ready(compiled(*args))
        times.append(1000 * (perf_counter() - start))
        if i == 0:
            checks = (
                [np.asarray(x) for x in result]
                if training_step
                else [np.asarray(x[:, -1]) for x in result]
            )
            if not all(np.isfinite(x).all() for x in checks):
                raise ValueError("Non-finite training output or final state")
            first = checks[0][0] if training_step else 0
            gradient = np.linalg.norm(checks[1][0]) if training_step else 0
        del result
    return np.median(times[1:]), mib, first, gradient


def run(args):
    string = args.model == "string"
    _, d, k, h, q, target = training.arguments(
        args.folder, args.frames, 0 if string else 3, jnp.float32
    )
    if string:
        h = jnp.diag(h[0])
    for name in args.methods:
        forward, train = functions(name, string, args.frames)
        for batch in args.batch:
            print(name, batch, file=sys.stderr, flush=True)
            scales = np.zeros((batch, 4), np.float32)
            scales[:, 3] = np.log(1 - 0.5 * np.arange(batch) / 128)
            inputs = jnp.asarray(scales), d, k, h, q
            ft, fm, _, _ = measure(forward, inputs, args.repeats, False)
            gt, gm, loss, grad = measure(train, (*inputs, target), args.repeats, True)
            yield dict(
                model=args.model,
                solver=name,
                backend=jax.default_backend(),
                device=jax.devices()[0].device_kind,
                jax=jax.__version__,
                frames=args.frames,
                batch=batch,
                repeats=args.repeats,
                forward_ms=ft,
                forward_mib=fm,
                loss_grad_ms=gt,
                loss_grad_mib=gm,
                forward_per_s=1000 * batch / ft,
                loss_grad_per_s=1000 * batch / gt,
                first_loss=loss,
                first_grad_norm=grad,
            )
            jax.clear_caches()
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["string", "plate"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--methods", nargs="+", choices=SOLVERS, required=True)
    parser.add_argument(
        "--batch", type=int, nargs="+", default=BATCHES, choices=BATCHES
    )
    parser.add_argument(
        "--frames", type=int, default=training.FRAMES, choices=training.WINDOWS
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backend", choices=["cpu", "gpu"], required=True)
    args = parser.parse_args()
    if jax.default_backend() != args.backend:
        raise RuntimeError(f"Expected {args.backend}, got {jax.default_backend()}")
    writer = None
    with jax.enable_x64(False), jax.default_matmul_precision("highest"):
        for row in run(args):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
