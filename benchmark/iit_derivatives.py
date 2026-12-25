"""Compare four-parameter derivatives of ten-mode free releases."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmark.iit_training import arguments, FRAMES, RATE
from jaxdiffmodal.time_integrators import solve_iit


def evaluator(order, method, frames):
    def evaluate(scales, d, k, coupling, q, target):
        weights = 0.5 / jnp.sum(target**2, axis=(0, 2))

        def sample_loss(x, v, obs):
            return jnp.sum(weights * jnp.sum((jnp.stack((x, v)) - obs) ** 2, axis=1))

        def loss(theta):
            damping, stiffness, strength, amplitude = jnp.exp(theta)
            return solve_iit(
                damping * d,
                stiffness * k,
                1 / RATE,
                frames,
                coupling,
                amplitude * q,
                strength=strength,
                order=order,
                differentiation=method,
                sample_loss=sample_loss,
                observations=target,
            )

        if method == "forward":

            def with_value(theta):
                value = loss(theta)
                return value, value

            grad, value = jax.jacfwd(with_value, has_aux=True)(scales)
            return value, grad
        return jax.value_and_grad(loss)(scales)

    return jax.jit(jax.vmap(evaluate, in_axes=(0, None, None, None, None, None)))


def run(args):
    for model in ("string", "plate"):
        _, d, k, h, q, target = arguments(
            args.folder / model, args.frames, 0 if model == "string" else 3, jnp.float32
        )
        if model == "string":
            h = jnp.diag(h[0])
        for batch in args.batch:
            scales = np.zeros((batch, 4), np.float32)
            scales[:, 3] = np.log(1 - 0.5 * np.arange(batch) / 128)
            inputs = (jnp.asarray(scales), d, k, h, q, target)
            for order in (2, 4):
                for method in ("autodiff", "adjoint", "forward"):
                    print(model, batch, order, method, file=sys.stderr, flush=True)
                    compiled = (
                        evaluator(order, method, args.frames).lower(*inputs).compile()
                    )
                    mem = compiled.memory_analysis()
                    mib = (
                        mem.argument_size_in_bytes
                        + mem.output_size_in_bytes
                        + mem.temp_size_in_bytes
                        - mem.alias_size_in_bytes
                    ) / 2**20
                    value, grad = map(np.asarray, compiled(*inputs))
                    if not (np.isfinite(value).all() and np.isfinite(grad).all()):
                        raise ValueError("Non-finite result")
                    if method == "autodiff":
                        baseline, reference = value, grad
                    times = []
                    for _ in range(args.repeats):
                        start = perf_counter()
                        jax.block_until_ready(compiled(*inputs))
                        times.append((perf_counter() - start) * 1000)
                    ms = np.median(times)
                    yield dict(
                        backend=jax.default_backend(),
                        device=jax.devices()[0].device_kind,
                        jax=jax.__version__,
                        model=model,
                        order=order,
                        batch=batch,
                        frames=args.frames,
                        repeats=args.repeats,
                        method=method,
                        ms=ms,
                        releases_per_s=1000 * batch / ms,
                        mib=mib,
                        max_relative_loss=np.max(abs(value - baseline) / abs(baseline)),
                        max_relative_gradient=np.max(
                            np.linalg.norm(grad - reference, axis=1)
                            / np.linalg.norm(reference, axis=1)
                        ),
                        loss=value[0],
                        **dict(
                            zip(
                                ("damping", "stiffness", "strength", "amplitude"),
                                grad[0],
                            )
                        ),
                    )
                    del compiled
                    jax.clear_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--backend", required=True, choices=["cpu", "gpu"])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--repeats", type=int, default=3)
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
