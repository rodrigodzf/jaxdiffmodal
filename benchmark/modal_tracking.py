"""Shared runtime and DOP853 comparison for the modal tracking benchmarks."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmark import iit_training as training
from jaxdiffmodal.ftm import damping_term, stiffness_term, StringParameters


def measure_tracking(forward, folder, string, frames, dtype, repeats=7, **labels):
    def loss(scales, d, k, h, q0, target):
        q, v = forward(scales, d, k, h, q0)
        error = jnp.stack((q[1:], v[1:]), axis=1) - target
        return 0.5 * jnp.sum(
            jnp.sum(error**2, axis=(0, 2)) / jnp.sum(target**2, axis=(0, 2))
        )

    def measure(fn, args):
        compiled = jax.jit(fn).lower(*args).compile()
        mem = compiled.memory_analysis()
        mib = (
            mem.argument_size_in_bytes
            + mem.output_size_in_bytes
            + mem.temp_size_in_bytes
            - mem.alias_size_in_bytes
        ) / 2**20
        times = []
        for _ in range(repeats + 2):
            start = perf_counter()
            jax.block_until_ready(compiled(*args))
            times.append((perf_counter() - start) * 1000)
        return compiled, np.median(times[2:]), mib

    def inputs(index):
        scales, d, k, h, q, t = training.arguments(folder, frames, index, dtype)
        return scales, d, k, jnp.diag(h[0]) if string else h, q, t

    sample = inputs(0 if string else 3)
    f, ft, fm = measure(forward, sample[:-1])
    g, gt, gm = measure(jax.value_and_grad(loss), sample)

    for i in range(1 if string else 12):
        args = inputs(i)
        q, v = f(*args[:-1])
        grad = np.asarray(g(*args)[1], float)
        with np.load(folder / f"ref{i}.npz") as data:
            ref = data["gradients"][training.WINDOWS.index(frames)]
            exact = data["target"][: frames - 1] / 0.9

        def error(a, b):
            return 100 * np.linalg.norm(a - b) / np.linalg.norm(b)

        yield dict(
            model="string" if string else "plate",
            **labels,
            bits=np.dtype(dtype).itemsize * 8,
            frames=frames,
            release=i,
            gradient_pct=error(grad, ref),
            cosine=grad @ ref / np.linalg.norm(grad) / np.linalg.norm(ref),
            displacement_pct=error(np.asarray(q[:-1]), exact[:, 0]),
            velocity_pct=error(np.asarray(v[:-1]), exact[:, 1]),
            forward_ms=ft,
            forward_mib=fm,
            loss_grad_ms=gt,
            loss_grad_mib=gm,
        )


def string_reference(folder):
    folder.mkdir(parents=True, exist_ok=True)
    p = StringParameters()
    lam = (np.pi * np.arange(1, 11) / p.length) ** 2
    basis = np.sin(np.pi * np.linspace(0, 1, 1001)[:, None] * np.arange(1, 11))
    bell = np.exp(-0.5 * ((np.linspace(0, 1, 1001) - 0.31) * p.length / 0.02) ** 2)
    q = bell @ basis
    q *= 0.001 * p.length / 2 / np.max(abs(basis @ q))
    h = np.zeros((10, 10, 10))
    h[0] = np.diag(lam * np.sqrt(p.E / (p.rho * p.length**2)))
    np.savez(
        folder / "system.npz",
        k=stiffness_term(p, lam),
        d=damping_term(p, lam),
        h=h,
        releases=[q],
    )
    training.save_reference((folder, 0))


def run_tracking(description, benchmark, variants):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "folder", type=Path, help="IIT training cache or separate string cache"
    )
    parser.add_argument("--string", action="store_true")
    parser.add_argument("--double", action="store_true")
    parser.add_argument(
        "--frames", type=int, choices=training.WINDOWS, default=training.FRAMES
    )
    args = parser.parse_args()
    if args.string and not (args.folder / "system.npz").exists():
        string_reference(args.folder)
    with np.load(args.folder / "system.npz") as data:
        if len(data["releases"]) != (1 if args.string else 12):
            parser.error("reference cache does not match the selected model")
    writer = None
    with jax.enable_x64(args.double):
        dtype = jnp.float64 if args.double else jnp.float32
        for variant in variants:
            for row in benchmark(
                args.folder, args.string, frames=args.frames, dtype=dtype, **variant
            ):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
