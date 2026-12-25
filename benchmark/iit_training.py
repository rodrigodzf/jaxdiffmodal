"""Benchmark mirrored IIT training on the ten-mode plate. See IIT_TRAINING.md."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from benchmark.strang_plate import FRAMES, MODES, PEAKS, RATE, system
from jaxdiffmodal.time_integrators import (
    make_vk_nl_fn,
    solve_tf_delta,
    solve_tf_fourth_order,
)


WINDOWS = (256, 4096, 16000, FRAMES)
PARAMETERS = ("damping", "stiffness", "nonlinearity", "amplitude")


def tangent_reference(folder, index, rtol=2e-11):
    with np.load(folder / "system.npz") as data:
        d, k, h = (data[key] for key in ("d", "k", "h"))
        q0 = data["releases"][index]
    # The last four rows differentiate the physical state by log scale.
    initial = np.zeros((5, 2, MODES))
    initial[[0, 4], 0] = q0

    def rhs(_, state):
        q, v = state.reshape(initial.shape).transpose(1, 0, 2)
        hq = h @ q[0]
        stress = hq @ q[0]
        force = stress @ hq
        jacobian = 2 * hq.T @ hq + (stress @ h.reshape(MODES, -1)).reshape(MODES, MODES)
        result = np.empty_like(initial)
        result[:, 0] = v
        a = result[:, 1]
        a[:] = -d * v - k * q
        a[0] -= force
        a[1:] -= q[1:] @ jacobian.T
        a[1] -= d * v[0]
        a[2] -= k * q[0]
        a[3] -= force
        return result.ravel()

    times = np.arange(FRAMES) / RATE
    atol = rtol * abs(q0).max() * 1e-3 * np.tile(np.r_[np.ones(MODES), np.sqrt(k)], 5)
    result = solve_ivp(
        rhs,
        (0, times[-1]),
        initial.ravel(),
        method="DOP853",
        t_eval=times,
        rtol=rtol,
        atol=atol,
    )
    if not result.success:
        raise RuntimeError(result.message)
    states = result.y.T.reshape(FRAMES, 5, 2, MODES)
    target = 0.9 * states[:-1, 0]
    gradients = []
    for n in WINDOWS:
        residual = states[1:n, 0] - target[: n - 1]
        norm = (target[: n - 1] ** 2).sum(axis=(0, 2))
        gradients.append(
            np.einsum("tcm,tpcm,c->p", residual, states[1:n, 1:], 1 / norm)
        )
    return target, np.array(gradients)


def save_reference(args):
    folder, index = args
    target, gradients = tangent_reference(folder, index)
    np.savez(folder / f"ref{index}.npz", target=target, gradients=gradients)
    return index


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with jax.enable_x64():
        d, k, h, releases = system()
    np.savez(folder / "system.npz", d=d, k=k, h=h, releases=releases)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i in pool.map(save_reference, [(folder, i) for i in range(len(releases))]):
            print("DOP853", i, flush=True)


def functions(order, frames):
    solver = solve_tf_delta if order == 2 else solve_tf_fourth_order
    options = {"mirror": True} if order == 2 else {"mirrored_delta": True}

    def forward(log_scales, d, k, h, initial):
        damping, stiffness, nonlinear, amplitude = jnp.exp(log_scales)
        force = make_vk_nl_fn(h)

        def scaled_force(q):
            return nonlinear * force(q)

        return solver(
            d * damping,
            k * stiffness,
            1 / RATE,
            frames,
            scaled_force,
            initial * amplitude,
            **options,
        )[1:]

    def loss(log_scales, d, k, h, initial, target):
        q, v = forward(log_scales, d, k, h, initial)
        pred = jnp.stack([q[1:], v[1:]], axis=1)
        error = jnp.sum((pred - target) ** 2, axis=(0, 2))
        return 0.5 * jnp.sum(error / jnp.sum(target**2, axis=(0, 2)))

    return jax.jit(forward), jax.jit(jax.value_and_grad(loss))


def arguments(folder, frames, index, dtype):
    with (
        np.load(folder / "system.npz") as data,
        np.load(folder / f"ref{index}.npz") as ref,
    ):
        arrays = (
            np.zeros(len(PARAMETERS)),
            data["d"],
            data["k"],
            data["h"],
            data["releases"][index],
            ref["target"][: frames - 1],
        )
        return tuple(jnp.asarray(x, dtype=dtype) for x in arrays)


def timing(folder, frames, order, training):
    args = arguments(folder, frames, 3, jnp.float32)
    if not training:
        args = args[:-1]
    fn = functions(order, frames)[training]
    compiled = fn.lower(*args).compile()
    memory = compiled.memory_analysis()

    def run():
        jax.block_until_ready(compiled(*args))

    for _ in range(2):
        run()
    repeats = 7
    batch = max(1, 4096 // frames)
    ms = []
    for _ in range(repeats):
        start = perf_counter()
        for _ in range(batch):
            run()
        ms.append((perf_counter() - start) * 1000 / batch)
    return dict(
        order=order,
        frames=frames,
        operation="loss_grad" if training else "forward",
        median_ms=np.median(ms),
        min_ms=min(ms),
        max_ms=max(ms),
        argument_bytes=memory.argument_size_in_bytes,
        output_bytes=memory.output_size_in_bytes,
        temp_bytes=memory.temp_size_in_bytes,
        alias_bytes=memory.alias_size_in_bytes,
        buffer_mib=(
            memory.argument_size_in_bytes
            + memory.output_size_in_bytes
            + memory.temp_size_in_bytes
            - memory.alias_size_in_bytes
        )
        / 2**20,
    )


def gradient_rows(folder):
    with np.load(folder / "system.npz") as data:
        count = len(data["releases"])
    for w, frames in enumerate(WINDOWS):
        for order in (2, 4):
            grad_fn = functions(order, frames)[1]
            for i in range(count):
                with np.load(folder / f"ref{i}.npz") as data:
                    ref = data["gradients"][w]
                gradients = []
                for dtype in (np.float32, np.float64):
                    with jax.enable_x64(dtype == np.float64):
                        _, grad = grad_fn(*arguments(folder, frames, i, dtype))
                        assert grad.dtype == dtype
                        gradients.append(np.asarray(grad, dtype=float))
                g, g64 = gradients
                if not np.isfinite([g, g64, ref]).all():
                    raise ValueError(f"Non-finite gradient at {frames}, {order}, {i}")
                norm = np.linalg.norm
                row = dict(
                    order=order,
                    frames=frames,
                    release=i,
                    mm=PEAKS[i % len(PEAKS)],
                    error_pct=100 * norm(g - ref) / norm(ref),
                    precision_pct=100 * norm(g - g64) / norm(g64),
                    integration_pct=100 * norm(g64 - ref) / norm(ref),
                    cosine=(g @ ref) / (norm(g) * norm(ref)),
                )
                for j, name in enumerate(PARAMETERS):
                    row.update(
                        {
                            name + "_32": g[j],
                            name + "_64": g64[j],
                            name + "_ref": ref[j],
                        }
                    )
                yield row


def write_rows(name, rows):
    with Path(__file__).with_name(name).open("w", newline="") as out:
        for i, row in enumerate(rows):
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            if "release" not in row or row["release"] == 0:
                print(
                    name,
                    row["frames"],
                    row["order"],
                    row.get("operation", ""),
                    flush=True,
                )


def process_memory(folder, order, training):
    import resource
    import sys

    def peak_mib():
        unit = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**20

    args = arguments(folder, FRAMES, 3, jnp.float32)
    if not training:
        args = args[:-1]
    compiled = functions(order, FRAMES)[training].lower(*args).compile()
    before = peak_mib()
    jax.block_until_ready(compiled(*args))
    return dict(
        order=order,
        frames=FRAMES,
        operation="loss_grad" if training else "forward",
        compile_peak_mib=before,
        process_peak_mib=peak_mib(),
    )


def isolated_memory(folder):
    for train in (False, True):
        for order in (2, 4):
            with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool:
                yield pool.submit(process_memory, folder, order, train).result()


def run(folder):
    with jax.enable_x64(), np.load(folder / "system.npz") as data:
        for name, array in zip(("d", "k", "h", "releases"), system(), strict=True):
            np.testing.assert_array_equal(data[name], array)
    print(jax.__version__, jax.devices(), flush=True)
    write_rows(
        "iit_cost.csv",
        (
            timing(folder, n, order, train)
            for n in WINDOWS
            for train in (False, True)
            for order in (2, 4)
        ),
    )
    write_rows("iit_gradients.csv", gradient_rows(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--memory-only", action="store_true")
    args = parser.parse_args()
    if args.memory_only:
        write_rows("iit_process_memory.csv", isolated_memory(args.folder))
    else:
        if not args.reuse:
            generate(args.folder)
        run(args.folder)
