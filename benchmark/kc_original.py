"""Compare solve_kc with the DMRN JAX implementations on the paper's workload."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from kc_string import jax_scheme, physics, render, scheme, workload

from jaxdiffmodal.ftm import StringParameters
from jaxdiffmodal.kc import solve_kc, string_fd_eigenvalues


GRID = workload.GRID
RATE = GRID.integration_rate
N = GRID.intervals
CHECKPOINT = workload.CHECKPOINT
METHODS = {
    "original-grid": ("grid", None, 32),
    "original-grid-256": ("grid", CHECKPOINT, 32),
    "original-modes-256": ("sine", CHECKPOINT, 64),
    "original-modes-256-roll1": ("sine", CHECKPOINT, 1),
    "ours-auto-256": ("autodiff", CHECKPOINT, None),
    "ours-custom-256": ("custom", CHECKPOINT, None),
    "ours-custom": ("custom", None, None),
}


def reference(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for i, values in enumerate((physics.nominal_parameters(), workload.batch(1)[0])):
        audio, jac = scheme.reference(
            physics.multipliers(values), N, RATE, workload.STEPS, workload.EXCITATION
        )
        if i == 0:
            target = render.decimate(audio[None], GRID.oversampling, workload.SAMPLES)[
                0
            ]
            np.save(folder / "target.npy", target.numpy())
        else:
            raw = audio[None].clone().requires_grad_()
            workload.mae(
                render.decimate(raw, GRID.oversampling, workload.SAMPLES), target
            ).backward()
            np.savez(
                folder / "check.npz",
                audio=audio.numpy(),
                gradient=(raw.grad[0] @ jac).numpy(),
            )


def ours(values, adjoint, checkpoint):
    rho, tension, radius, modulus, length, amplitude, s0, s1, pluck, pickup = values
    area = jnp.pi * radius**2
    mass = rho * area
    params = StringParameters(
        A=area,
        I=jnp.pi * radius**4 / 4,
        rho=rho,
        E=modulus,
        d1=2 * mass * s0,
        d3=2 * mass * s1,
        Ts0=tension,
        length=length,
    )
    modes = jnp.arange(1, N, dtype=jnp.float64)
    lam = string_fd_eigenvalues(N, length)
    distance = (modes - N * pluck) / scheme.raised_cosine_half_width(N)
    profile = jnp.where(
        abs(distance) <= 1, 0.5 * amplitude * (1 + jnp.cos(jnp.pi * distance)), 0.0
    )
    q0 = (length / N) * (jnp.sin(jnp.pi * jnp.outer(modes, modes) / N) @ profile)
    # Match the grid spacing factor in the original start-up acceleration.
    stretching = modulus * area / length**2 * jnp.dot(lam * q0, q0)
    stiffness = (tension + stretching + modulus * params.I * lam) * lam / mass
    q1 = q0 - 0.5 * (length / N) / RATE**2 * stiffness * q0
    readout = 2 / length * jnp.sin(jnp.pi * modes * pickup)
    return solve_kc(
        params,
        lam,
        1 / RATE,
        workload.STEPS + 2,
        u0=q0,
        u1=q1,
        readout=readout,
        adjoint=adjoint,
        checkpoint=checkpoint,
    )[1]


def functions(method, target):
    basis, checkpoint, unroll = METHODS[method]
    taps = jnp.asarray(render.antialias_kernel(GRID.oversampling).flatten().numpy())
    pad = len(taps) // 2

    def forward(values):
        if unroll is None:
            return jax.vmap(lambda x: ours(x, basis, checkpoint))(values)
        return jax_scheme.render(
            values,
            workload.STEPS,
            N,
            RATE,
            workload.EXCITATION,
            checkpoint=checkpoint,
            unroll=unroll,
            basis=basis,
        )

    def loss(values):
        raw = forward(values)
        padded = jnp.pad(raw, ((0, 0), (pad, pad)), mode="edge")
        filtered = jax.lax.conv_general_dilated(
            padded[..., None],
            taps[:, None, None],
            (GRID.oversampling,),
            "VALID",
            dimension_numbers=("NWC", "WIO", "NWC"),
        )
        audio = filtered[:, : workload.SAMPLES, 0]
        return jnp.sum(jnp.mean(jnp.abs(audio - target), axis=-1)), raw

    return forward, jax.value_and_grad(loss, has_aux=True)


def measure(fn, values, repeats):
    compiled = jax.jit(fn).lower(values).compile()
    mem = compiled.memory_analysis()
    mib = (
        mem.argument_size_in_bytes
        + mem.temp_size_in_bytes
        + mem.output_size_in_bytes
        - mem.alias_size_in_bytes
    ) / 2**20
    times = []
    for _ in range(repeats + 2):
        start = perf_counter()
        result = jax.block_until_ready(compiled(values))
        times.append(1000 * (perf_counter() - start))
    return result, np.median(times[2:]), mib


def measure_cuda(values, target, repeats):
    """Keep inputs and results on device for the same timed region as JAX."""
    import torch
    from kc_string import adjoint

    physical = torch.as_tensor(values, device="cuda")
    target = torch.as_tensor(target, device="cuda")
    taps = render.antialias_kernel(GRID.oversampling, "cuda")
    nominal = physics.nominal_parameters("cuda")

    def run(training):
        x = physical.detach().requires_grad_(training)
        raw = adjoint.simulate(
            physics.multipliers(x),
            N,
            RATE,
            workload.STEPS,
            workload.EXCITATION,
            CHECKPOINT,
        )
        if not training:
            return raw
        audio = render.decimate(raw, GRID.oversampling, workload.SAMPLES, taps)
        loss = workload.mae(audio, target)
        loss.backward()
        return loss.detach(), raw.detach(), x.grad * nominal

    def timed(training):
        times = []
        for _ in range(repeats + 2):
            torch.cuda.synchronize()
            start = perf_counter()
            output = run(training)
            torch.cuda.synchronize()
            times.append(1000 * (perf_counter() - start))
        return output, np.median(times[2:])

    audio, ft = timed(False)
    (loss, raw, scaled), gt = timed(True)
    return (
        audio.cpu().numpy(),
        raw.cpu().numpy(),
        scaled[0].cpu().numpy(),
        loss.item(),
        ft,
        gt,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--batch", nargs="+", type=int, default=[1])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[*METHODS, "original-cuda"],
        default=list(METHODS),
    )
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if not (args.cache / "check.npz").exists():
        reference(args.cache)
    target = np.load(args.cache / "target.npy")
    ref = np.load(args.cache / "check.npz")
    writer = None
    for size in args.batch:
        physical = workload.batch(size).numpy()
        for method in args.methods:
            if method == "original-cuda":
                audio, raw, scaled, loss, ft, gt = measure_cuda(
                    physical, target, args.repeats
                )
                fm = gm = None
            else:
                values = jnp.asarray(physical)
                forward, train = functions(method, jnp.asarray(target))
                audio, ft, fm = measure(forward, values, args.repeats)
                ((loss, raw), grad), gt, gm = measure(train, values, args.repeats)
                scaled = np.asarray(grad[0]) * physics.nominal_parameters().numpy()

            def relative(x, key):
                return np.linalg.norm(np.asarray(x) - ref[key]) / np.linalg.norm(
                    ref[key]
                )

            ae = max(relative(audio[0], "audio"), relative(raw[0], "audio"))
            ge = relative(scaled, "gradient")
            if not np.isfinite([ae, ge, float(loss)]).all():
                raise AssertionError((method, ae, ge))
            row = dict(
                device="cuda" if method == "original-cuda" else jax.default_backend(),
                jax_version=jax.__version__,
                reference_pass=bool(ae <= 1e-9 and ge <= 1e-7),
                batch=size,
                method=method,
                repeats=args.repeats,
                forward_ms=ft,
                forward_mib=fm,
                loss_grad_ms=gt,
                loss_grad_mib=gm,
                audio_relative_l2=ae,
                scaled_gradient_relative_l2=ge,
                loss=float(loss),
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
            jax.clear_caches()


if __name__ == "__main__":
    main()
