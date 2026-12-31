"""Accuracy of the rectangular von Kármán plate integrator against DOP853."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from jaxdiffmodal.coupling import compute_coupling_matrix
from jaxdiffmodal.ftm import (
    damping_term_simple,
    plate_eigenvalues,
    plate_wavenumbers,
    PlateParameters,
    select_modes_from_eigenvalues,
    stiffness_term,
)
from jaxdiffmodal.time_integrators import make_vk_nl_fn, solve_strang


RATE = 16000
FRAMES = 4 * RATE
MODES = 10
CENTRES = ((0.31, 0.37), (0.47, 0.62), (0.68, 0.53))
PEAKS = (0.05, 0.25, 0.5, 1.0)


def gaussian_projection(p, i, j, cx, cy):
    nodes, weights = np.polynomial.legendre.leggauss(96)
    x = (nodes + 1) / 2

    def axis(length, indices, centre):
        bell = np.exp(-0.5 * ((x - centre) * length / 0.02) ** 2)
        return (weights * bell) @ np.sin(np.pi * x[:, None] * indices)

    return axis(p.l1, i, cx) * axis(p.l2, j, cy)


def system():
    p = PlateParameters()
    wn = plate_wavenumbers(MODES, MODES, p.l1, p.l2)
    i, j, lam, _ = select_modes_from_eigenvalues(plate_eigenvalues(*wn), MODES)
    h = compute_coupling_matrix(10, MODES, p.l1, p.l2, i, j)[1]
    h = np.asarray(h) * np.sqrt(p.E * p.l1 * p.l2 / (8 * p.rho))
    np.testing.assert_allclose(h, h.swapaxes(1, 2), atol=1e-10)
    k = np.asarray(stiffness_term(p, lam))
    d = np.asarray(damping_term_simple(np.sqrt(k)))
    x, y = np.linspace(0, 1, 101), np.linspace(0, 1, 151)
    sx = np.sin(np.pi * x[:, None] * i)
    sy = np.sin(np.pi * y[:, None] * j)
    releases = []
    for cx, cy in CENTRES:
        q = gaussian_projection(p, i, j, cx, cy)
        q = q / np.max(abs((sx * q) @ sy.T))
        releases.extend(q * peak * 0.001 for peak in PEAKS)
    return d, k, h, np.stack(releases)


def reference(d, k, h, initial, frames=FRAMES, rtol=1e-11):
    def rhs(_, z):
        q, v = z[:MODES], z[MODES:]
        hq = h @ q
        return np.concatenate([v, -d * v - k * q - (hq @ q) @ hq])

    atol = rtol * np.max(abs(initial)) * 0.001 * np.r_[np.ones(MODES), np.sqrt(k)]
    solution = solve_ivp(
        rhs,
        (0, (frames - 1) / RATE),
        np.r_[initial, np.zeros(MODES)],
        method="DOP853",
        t_eval=np.arange(frames) / RATE,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T.reshape(frames, 2, MODES)


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with jax.enable_x64():
        d, k, h, releases = system()
    np.savez(folder / "system.npz", d=d, k=k, h=h, releases=releases)
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(reference, d, k, h, q) for q in releases]
        check = pool.submit(reference, d, k, h, releases[-1], FRAMES, 2e-13)
        for i, job in enumerate(jobs):
            np.save(folder / f"ref{i}.npy", job.result())
            print("DOP853", i, flush=True)
        np.save(folder / "tight.npy", check.result())


def validate_reference(states, initial, k, h):
    if states.shape != (FRAMES, 2, MODES) or not np.isfinite(states).all():
        raise ValueError("Invalid reference shape or non-finite trajectory")
    np.testing.assert_array_equal(states[0, 0], initial)
    np.testing.assert_array_equal(states[0, 1], 0)
    q, v = states[:, 0], states[:, 1]
    stress = np.einsum("bi,kij,bj->bk", q, h, q, optimize=True)
    energy = 0.5 * np.sum(v**2 + k * q**2, axis=1) + 0.25 * np.sum(stress**2, axis=1)
    if np.any(np.diff(energy) > 1e-10 * energy[:-1]):
        raise ValueError("Damped reference gained energy")


def relative(pred, target):
    axes = tuple(i for i in range(target.ndim) if i != target.ndim - 2)
    return np.sqrt(
        np.sum((pred - target) ** 2, axis=axes) / np.sum(target**2, axis=axes)
    )


def benchmark(folder, output):
    saved = np.load(folder / "system.npz")
    d, k, h, releases = (jnp.asarray(saved[key]) for key in ("d", "k", "h", "releases"))
    for key, current in zip(("d", "k", "h", "releases"), system(), strict=True):
        if not np.array_equal(saved[key], current):
            raise ValueError(
                f"Stale {key} in reference cache. Regenerate without --reuse."
            )
    force = make_vk_nl_fn(h)

    @partial(jax.jit, static_argnums=(1, 2))
    def run(states, n, frames):
        def simulate(state):
            _, q, v = solve_strang(
                d, k, 1 / RATE, frames, force, state[0], state[1], substeps=n
            )
            return jnp.stack([q, v], axis=1)

        return jax.vmap(simulate)(states)

    @partial(jax.jit, static_argnums=(1, 2))
    def extrapolate(states, n, frames):
        def step(current, _):
            coarse = run(current, n, 2)[:, 1]
            fine = run(current, 2 * n, 2)[:, 1]
            updated = (4 * fine - coarse) / 3
            return updated, updated

        _, history = jax.lax.scan(step, states, None, length=frames - 1)
        return jnp.concatenate([states[:, None], history.swapaxes(0, 1)], axis=1)

    starts = np.linspace(0, RATE - 17, 64, dtype=int)
    indices = starts[:, None] + np.arange(17)
    rows = []
    for i, initial in enumerate(releases):
        ref = np.load(folder / f"ref{i}.npy")
        validate_reference(ref, initial, np.asarray(k), np.asarray(h))
        windows = ref[indices]
        full = jnp.asarray(ref[None, 0])
        short = jnp.asarray(windows[:, 0])

        def record(label, y, local, ms):
            if not (np.isfinite(y).all() and np.isfinite(local).all()):
                raise ValueError((label, i))
            row = {
                "case": i,
                "peak_mm": PEAKS[i % len(PEAKS)],
                "method": label,
                "ms": ms,
            }
            for key, err in [
                ("train", relative(local[:, 1:], windows[:, 1:])),
                ("early", relative(y[1:RATE], ref[1:RATE])),
                ("late", relative(y[RATE:], ref[RATE:])),
            ]:
                row["q_" + key], row["v_" + key] = err
            rows.append(row)

        def measure(solver, n):
            if i == 0:
                solver(full, n, FRAMES).block_until_ready()
            t = perf_counter()
            y = solver(full, n, FRAMES).block_until_ready()
            ms = (perf_counter() - t) * 1000
            y = np.asarray(y[0])
            local = np.asarray(solver(short, n, 17))
            return y, local, ms

        previous = None
        for n in (1, 2, 4, 8):
            y, local, ms = measure(run, n)
            record(f"S{n}", y, local, ms)
            if previous is not None:
                last, last_local, last_ms = previous
                record(
                    f"R{n // 2}/{n}",
                    (4 * y - last) / 3,
                    (4 * local - last_local) / 3,
                    ms + last_ms,
                )
            previous = y, local, ms
        for n in (1, 2, 4):
            record(f"StepR{n}/{2 * n}", *measure(extrapolate, n))
        print("Scored", i, flush=True)
    tight = np.load(folder / "tight.npy")
    print(
        "DOP853 tolerance check",
        relative(ref[1:RATE], tight[1:RATE]),
        relative(ref[RATE:], tight[RATE:]),
    )
    with output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_suffix(".csv")
    )
    args = parser.parse_args()
    if not args.reuse:
        generate(args.folder)
    with jax.enable_x64():
        benchmark(args.folder, args.output)
