"""Compare unforced IIT and Strang with one step per sample. See IIT_STRANG.md."""

import argparse
import csv
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmark import strang_plate as plate
from jaxdiffmodal.time_integrators import (
    make_vk_nl_fn,
    solve_strang,
    solve_tf,
    solve_tf_delta,
    solve_tf_fourth_order,
)


SOLVERS = {
    "IIT": solve_tf,
    "Strang": solve_strang,
    "Delta": solve_tf_delta,
    "Mirrored": partial(solve_tf_delta, mirror=True),
    "Fourth": solve_tf_fourth_order,
    "FourthMirrored": partial(solve_tf_fourth_order, mirrored_delta=True),
}
RATE = 48000


def simulate(solver, dtype, damping, stiffness, rate, frames, initial, force=None):
    with jax.enable_x64(dtype == np.float64):
        d, k, q0 = [jnp.asarray(x, dtype=dtype) for x in (damping, stiffness, initial)]
        _, q, v = solver(d, k, 1 / rate, frames, force, q0)
        assert q.dtype == v.dtype == dtype
        return np.asarray(q, dtype=float), np.asarray(v, dtype=float)


def relative(prediction, target, axis=None):
    return 100 * np.sqrt(
        np.sum((prediction - target) ** 2, axis=axis) / np.sum(target**2, axis=axis)
    )


def linear():
    frequencies = np.array(
        [1, 5, 20, 50, 100, 440, 1000, 5000, 10000, 16000, 20000, 23000, 23999]
    )
    yield from linear_batch(frequencies, "linear")
    for batch in np.split(np.geomspace(20, 20000, 64), 4):
        yield from linear_batch(batch, "audio")


def linear_batch(frequencies, case):
    omega = 2 * np.pi * frequencies
    frames = 10 * RATE + 1
    time = np.arange(frames) / RATE
    k = omega**2
    for name, solver in SOLVERS.items():
        for dtype in (np.float32, np.float64):
            q, v = simulate(solver, dtype, 0 * k, k, RATE, frames, np.ones_like(k))
            for i, freq in enumerate(frequencies):
                phase = time * omega[i]
                energy = q[:, i] ** 2 + (v[:, i] / omega[i]) ** 2
                for seconds in (1, 10):
                    window = slice(1, seconds * RATE + 1)
                    yield dict(
                        case=case,
                        solver=name,
                        bits=dtype(0).itemsize * 8,
                        hz=freq,
                        seconds=seconds,
                        q_pct=relative(q[window, i], np.cos(phase[window])),
                        v_pct=relative(v[window, i], -omega[i] * np.sin(phase[window])),
                        energy_pct=100 * np.max(abs(energy[window] - 1)),
                        finite=np.isfinite(energy[window]).all(),
                    )


def plates(folder):
    with jax.enable_x64():
        d, k, h, releases = plate.system()
        f64 = make_vk_nl_fn(jnp.asarray(h))
    f32 = make_vk_nl_fn(jnp.asarray(h, dtype=jnp.float32))
    with np.load(folder / "system.npz") as saved:
        for key, x in zip(
            ("d", "k", "h", "releases"), (d, k, h, releases), strict=True
        ):
            np.testing.assert_array_equal(saved[key], x)
    for i, initial in enumerate(releases):
        ref = np.load(folder / f"ref{i}.npy")
        plate.validate_reference(ref, initial, k, h)
        references = {
            method: simulate(
                method, np.float64, d, k, plate.RATE, plate.FRAMES, initial, f64
            )
            for method in (solve_strang, solve_tf_fourth_order)
        }
        for name, solver in SOLVERS.items():
            reference_method = (
                solve_tf_fourth_order if name.startswith("Fourth") else solve_strang
            )
            baseline = references[reference_method]
            for dtype, force in [(np.float32, f32), (np.float64, f64)]:
                q, v = (
                    baseline
                    if solver is reference_method and dtype == np.float64
                    else simulate(
                        solver, dtype, d, k, plate.RATE, plate.FRAMES, initial, force
                    )
                )
                stress = np.einsum("bi,kij,bj->bk", q, h, q, optimize=True)
                energy = 0.5 * np.sum(v**2 + k * q**2, axis=1) + 0.25 * np.sum(
                    stress**2, axis=1
                )
                yield dict(
                    case="plate",
                    solver=name,
                    bits=dtype(0).itemsize * 8,
                    release=i,
                    mm=plate.PEAKS[i % len(plate.PEAKS)],
                    seconds=4,
                    q_pct=relative(q[1:], ref[1:, 0]),
                    v_pct=relative(v[1:], ref[1:, 1]),
                    q_vs64_pct=relative(q[1:], baseline[0][1:]),
                    v_vs64_pct=relative(v[1:], baseline[1][1:]),
                    peak_energy_ratio=energy.max() / energy[0],
                    finite=np.isfinite(energy).all(),
                )


def duffing():
    hz, strength = np.meshgrid(
        [100, 1000, 4000, 8000, 12000, 16000, 20000, 23000],
        [0.01, 0.1, 0.25, 0.5, 1, 2, 4, 8],
    )
    k = (2 * np.pi * hz.ravel()) ** 2
    cubic = k * strength.ravel()
    for dtype in (np.float32, np.float64):
        with jax.enable_x64(dtype == np.float64):
            coefficient = jnp.asarray(cubic, dtype=dtype)

        def force(q):
            return coefficient * q**3

        for name, solver in SOLVERS.items():
            q, v = simulate(
                solver, dtype, 0 * k, k, RATE, RATE + 1, np.ones_like(k), force
            )
            with np.errstate(over="ignore", invalid="ignore"):
                energy = (v**2 + k * q**2 + 0.5 * cubic * q**4) / (k + 0.5 * cubic)
            for i, freq in enumerate(hz.ravel()):
                finite = np.isfinite(energy[:, i]).all()
                yield dict(
                    case="duffing",
                    solver=name,
                    bits=dtype(0).itemsize * 8,
                    hz=freq,
                    strength=strength.ravel()[i],
                    seconds=1,
                    peak_energy_ratio=energy[:, i].max() if finite else np.inf,
                    finite=finite,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path, nargs="?")
    parser.add_argument("--oscillators-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_suffix(".csv")
    )
    args = parser.parse_args()
    if not args.oscillators_only and args.references is None:
        parser.error("provide the plate reference folder or --oscillators-only")
    if args.oscillators_only and args.output == Path(__file__).with_suffix(".csv"):
        parser.error("choose a separate --output for oscillator results")
    print(jax.__version__, jax.devices(), flush=True)
    rows = []
    groups = [linear(), duffing()]
    if not args.oscillators_only:
        groups.append(plates(args.references))
    for group in groups:
        rows.extend(group)
        print(rows[-1]["case"], len(rows), flush=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
