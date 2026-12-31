"""Refinement check for the nominal steel plate with ten-mode releases."""

import csv
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import FRAMES, PEAKS, simulate, tensor
from benchmark.strang_plate import CENTRES, gaussian_projection, RATE, relative
from jaxdiffmodal.ftm import (
    damping_term,
    plate_eigenvalues,
    plate_wavenumbers,
    PlateParameters,
    select_modes_from_eigenvalues,
    stiffness_term,
)


def release_states(plate, i, j, centres, peaks, modes):
    sx = np.sin(np.pi * np.linspace(0, 1, 101)[:, None] * i[:10])
    sy = np.sin(np.pi * np.linspace(0, 1, 151)[:, None] * j[:10])
    initial = np.zeros((len(centres), len(peaks), modes))
    for c, (cx, cy) in enumerate(centres):
        q = gaussian_projection(plate, i[:10], j[:10], cx, cy)
        q /= np.max(abs((sx * q) @ sy.T))
        initial[c, :, :10] = np.array(peaks)[:, None] * 1e-3 * q
    return initial.reshape(-1, modes)


def setup():
    plate = PlateParameters.steel()
    wn = plate_wavenumbers(40, 40, plate.l1, plate.l2)
    i, j, lam, _ = select_modes_from_eigenvalues(plate_eigenvalues(*wn), 40**2)
    k = np.asarray(stiffness_term(plate, lam))
    d = np.asarray(damping_term(plate, lam))
    frequencies = np.sqrt(k) / (2 * np.pi)
    print(
        "Fundamental Hz",
        frequencies[0],
        "modes below Nyquist",
        sum(frequencies < RATE / 2),
        flush=True,
    )
    initial = release_states(plate, i, j, CENTRES, PEAKS, 128)
    h = tensor(plate, i[:128], j[:128], 24)
    return d[:128], k[:128], h, initial


def benchmark():
    d, k, h, q = setup()
    results = {}
    for m, a in [(128, 256), (64, 256), (48, 192), (48, 128)]:
        print(m, a, flush=True)
        args = d[:m], k[:m], h[:a, :m, :m], q[:, :m]
        coarse = simulate(*args, 2)
        fine = simulate(*args, 4)
        results[m, a, "R2/4"] = (4 * fine - coarse) / 3
        if m == 48 and a == 192:
            results[m, a, "S2"] = coarse
            results[m, a, "R4/8"] = (4 * simulate(*args, 8) - fine) / 3
    rows = []
    for (m, a, method), y in results.items():
        if not np.isfinite(y).all():
            raise ValueError("Non-finite trajectory")
        if m == 128:
            continue
        if method == "R2/4":
            target = results[128, 256, "R2/4"]
            pred = np.pad(y, ((0, 0), (0, 0), (0, 0), (0, 128 - m)))
            comparison = "spatial"
        else:
            target = results[m, a, "R2/4"]
            pred = y
            comparison = "temporal"
        for idx, (trial, reference) in enumerate(zip(pred, target, strict=True)):
            for steps in (16, FRAMES - 1):
                eq, ev = relative(trial[1 : steps + 1], reference[1 : steps + 1])
                rows.append(
                    dict(
                        comparison=comparison,
                        transverse=m,
                        airy=a,
                        method=method,
                        centre=idx // len(PEAKS),
                        peak_mm=PEAKS[idx % len(PEAKS)],
                        steps=steps,
                        q_relative=eq,
                        v_relative=ev,
                    )
                )
    with Path(__file__).with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with jax.enable_x64():
        benchmark()
