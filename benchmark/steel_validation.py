"""Audit the states and separate temporal from spatial truncation errors."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmark.steel_fit import MODES, predict, samples, trajectory
from benchmark.strang_plate import CENTRES, RATE, relative


def validate(states, model, count):
    d, k = model["d"][:MODES], model["k"][:MODES]
    h = model["h"][:128, :MODES, :MODES]
    if not np.isfinite(states).all():
        raise ValueError("Non-finite states")
    np.testing.assert_array_equal(states[:, 0, 1], 0)
    np.testing.assert_array_equal(states[:, 0, 0, 10:], 0)
    q, f = samples(states, d, k, count)
    force_error = np.linalg.norm(predict(h, q) - f) / np.linalg.norm(f)
    if force_error > 1e-4:
        raise ValueError("Check velocity differentiation and force units")
    for state in states:
        u, v = state[::100, 0], state[::100, 1]
        stress = np.einsum("bi,kij,bj->bk", u, h, u, optimize=True)
        energy = 0.5 * np.sum(v * v + k * u * u, axis=1) + 0.25 * np.sum(
            stress**2, axis=1
        )
        if np.any(np.diff(energy) > 0):
            raise ValueError("Energy increased")
    print(
        len(states), "cases, relative error in inferred force", force_error, flush=True
    )


def audit(folder):
    model = np.load(folder / "model.npz")
    training = np.load(folder / "training.npz")
    assert not np.any(
        np.all(
            np.isclose(training["centres"][:, None, :], np.array(CENTRES)[None, :, :]),
            axis=2,
        )
    )
    validate(training["states"], model, 32)
    trial = trajectory(folder, 48, 128)
    np.testing.assert_allclose(trial[:, 0, 0], model["q"][:, :48], atol=1e-18)
    validate(trial, model, 256)
    rows = []
    for m, a in [(48, 128), (64, 256), (128, 256)]:
        reference = trial if m == 48 else trajectory(folder, m, a)
        if not np.isfinite(reference).all():
            raise ValueError("Non-finite reference")
        smaller = np.load(folder / "48-128-2.npy", mmap_mode="r") if m == 48 else trial
        for idx, (test, target) in enumerate(zip(smaller, reference, strict=True)):
            padded = np.pad(test, ((0, 0), (0, 0), (0, m - 48)))
            for window, section in [
                ("50ms", slice(1, 801)),
                ("early", slice(1, RATE)),
                ("late", slice(RATE, None)),
            ]:
                eq, ev = relative(padded[section], target[section])
                rows.append(
                    dict(
                        comparison="temporal" if m == 48 else "spatial",
                        reference_modes=m,
                        reference_airy=a,
                        centre=idx // 2,
                        peak_mm=(0.25, 0.5)[idx % 2],
                        window=window,
                        q_relative=eq,
                        v_relative=ev,
                    )
                )
    with Path(__file__).with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
