"""Singular spectra for the symmetric cubic features under different releases."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_energy import load
from benchmark.steel_excitation import potential
from benchmark.steel_fit import samples
from benchmark.strang_plate import RATE


def spectrum(q):
    gram = (q @ q.T) ** 3
    return np.sqrt(np.maximum(np.linalg.eigvalsh(gram)[::-1], 0))


def displacement_draw(q, k, h):
    directions = np.random.default_rng(20261231).standard_normal((len(q) // 2, len(k)))
    directions = np.repeat(directions, 2, axis=0)
    target = sum(potential(q, k, h))
    a, b = potential(directions, k, h)
    result = (
        directions
        * np.sqrt(2 * target / (a + np.sqrt(a * a + 4 * b * target)))[:, None]
    )
    np.testing.assert_allclose(sum(potential(result, k, h)), target, rtol=1e-12)
    return result


def run(folder):
    gaussian, d, k, h, _ = load(folder)
    initial = displacement_draw(gaussian[:, 0, 0], k, h)
    args = d, k, h, initial
    uniform = (
        4 * simulate(*args, 4, frames=RATE // 2) - simulate(*args, 2, frames=RATE // 2)
    ) / 3
    assert np.isfinite(uniform).all()
    np.save(folder / "equal_displacement.npy", uniform)
    rows = []
    for label, z in [
        ("gaussian", gaussian),
        ("energy", np.load(folder / "modal_training.npz")["states"]),
        ("displacement", uniform),
    ]:
        q = samples(z, d, k, 32)[0]
        for metric, x in [
            ("raw", q),
            ("unit", q / np.linalg.norm(q, axis=1, keepdims=True)),
        ]:
            s = spectrum(x)
            power = s**2 / np.sum(s**2)
            cumulative = np.cumsum(power)
            print(
                label,
                metric,
                np.searchsorted(cumulative, [0.9, 0.99, 0.999]) + 1,
                np.sum(s > 1e-3 * s[0]),
                flush=True,
            )
            rows.extend(
                dict(
                    excitation=label,
                    metric=metric,
                    index=i + 1,
                    relative=value / s[0],
                    cumulative=cumulative[i],
                )
                for i, value in enumerate(s)
            )
    with Path(__file__).with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    with jax.enable_x64():
        run(parser.parse_args().folder)
