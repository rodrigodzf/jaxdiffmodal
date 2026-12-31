"""Frozen plate forecasts at fresh centres with controlled measurement noise."""

import argparse
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_blind import identify, observations
from benchmark.steel_energy import SEEDS, write_table
from benchmark.steel_observation import grid_basis
from benchmark.steel_plate import release_states
from benchmark.strang_plate import CENTRES, RATE
from jaxdiffmodal.ftm import PlateParameters


PEAKS = (0.125, 0.375, 0.5, 0.625)
POSITIONS = np.random.default_rng(8149).uniform(0.2, 0.8, (6, 2))


def generate(folder):
    training = np.load(folder / "training.npz")
    old = np.vstack((training["centres"], CENTRES))
    if np.any(np.all(np.isclose(POSITIONS[:, None], old), axis=-1)):
        raise ValueError("Repeated centre")
    model = np.load(folder / "model.npz")
    initial = release_states(
        PlateParameters.steel(), training["i"], training["j"], POSITIONS, PEAKS, 48
    )
    args = model["d"][:48], model["k"][:48], model["h"][:128, :48, :48]
    for index, peak in enumerate(PEAKS):

        def solve(n):
            return simulate(*args, initial[index :: len(PEAKS)], n, frames=4 * RATE)

        coarse = solve(2)
        reference = (4 * solve(4) - coarse) / 3
        if not np.isfinite(reference).all():
            raise ValueError(peak)
        np.save(folder / f"holdout-{peak}.npy", reference)
        print(peak, flush=True)


def noisy(field, rng, snr):
    rms = np.sqrt(
        np.mean(field**2, axis=(0, -1) if field.ndim == 3 else None, keepdims=True)
    )
    return field + rng.standard_normal(field.shape) * rms * 10 ** (-snr / 20)


def refit(folder, snr):
    training = np.load(folder / "training.npz")
    z = training["states"]
    phi = grid_basis(training["i"], training["j"])

    def fields():
        rng = np.random.default_rng(8150)
        for a in z:
            yield noisy(a @ phi.T, rng, snr)

    basis, data = observations(fields)
    out = folder / f"noise-{snr}"
    out.mkdir(exist_ok=True)
    np.save(out / "blind-basis.npy", basis)
    identify(data, out)


def grid_relative(a, b, rotation):
    # Include predicted energy outside the simulator's spatial span.
    residual = a @ rotation - b
    outside = np.eye(len(rotation)) - rotation @ rotation.T
    error = np.sum(residual**2, axis=(0, 2)) + np.sum((a @ outside) * a, axis=(0, 2))
    return np.sqrt(error / np.sum(b**2, axis=(0, 2)))


def score(folder, peak):
    training = np.load(folder / "training.npz")
    phi = grid_basis(training["i"], training["j"])
    reference = np.load(folder / f"holdout-{peak}.npy", mmap_mode="r")
    initial = reference[:, 0, 0] @ phi.T
    rows = []
    for train_db, initial_db in [(None, None), (None, 40), (60, None), (40, None)]:
        path = folder if train_db is None else folder / f"noise-{train_db}"
        basis = np.load(path / "blind-basis.npy")
        observed = initial
        if initial_db:
            rng = np.random.default_rng(8151 + PEAKS.index(peak))
            observed = np.stack([noisy(a, rng, initial_db) for a in initial])
        for seed in SEEDS:
            model = np.load(path / f"blind-{seed}.npz")
            shapes = basis @ model["rotation"]
            pred = simulate(
                model["d"],
                model["k"],
                model["b"],
                observed @ shapes,
                2,
                frames=4 * RATE,
            )
            if not np.isfinite(pred).all():
                raise ValueError((peak, seed, train_db, initial_db))
            rotation = shapes.T @ phi
            for (cx, cy), test, target in zip(POSITIONS, pred, reference, strict=True):
                row = dict(
                    peak_mm=peak,
                    cx=cx,
                    cy=cy,
                    train_db=train_db or "clean",
                    initial_db=initial_db or "clean",
                    seed=seed,
                )
                for label, start, stop in [
                    ("early", 1, RATE),
                    ("late", RATE, 4 * RATE),
                ]:
                    a = test[start:stop]
                    b = target[start:stop]
                    row["q_" + label], row["v_" + label] = grid_relative(a, b, rotation)
                rows.append(row)
    return rows


def report(folder, rows):
    write_table("holdout", rows)
    summary = []
    metrics = ("q_early", "v_early", "q_late", "v_late")
    for train_db, initial_db in dict.fromkeys(
        (r["train_db"], r["initial_db"]) for r in rows
    ):
        selected = [
            r
            for r in rows
            if (r["train_db"], r["initial_db"]) == (train_db, initial_db)
        ]
        for peak in (*PEAKS, "all"):
            group = [r for r in selected if peak == "all" or r["peak_mm"] == peak]
            result = dict(train_db=train_db, initial_db=initial_db, peak_mm=peak)
            for key in metrics:
                result[key] = np.median(
                    [
                        np.median([r[key] for r in group if r["seed"] == seed])
                        for seed in SEEDS
                    ]
                )
            result["max_q_late"] = max(r["q_late"] for r in group)
            summary.append(result)
    write_table("holdout_summary", summary)
    clean = np.load(folder / "blind-basis.npy")
    diagnostics = []
    for db in ("clean", 60, 40):
        path = folder if db == "clean" else folder / f"noise-{db}"
        overlap = (
            np.linalg.svd(
                clean.T @ np.load(path / "blind-basis.npy"), compute_uv=False
            )[-1]
            ** 2
        )
        for seed in SEEDS:
            model = np.load(path / f"blind-{seed}.npz")
            w = np.sqrt(model["k"][0])
            diagnostics.append(
                dict(
                    train_db=db,
                    seed=seed,
                    min_squared_cosine=overlap,
                    fundamental_hz=w / (2 * np.pi),
                    eta=model["d"][0] / w,
                )
            )
    write_table("holdout_diagnostics", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    with jax.enable_x64():
        generate(folder)
        for snr in (60, 40):
            refit(folder, snr)
        report(folder, [row for peak in PEAKS for row in score(folder, peak)])
