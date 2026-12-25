"""Compare Hann durations after joint kinematic reconstruction."""

import argparse
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.steel_channels import SPLITS, summarise
from benchmark.steel_energy import write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_holdout import noisy
from benchmark.steel_kinematic import fit, smooth
from benchmark.steel_observation import grid_basis
from benchmark.steel_weak import evaluate, weak_samples
from benchmark.strang_plate import RATE


RADII = (6, 12, 24)


def gain(radius, hz):
    w = np.hanning(2 * radius + 1)
    t = np.arange(-radius, radius + 1) / RATE
    return abs(np.sum(w * np.cos(2 * np.pi * t * hz)) / w.sum())


def acceleration_errors(folder, draw, basis):
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    rng = np.random.default_rng(draw)
    errors = np.zeros(len(RADII))
    for z in t["states"]:
        grid = z @ phi.T
        field = noisy(grid, rng, 40)
        rms = np.sqrt(np.mean(field**2, axis=(0, 2)))
        difference = smooth(field @ basis, rms[0] / rms[1]) - grid @ basis
        for i, r in enumerate(RADII):
            errors[i] += np.sum(weak_samples(difference, radius=r)[2] ** 2)
    return np.sqrt(errors / errors[0])


def report(folder):
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    hz = np.sqrt(np.load(folder / "model.npz")["k"][:48]) / (2 * np.pi)
    rows = []
    summary = []
    modes = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        basis = np.load(folder / f"joint-40-{draw}" / "blind-basis.npy")
        errors = acceleration_errors(folder, draw, basis)
        for radius, err in zip(RADII, errors, strict=True):
            ms = 2000 * radius / RATE
            method = "joint" if radius == 6 else f"joint-r{radius}"
            path = folder / f"{method}-40-{draw}"
            np.testing.assert_array_equal(np.load(path / "blind-basis.npy"), basis)
            group = evaluate(folder, path, reference, split, 40, draw, method, seeds)
            rows.extend([dict(ms=ms, **r) for r in group])
            high = []
            for seed in seeds:
                model = np.load(path / f"blind-{seed}.npz")
                mac = ((basis @ model["rotation"]).T @ phi) ** 2
                i, j = linear_sum_assignment(-mac)
                estimates = np.sqrt(model["k"][i]) / (2 * np.pi)
                high.append(np.median(abs(estimates - hz[j])[hz[j] > 500]))
                for index, true, f in zip(i, j, estimates, strict=True):
                    modes.append(
                        dict(
                            split=split,
                            ms=ms,
                            seed=seed,
                            mode=true + 1,
                            hz=hz[true],
                            estimate=f,
                            mac=mac[index, true],
                            gain=gain(radius, hz[true]),
                        )
                    )
            summary.append(
                dict(
                    split=split,
                    ms=ms,
                    seeds=len(seeds),
                    acceleration_error_ratio=err,
                    gain_500=gain(radius, 500),
                    gain_900=gain(radius, 900),
                    high_mae_median_hz=np.median(high),
                    **summarise(group, seeds),
                )
            )
            print(summary[-1], flush=True)
    write_table("windows", rows)
    write_table("windows_summary", summary)
    write_table("windows_modes", modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for radius in RADII[1:]:
                for _, draw, seeds in SPLITS:
                    fit(args.folder, draw, seeds, "joint", radius=radius)
        report(args.folder)
