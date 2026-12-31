"""Estimate plate motion from noisy displacement and velocity using shared splines."""

import argparse
from functools import lru_cache
from pathlib import Path

import jax
import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from benchmark.steel_blind import identify
from benchmark.steel_channels import SPLITS, summarise
from benchmark.steel_energy import write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_holdout import noisy
from benchmark.steel_observation import grid_basis
from benchmark.steel_weak import evaluate, weak_samples
from benchmark.strang_plate import RATE


@lru_cache(maxsize=4)
def design(length, stride=4, degree=7):
    times = np.arange(length, dtype=float)
    knots = np.r_[
        np.zeros(degree),
        np.arange(0, length - 1, stride),
        np.full(degree + 1, length - 1),
    ]
    values = BSpline.design_matrix(times, knots, degree)
    n = values.shape[1]
    scale = RATE * degree / (knots[degree + 1 : -1] - knots[1:n])
    difference = diags([-scale, scale], [0, 1], shape=(n - 1, n))
    derivative = BSpline.design_matrix(times, knots[1:-1], degree - 1) @ difference
    return values, derivative


def smooth(z, ratio, joint=True):
    values, derivative = design(len(z))
    q, v = z[:, 0], z[:, 1]
    gram = values.T @ values
    if not joint:
        solve = splu(gram.tocsc()).solve
        return np.stack([values @ solve(values.T @ a) for a in (q, v)], axis=1)
    scaled = derivative * ratio
    rhs = values.T @ q + scaled.T @ (v * ratio)
    coefficients = splu((gram + scaled.T @ scaled).tocsc()).solve(rhs)
    return np.stack([values @ coefficients, derivative @ coefficients], axis=1)


def fit(folder, draw, seeds, method, *, radius=6):
    if method not in ("joint", "separate"):
        raise ValueError(method)
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    basis = np.load(folder / f"weak-40-{draw}" / "blind-basis.npy")
    label = method if radius == 6 else f"{method}-r{radius}"
    out = folder / f"{label}-40-{draw}"
    out.mkdir(exist_ok=True)
    np.save(out / "blind-basis.npy", basis)
    rng = np.random.default_rng(draw)
    batches = []
    diagnostics = []
    for z in t["states"]:
        grid = z @ phi.T
        field = noisy(grid, rng, 40)
        rms = np.sqrt(np.mean(field**2, axis=(0, 2)))
        observed = field @ basis
        filtered = smooth(observed, rms[0] / rms[1], joint=method == "joint")
        batch = weak_samples(filtered, radius=radius)
        batches.append(batch)
        clean = grid @ basis
        clean_acceleration = weak_samples(clean, radius=radius)[2]

        def errors(x, samples):
            state = np.sum((x - clean) ** 2, axis=(0, 2))
            acceleration = np.sum((samples[2] - clean_acceleration) ** 2)
            return [*state, acceleration]

        diagnostics.append(
            [
                errors(observed, weak_samples(observed, radius=radius)),
                errors(filtered, batch),
            ]
        )
    ratios = np.sqrt(np.sum(diagnostics, axis=0)[1] / np.sum(diagnostics, axis=0)[0])
    print(method, draw, ratios, flush=True)
    np.save(out / "error_ratios.npy", ratios)
    arrays = tuple(map(np.concatenate, zip(*batches, strict=True)))
    identify(arrays[:3], out, windows=arrays[3:], seeds=seeds)


def report(folder):
    rows = []
    summary = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        baseline = folder / f"weak-40-{draw}"
        for method in ("weak", "separate", "joint"):
            path = folder / f"{method}-40-{draw}"
            np.testing.assert_array_equal(
                np.load(path / "blind-basis.npy"), np.load(baseline / "blind-basis.npy")
            )
            group = evaluate(folder, path, reference, split, 40, draw, method, seeds)
            rows.extend(group)
            q, v, a = (
                np.ones(3) if method == "weak" else np.load(path / "error_ratios.npy")
            )
            summary.append(
                dict(
                    split=split,
                    draw=draw,
                    method=method,
                    seeds=len(seeds),
                    q_noise_ratio=q,
                    v_noise_ratio=v,
                    accel_noise_ratio=a,
                    **summarise(group, seeds),
                )
            )
    write_table("kinematic", rows)
    write_table("kinematic_summary", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for method in ("joint", "separate"):
                for _, draw, seeds in SPLITS:
                    fit(args.folder, draw, seeds, method)
        report(args.folder)
