"""Isolate the effect of 1% training noise in displacement and velocity."""

import argparse
from pathlib import Path

import jax
import numpy as np

from benchmark.steel_energy import SEEDS, write_table
from benchmark.steel_fit import predict, trajectory
from benchmark.steel_holdout import noisy
from benchmark.steel_observation import grid_basis
from benchmark.steel_weak import evaluate, fit_path, train, weak_samples


SPLITS = (("validation", 8150, SEEDS), ("fresh", 9522, (42,)))


def fit_channel(folder, channel, method):
    for _, draw, seeds in SPLITS:
        train(folder, 40, draw, weak=method == "weak", seeds=seeds, channel=channel)


def summarise(rows, seeds):
    return {
        key: np.median(
            [np.median([r[key] for r in rows if r["seed"] == seed]) for seed in seeds]
        )
        for key in ("hz", "eta", "q_early", "v_early", "q_late", "v_late")
    }


def score(folder, split, draw, seeds, method, channel, reference):
    path = fit_path(folder, method, 40, draw, channel)
    if channel == "both" and split == "validation" and method == "point":
        path = folder / "noise-40"
    expected = folder if channel == "q" else folder / f"weak-40-{draw}"
    np.testing.assert_array_equal(
        np.load(path / "blind-basis.npy"), np.load(expected / "blind-basis.npy")
    )
    print(channel, flush=True)
    group = evaluate(folder, path, reference, split, 40, draw, method, seeds)
    return [dict(channel=channel, **row) for row in group]


def noise_terms(folder):
    """Measure equation perturbations with fixed clean modes and parameters."""
    training = np.load(folder / "training.npz")
    model = np.load(folder / "blind-42.npz")
    phi = grid_basis(training["i"], training["j"])
    shapes = np.load(folder / "blind-basis.npy") @ model["rotation"]
    k, d, b = model["k"], model["d"], model["b"]
    rng = np.random.default_rng(8150)
    totals = {"point": [], "weak": []}
    for release in training["states"]:
        grid = release @ phi.T
        clean = grid @ shapes
        observed = noisy(grid, rng, 40) @ shapes
        for method, radius in (("point", 1), ("weak", 6)):
            q, v, y, x, w = weak_samples(clean, radius=radius)
            qn, vn, yn, xn, _ = weak_samples(observed, radius=radius)

            def nonlinear(samples):
                forces = predict(b, samples.reshape(-1, len(k))).reshape(samples.shape)
                return np.einsum("nt,ntm->nm", w, forces)

            f = nonlinear(x)
            terms = (f, (qn - q) * k, nonlinear(xn) - f, (vn - v) * d, yn - y)
            totals[method].append(np.sum(np.square(terms), axis=(1, 2)))
    rows = []
    for method, values in totals.items():
        power = np.sum(values, axis=0)
        ratios = np.sqrt(power[1:] / power[0])
        rows.append(
            dict(
                method=method,
                stiffness=ratios[0],
                cubic=ratios[1],
                damping=ratios[2],
                acceleration=ratios[3],
            )
        )
    write_table("channels_terms", rows)


def report(folder):
    noise_terms(folder)
    rows = []
    summary = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        for method in ("point", "weak"):
            for channel in ("q", "v", "both"):
                group = score(folder, split, draw, seeds, method, channel, reference)
                rows.extend(group)
                summary.append(
                    dict(
                        split=split,
                        draw=draw,
                        method=method,
                        channel=channel,
                        seeds=len(seeds),
                        **summarise(group, seeds),
                    )
                )
    write_table("channels", rows)
    write_table("channels_summary", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for method in ("point", "weak"):
                for channel in ("q", "v"):
                    fit_channel(args.folder, channel, method)
        report(args.folder)
