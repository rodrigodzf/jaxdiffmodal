"""One plate model shared by equally weighted, normalised weak equations."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.steel_blind import identify, linear_solver
from benchmark.steel_channels import SPLITS, summarise
from benchmark.steel_energy import write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_holdout import noisy
from benchmark.steel_kinematic import smooth
from benchmark.steel_observation import grid_basis
from benchmark.steel_weak import evaluate, weak_samples
from benchmark.steel_windows import RADII


def combine(groups):
    scales = []
    for q, v, y, _, _ in groups:
        _, _, residual = linear_solver(jnp.asarray(q), jnp.asarray(v))(jnp.asarray(y))
        scales.append(np.sqrt(np.mean(np.asarray(residual) ** 2)))
    scales = np.asarray(scales)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError(scales)
    width = max(g[3].shape[1] for g in groups)
    blocks = []
    for (q, v, y, x, w), factor in zip(groups, scales[1] / scales, strict=True):
        pad = width - x.shape[1]
        blocks.append(
            (
                q * factor,
                v * factor,
                y * factor,
                np.pad(x, ((0, 0), (0, pad), (0, 0))),
                np.pad(w * factor, ((0, 0), (0, pad))),
            )
        )
    return tuple(map(np.concatenate, zip(*blocks, strict=True))), scales


def fit(folder, draw, seeds):
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    basis = np.load(folder / f"joint-40-{draw}" / "blind-basis.npy")
    out = folder / f"multiscale-40-{draw}"
    out.mkdir(exist_ok=True)
    np.save(out / "blind-basis.npy", basis)
    rng = np.random.default_rng(draw)
    batches = {r: [] for r in RADII}
    for z in t["states"]:
        field = noisy(z @ phi.T, rng, 40)
        rms = np.sqrt(np.mean(field**2, axis=(0, 2)))
        filtered = smooth(field @ basis, rms[0] / rms[1])
        for r in RADII:
            batches[r].append(weak_samples(filtered, radius=r))
    groups = [
        tuple(map(np.concatenate, zip(*batch, strict=True)))
        for batch in batches.values()
    ]
    arrays, scales = combine(groups)
    print(draw, scales, flush=True)
    np.save(out / "scales.npy", scales)
    identify(arrays[:3], out, windows=arrays[3:], seeds=seeds)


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
        for method in ("joint-r12", "multiscale"):
            path = folder / f"{method}-40-{draw}"
            np.testing.assert_array_equal(np.load(path / "blind-basis.npy"), basis)
            group = evaluate(folder, path, reference, split, 40, draw, method, seeds)
            rows.extend(group)
            high = []
            low = []
            for seed in seeds:
                model = np.load(path / f"blind-{seed}.npz")
                mac = ((basis @ model["rotation"]).T @ phi) ** 2
                i, j = linear_sum_assignment(-mac)
                estimates = np.sqrt(model["k"][i]) / (2 * np.pi)
                err = abs(estimates - hz[j])
                high.append(np.median(err[hz[j] > 500]))
                low.append(np.median(err[hz[j] <= 500]))
                for index, true, f in zip(i, j, estimates, strict=True):
                    modes.append(
                        dict(
                            split=split,
                            method=method,
                            seed=seed,
                            mode=true + 1,
                            hz=hz[true],
                            estimate=f,
                            mac=mac[index, true],
                        )
                    )
            summary.append(
                dict(
                    split=split,
                    method=method,
                    seeds=len(seeds),
                    low_median_error_hz=np.median(low),
                    high_median_error_hz=np.median(high),
                    **summarise(group, seeds),
                )
            )
            print(summary[-1], flush=True)
    write_table("multiscale", rows)
    write_table("multiscale_summary", summary)
    write_table("multiscale_modes", modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for _, draw, seeds in SPLITS:
                fit(args.folder, draw, seeds)
        report(args.folder)
