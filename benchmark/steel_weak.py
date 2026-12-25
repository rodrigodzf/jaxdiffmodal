"""Test the plate equations against short temporal windows."""

import argparse
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_blind import identify, observations
from benchmark.steel_energy import SEEDS, write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_holdout import grid_relative, noisy
from benchmark.steel_observation import grid_basis, snapshot_pod
from benchmark.steel_plate import release_states
from benchmark.strang_plate import RATE
from jaxdiffmodal.ftm import PlateParameters


def weak_samples(z, count=32, radius=6):
    centres = np.linspace(4, len(z) - 5, count, dtype=int)
    offsets = np.arange(1 - radius, radius)
    times = centres[:, None] + offsets
    weights = np.broadcast_to(np.hanning(2 * radius + 1)[1:-1], times.shape).copy()
    weights[(times < 4) | (times >= len(z) - 4)] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    times = np.clip(times, 4, len(z) - 5)
    samples = z[times, 0]
    q = np.einsum("nt,ntm->nm", weights, samples)
    v = np.einsum("nt,ntm->nm", weights, z[times, 1])
    kernel = np.zeros((count, len(z)))
    rows = np.arange(count)[:, None]
    for j, c in enumerate([4 / 5, -1 / 5, 4 / 105, -1 / 280], 1):
        np.add.at(kernel, (rows, times + j), -RATE * c * weights)
        np.add.at(kernel, (rows, times - j), RATE * c * weights)
    return q, v, kernel @ z[:, 1], samples, weights


def corrupt(field, rng, db, channel):
    observed = noisy(field, rng, db)
    if channel == "q":
        observed[:, 1] = field[:, 1]
    elif channel == "v":
        observed[:, 0] = field[:, 0]
    elif channel != "both":
        raise ValueError(channel)
    return observed


def fit_path(folder, method, db, draw, channel):
    suffix = "" if channel == "both" else f"-{channel}"
    return folder / f"{method}-{db}-{draw}{suffix}"


def train(folder, db, draw, weak=True, seeds=SEEDS, *, channel="both"):
    training = np.load(folder / "training.npz")
    z = training["states"]
    phi = grid_basis(training["i"], training["j"])

    def fields():
        rng = np.random.default_rng(draw)
        for a in z:
            field = a @ phi.T
            yield corrupt(field, rng, db, channel) if db else field

    out = fit_path(folder, "weak" if weak else "point", db, draw, channel)
    out.mkdir(exist_ok=True)
    windows = None
    if weak:
        basis = snapshot_pod(a[:, 1] for a in fields())[:, :24]
        batches = [weak_samples(a @ basis) for a in fields()]
        arrays = tuple(map(np.concatenate, zip(*batches, strict=True)))
        data, windows = arrays[:3], arrays[3:]
    else:
        basis, data = observations(fields)
    np.save(out / "blind-basis.npy", basis)
    identify(data, out, windows=windows, seeds=seeds)


def fresh(folder):
    training = np.load(folder / "training.npz")
    model = np.load(folder / "model.npz")
    centres = np.random.default_rng(9521).uniform(0.2, 0.8, (3, 2))
    q = release_states(
        PlateParameters.steel(), training["i"], training["j"], centres, (0.375, 0.5), 48
    )

    def solve(n):
        return simulate(
            model["d"][:48],
            model["k"][:48],
            model["h"][:128, :48, :48],
            q,
            n,
            frames=4 * RATE,
        )

    np.save(folder / "weak-fresh.npy", (4 * solve(4) - solve(2)) / 3)


def evaluate(folder, path, reference, split, db, draw, method, seeds):
    training = np.load(folder / "training.npz")
    phi = grid_basis(training["i"], training["j"])
    basis = np.load(path / "blind-basis.npy")
    rows = []
    for seed in seeds:
        model = np.load(path / f"blind-{seed}.npz")
        rotation = (basis @ model["rotation"]).T @ phi
        pred = simulate(
            model["d"],
            model["k"],
            model["b"],
            reference[:, 0, 0] @ rotation.T,
            2,
            frames=4 * RATE,
        )
        if not np.isfinite(pred).all():
            raise ValueError((path, seed))
        for idx, (test, target) in enumerate(zip(pred, reference, strict=True)):
            w = np.sqrt(model["k"][0])
            row = dict(
                split=split,
                db=db or "clean",
                draw=draw,
                method=method,
                seed=seed,
                centre=idx // 2,
                peak_mm=((0.25 if split == "validation" else 0.375), 0.5)[idx % 2],
                hz=w / (2 * np.pi),
                eta=model["d"][0] / w,
            )
            for label, start, stop in [("early", 1, RATE), ("late", RATE, 4 * RATE)]:
                row["q_" + label], row["v_" + label] = grid_relative(
                    test[start:stop], target[start:stop], rotation
                )
            rows.append(row)
        print(
            split,
            db,
            method,
            seed,
            w / (2 * np.pi),
            np.median([list(r.values())[-4:] for r in rows[-6:]], axis=0) * 100,
            flush=True,
        )
    return rows


def experiments(folder):
    for db in (60, 40):
        yield ("validation", db, 8150, SEEDS, "point", folder / f"noise-{db}")
        yield ("validation", db, 8150, SEEDS, "weak", folder / f"weak-{db}-8150")
    for db in (60, 40):
        for method in ("point", "weak"):
            yield ("fresh", db, 9522, (42,), method, folder / f"{method}-{db}-9522")
    yield ("validation", None, 8150, (42,), "point", folder)
    yield ("validation", None, 8150, (42,), "weak", folder / "weak-None-8150")


def report(folder):
    refs = {
        "validation": trajectory(folder, 48, 128),
        "fresh": np.load(folder / "weak-fresh.npy", mmap_mode="r"),
    }
    rows = []
    summary = []
    for split, db, draw, seeds, method, path in experiments(folder):
        group = evaluate(folder, path, refs[split], split, db, draw, method, seeds)
        rows.extend(group)
        metrics = ("hz", "eta", "q_early", "v_early", "q_late", "v_late")
        result = dict(
            split=split, db=db or "clean", draw=draw, method=method, seeds=len(seeds)
        )
        for key in metrics:
            result[key] = np.median(
                [
                    np.median([r[key] for r in group if r["seed"] == seed])
                    for seed in seeds
                ]
            )
        summary.append(result)
    write_table("weak", rows)
    write_table("weak_summary", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            fresh(args.folder)
            for split, db, draw, seeds, method, path in experiments(args.folder):
                if split == "fresh" or method == "weak":
                    train(args.folder, db, draw, weak=method == "weak", seeds=seeds)
        report(args.folder)
