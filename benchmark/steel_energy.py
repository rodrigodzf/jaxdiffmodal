"""Select modes on Gaussian training trajectories and test reduced plate forecasts."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_fit import fit, MODES, samples, trajectory
from benchmark.strang_plate import RATE, relative


SEEDS = (42, 43, 44)
COUNTS = (12, 16, 24, 32)


def energy_share(z, k):
    total = np.sum(z[:, :, 1] ** 2 + z[:, :, 0] ** 2 * k, axis=(0, 1))
    return total / total.sum()


def selections(share):
    order = np.argsort(-share)
    for count in COUNTS:
        yield "energy", np.sort(order[:count])
        yield "frequency", np.arange(count)


def load(folder):
    model = np.load(folder / "model.npz")
    training = np.load(folder / "training.npz")
    z = training["states"]
    k = model["k"][:MODES]
    return (
        z,
        model["d"][:MODES],
        k,
        model["h"][:128, :MODES, :MODES],
        energy_share(z, k),
    )


def train(folder):
    z, d, k, h, share = load(folder)
    q, f = samples(z, d, k, 32)
    for method, keep in selections(share):
        for seed in SEEDS:
            b, result = fit(q[:, keep], f[:, keep], 32, 1.0, seed, 1200)
            print(method, len(keep), seed, result.nit, np.sqrt(result.fun), flush=True)
            np.savez(
                folder / f"reduced-{method}-{len(keep)}-{seed}.npz",
                b=b,
                keep=keep,
                iterations=result.nit,
            )


def write_table(label, rows):
    with Path(__file__).with_name(f"steel_energy_{label}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(z, d, k, h, share, folder):
    reference = trajectory(folder, 48, 128)
    train = np.load(folder / "training.npz")
    validation_share = energy_share(reference, k)
    cumulative = 0
    ranking = []
    for rank, m in enumerate(np.argsort(-share), 1):
        cumulative += share[m]
        ranking.append(
            dict(
                rank=rank,
                mode=m + 1,
                i=train["i"][m],
                j=train["j"][m],
                hz=np.sqrt(k[m]) / (2 * np.pi),
                training=share[m],
                cumulative=cumulative,
                validation=validation_share[m],
            )
        )
    write_table("ranking", ranking)
    for method, keep in selections(share):
        for kind, seed in [("projection", 0), ("physical", 0)] + [
            ("learnt", s) for s in SEEDS
        ]:
            if kind == "projection":
                pred = reference[:, :, :, keep]
            else:
                if kind == "physical":
                    b = h[:, keep][:, :, keep]
                else:
                    saved = np.load(folder / f"reduced-{method}-{len(keep)}-{seed}.npz")
                    np.testing.assert_array_equal(saved["keep"], keep)
                    b = saved["b"]
                pred = simulate(
                    d[keep], k[keep], b, reference[:, 0, 0][:, keep], 2, frames=4 * RATE
                )
            if not np.isfinite(pred).all():
                raise ValueError((method, len(keep), kind, seed))
            padded = np.zeros_like(reference)
            padded[:, :, :, keep] = pred
            rows = []
            for idx, (test, target) in enumerate(zip(padded, reference, strict=True)):
                row = dict(
                    method=method,
                    count=len(keep),
                    kind=kind,
                    seed=seed,
                    centre=idx // 2,
                    peak_mm=(0.25, 0.5)[idx % 2],
                    train_energy=share[keep].sum(),
                    validation_energy=validation_share[keep].sum(),
                )
                for label, start, stop in [
                    ("ms50", 1, 801),
                    ("early", 1, RATE),
                    ("late", RATE, 4 * RATE),
                ]:
                    eq, ev = relative(test[start:stop], target[start:stop])
                    row["q_" + label] = eq
                    row["v_" + label] = ev
                rows.append(row)
            print(
                method,
                len(keep),
                kind,
                seed,
                *[
                    round(np.median([r[field] for r in rows]) * 100, 4)
                    for field in ("q_early", "v_early", "q_late", "v_late")
                ],
                flush=True,
            )
            yield from rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.evaluate_only:
            train(args.folder)
        write_table("forecasts", list(score(*load(args.folder), args.folder)))
