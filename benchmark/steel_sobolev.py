"""Cross force-loss weighting and sampling horizon on matched steel releases."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_coupling import cubic_tensor, error, probes
from benchmark.steel_excitation import matched_releases
from benchmark.steel_fit import fit, MODES, predict, samples, trajectory
from benchmark.strang_plate import RATE, relative
from jaxdiffmodal.ftm import PlateParameters


SEEDS = (42, 43, 44)
WINDOWS = (500, 50)
LOSSES = ("L2", "H1", "H2")


def metrics(i, j):
    plate = PlateParameters.steel()
    lam = (np.pi * i / plate.l1) ** 2 + (np.pi * j / plate.l2) ** 2
    return dict(L2=np.ones_like(lam), H1=1 + lam, H2=1 + lam + lam**2)


def dataset(folder):
    model = np.load(folder / "model.npz")
    d, k, h = model["d"][:MODES], model["k"][:MODES], model["h"][:128, :MODES, :MODES]
    gaussian = np.load(folder / "training.npz")
    saved = np.load(folder / "modal_training.npz")
    mixed = gaussian["states"]
    expected, mask = matched_releases(mixed[:, 0, 0], k, h)
    np.testing.assert_array_equal(mask, saved["mask"])
    modal = saved["states"]
    np.testing.assert_allclose(modal[:, 0, 0], expected, atol=1e-18)
    mixed[mask] = modal[mask]
    pairs = {ms: samples(mixed, d, k, 32, frames=ms * RATE // 1000) for ms in WINDOWS}
    return pairs, metrics(gaussian["i"], gaussian["j"]), mask


def checkpoint(folder, ms, loss, seed):
    if ms == 500 and loss == "L2":
        return folder / f"excitation-mixed-{seed}.npy"
    return folder / f"sobolev-{ms}-{loss}-{seed}.npy"


def train(folder):
    pairs, weights, _ = dataset(folder)
    magnitude = np.sqrt(np.mean(pairs[500][1] ** 2))
    for ms in WINDOWS:
        q, f = pairs[ms]
        for loss in LOSSES:
            if ms == 500 and loss == "L2":
                continue
            for seed in SEEDS:
                b, result = fit(
                    q,
                    f,
                    32,
                    1.0,
                    seed,
                    1200,
                    weights=weights[loss],
                    magnitude=magnitude,
                )
                print(
                    ms,
                    loss,
                    seed,
                    result.nit,
                    result.message,
                    np.sqrt(result.fun),
                    flush=True,
                )
                np.testing.assert_allclose(
                    error(
                        predict(b, q) * np.sqrt(weights[loss]),
                        f * np.sqrt(weights[loss]),
                    ),
                    np.sqrt(result.fun),
                    rtol=1e-8,
                )
                np.save(checkpoint(folder, ms, loss, seed), b)


def evaluate(folder):
    pairs, weights, mask = dataset(folder)
    model = np.load(folder / "model.npz")
    d, k, h = model["d"][:MODES], model["k"][:MODES], model["h"][:128, :MODES, :MODES]
    truth = cubic_tensor(h)
    states = trajectory(folder, 48, 128)
    cases = probes(folder, model)
    cases.pop("train")
    targets = {name: predict(h, q) for name, q in cases.items()}
    for ms in WINDOWS:
        q, f = pairs[ms]
        for loss in LOSSES:
            root = np.sqrt(weights[loss])
            power = (f**2 * weights[loss]).reshape(len(mask), -1)
            for seed in SEEDS:
                b = np.load(checkpoint(folder, ms, loss, seed))
                tensor = cubic_tensor(b)
                stats = dict(
                    ms=ms,
                    loss=loss,
                    seed=seed,
                    modal_share=power[mask].sum() / power.sum(),
                    upper_share=np.sum(q[:, 10:] ** 2) / np.sum(q**2),
                    target_error=error(f * root, predict(h, q) * root),
                    fit_error=error(predict(b, q) * root, f * root),
                    tensor=error(tensor, truth),
                    low_to_low=error(
                        tensor[:10, :10, :10, :10], truth[:10, :10, :10, :10]
                    ),
                    low_to_upper=error(
                        tensor[10:, :10, :10, :10], truth[10:, :10, :10, :10]
                    ),
                    cosine=np.vdot(tensor, truth)
                    / (np.linalg.norm(tensor) * np.linalg.norm(truth)),
                )
                for name, x in cases.items():
                    pred = predict(b, x)
                    stats[name] = error(pred, targets[name])
                    if name == "validation":
                        stats["upper_force"] = error(
                            pred[:, 10:], targets[name][:, 10:]
                        )
                        stats["lower_force"] = error(
                            pred[:, :10], targets[name][:, :10]
                        )
                forecast = simulate(d, k, b, states[:, 0, 0], 2, frames=4 * RATE)
                if not np.isfinite(forecast).all():
                    raise ValueError(f"Non-finite forecast {ms} {loss} {seed}")
                rows = []
                for idx, reference in enumerate(states):
                    row = dict(stats, centre=idx // 2, peak_mm=(0.25, 0.5)[idx % 2])
                    for label, start, stop in [
                        ("ms50", 1, 801),
                        ("early", 1, RATE),
                        ("late", RATE, 4 * RATE),
                    ]:
                        eq, ev = relative(
                            forecast[idx, start:stop], reference[start:stop]
                        )
                        row["q_" + label] = eq
                        row["v_" + label] = ev
                    rows.append(row)
                print(
                    ms,
                    loss,
                    seed,
                    stats["tensor"],
                    stats["validation"],
                    np.median([r["q_late"] for r in rows]),
                    flush=True,
                )
                yield from rows


def save(rows):
    with Path(__file__).with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.evaluate_only:
            train(args.folder)
        save(list(evaluate(args.folder)))
