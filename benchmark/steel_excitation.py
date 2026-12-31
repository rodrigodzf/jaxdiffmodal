"""Matched-energy excitation sweep on the steel plate."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_coupling import cubic_tensor, error, probes
from benchmark.steel_fit import fit, MODES, predict, samples, trajectory
from benchmark.strang_plate import RATE, relative


def potential(q, k, h):
    linear = 0.5 * np.sum(k * q**2, axis=1)
    stress = np.einsum("bi,rij,bj->br", q, h, q, optimize=True)
    return linear, 0.25 * np.sum(stress**2, axis=1)


def matched_releases(initial, k, h):
    rng = np.random.default_rng(20261231)
    directions = rng.standard_normal((len(initial) // 2, len(k))) / np.sqrt(k)
    directions = np.repeat(directions, 2, axis=0)
    target = sum(potential(initial, k, h))
    a, b = potential(directions, k, h)
    scale2 = 2 * target / (a + np.sqrt(a * a + 4 * b * target))
    modal = directions * np.sqrt(scale2[:, None])
    np.testing.assert_allclose(sum(potential(modal, k, h)), target, rtol=1e-12)
    mask = np.repeat(rng.permutation(len(initial) // 2) < len(initial) // 4, 2)
    return modal, mask


def generate(folder):
    model = np.load(folder / "model.npz")
    d, k, h = model["d"][:MODES], model["k"][:MODES], model["h"][:128, :MODES, :MODES]
    initial = np.load(folder / "training.npz")["states"][:, 0, 0]
    q, mask = matched_releases(initial, k, h)

    def run(n):
        return simulate(d, k, h, q, n, frames=RATE // 2)

    states = (4 * run(4) - run(2)) / 3
    np.testing.assert_allclose(states[:, 0, 0], q, atol=1e-18)
    np.testing.assert_array_equal(states[:, 0, 1], 0)
    assert np.isfinite(states).all()
    np.savez(folder / "modal_training.npz", states=states, mask=mask)
    x, f = samples(states, d, k, 32)
    print("Modal inferred force error", error(f, predict(h, x)), flush=True)


def data(folder, model):
    gauss = np.load(folder / "training.npz")["states"]
    saved = np.load(folder / "modal_training.npz")
    modal, mask = saved["states"], saved["mask"]
    d, k = model["d"][:MODES], model["k"][:MODES]
    h = model["h"][:128, :MODES, :MODES]
    expected, selected = matched_releases(gauss[:, 0, 0], k, h)
    np.testing.assert_allclose(modal[:, 0, 0], expected, atol=1e-18)
    np.testing.assert_array_equal(mask, selected)
    mixed = gauss.copy()
    mixed[mask] = modal[mask]
    return {
        key: samples(z, d, k, 32)
        for key, z in [("modal", modal), ("mixed", mixed), ("gaussian", gauss)]
    }


def checkpoint(folder, setting, seed):
    if setting == "gaussian":
        return folder / f"extended-{seed}-fit32.npy"
    return folder / f"excitation-{setting}-{seed}.npy"


def train(folder):
    pairs = data(folder, np.load(folder / "model.npz"))
    for seed in (42, 43, 44):
        for setting in ("modal", "mixed"):
            x, f = pairs[setting]
            b, result = fit(x, f, 32, 1.0, seed, 1200)
            print(
                setting,
                seed,
                result.nit,
                result.message,
                np.sqrt(result.fun),
                flush=True,
            )
            np.save(checkpoint(folder, setting, seed), b)


def evaluate(folder):
    model = np.load(folder / "model.npz")
    d, k, h = model["d"][:MODES], model["k"][:MODES], model["h"][:128, :MODES, :MODES]
    truth = cubic_tensor(h)
    pairs = data(folder, model)
    mask = np.load(folder / "modal_training.npz")["mask"]
    mixed_targets = pairs["mixed"][1].reshape(len(mask), -1)
    print(
        "Modal share of mixed target power",
        np.sum(mixed_targets[mask] ** 2) / np.sum(mixed_targets**2),
    )
    states = trajectory(folder, 48, 128)
    cases = probes(folder, model)
    cases["gaussian_training"] = cases.pop("train")
    targets = {name: predict(h, q) for name, q in cases.items()}
    rows = []
    for setting, (x, f) in pairs.items():
        upper_share = np.sum(x[:, 10:] ** 2) / np.sum(x**2)
        inference = error(f, predict(h, x))
        for seed in (42, 43, 44):
            b = np.load(checkpoint(folder, setting, seed))
            t = cubic_tensor(b)
            metrics = dict(
                setting=setting,
                seed=seed,
                upper_share=upper_share,
                inference=inference,
                training=error(predict(b, x), f),
                tensor=error(t, truth),
                low_tensor=error(t[:, :10, :10, :10], truth[:, :10, :10, :10]),
                low_to_low=error(t[:10, :10, :10, :10], truth[:10, :10, :10, :10]),
                low_to_upper=error(t[10:, :10, :10, :10], truth[10:, :10, :10, :10]),
                cosine=np.vdot(t, truth) / (np.linalg.norm(t) * np.linalg.norm(truth)),
                norm_ratio=np.linalg.norm(t) / np.linalg.norm(truth),
            )
            for name, q in cases.items():
                metrics[name] = error(predict(b, q), targets[name])
            forecast = simulate(d, k, b, states[:, 0, 0], 2, frames=4 * RATE)
            if not np.isfinite(forecast).all():
                raise ValueError(f"Non-finite rollout for {setting} seed {seed}")
            for idx, reference in enumerate(states):
                row = dict(metrics, centre=idx // 2, peak_mm=(0.25, 0.5)[idx % 2])
                for label, start, stop in [
                    ("ms50", 1, 801),
                    ("early", 1, RATE),
                    ("late", RATE, 4 * RATE),
                ]:
                    eq, ev = relative(forecast[idx, start:stop], reference[start:stop])
                    row["q_" + label] = eq
                    row["v_" + label] = ev
                rows.append(row)
            print(
                setting,
                seed,
                metrics["tensor"],
                metrics["validation"],
                np.median([r["q_late"] for r in rows[-6:]]),
                flush=True,
            )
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
            generate(args.folder)
            train(args.folder)
        evaluate(args.folder)
