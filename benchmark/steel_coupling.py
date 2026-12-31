"""Compare the effective cubic maps of the learnt and simulated steel plates."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmark.steel_fit import MODES, predict, RANKS, samples, trajectory
from benchmark.steel_plate import release_states
from jaxdiffmodal.ftm import PlateParameters


def cubic_tensor(forms):
    """Return T such that force_i = sum T_ijkl q_j q_k q_l."""
    np.testing.assert_allclose(forms, forms.swapaxes(1, 2), atol=1e-8)
    pairs = forms.reshape(len(forms), -1)
    g = (pairs.T @ pairs).reshape((forms.shape[1],) * 4)
    return (g + g.swapaxes(1, 2) + g.swapaxes(1, 3)) / 3


def error(estimate, reference):
    return np.linalg.norm(estimate - reference) / np.linalg.norm(reference)


def directions(rng, n, active):
    q = np.zeros((n, MODES))
    q[:, :active] = rng.standard_normal((n, active))
    return q * 1e-4 / np.linalg.norm(q, axis=1, keepdims=True)


def probes(folder, model):
    training = np.load(folder / "training.npz")
    d, k = model["d"][:MODES], model["k"][:MODES]
    train = samples(training["states"], d, k, 32)[0]
    val = samples(trajectory(folder, 48, 128), d, k)[0]
    rng = np.random.default_rng(20261230)
    centres = rng.uniform(0.2, 0.8, (512, 2))
    releases = release_states(
        PlateParameters.steel(), training["i"], training["j"], centres, (0.5,), MODES
    )
    print(
        "Training displacement power above mode ten",
        np.sum(train[:, 10:] ** 2) / np.sum(train**2),
    )
    low = directions(rng, 2048, 10)
    full = directions(rng, 2048, MODES)
    return dict(
        train=train,
        validation=val,
        gaussians=releases,
        low_random=low,
        full_random=full,
        energy_random=full * np.sqrt(k[0] / k),
    )


def audit(folder):
    model = np.load(folder / "model.npz")
    h = model["h"][:128, :MODES, :MODES]
    truth = cubic_tensor(h)
    cases = probes(folder, model)
    targets = {name: predict(h, q) for name, q in cases.items()}
    norm = np.linalg.norm(truth)
    print(
        "Tensor squared norm in first ten input modes",
        np.sum(truth[:, :10, :10, :10] ** 2) / norm**2,
    )
    rows = []

    def record(setting, rank, seed, b):
        t = cubic_tensor(b)
        row = dict(
            setting=setting,
            rank=rank,
            seed=seed,
            tensor=error(t, truth),
            tensor_cosine=np.vdot(t, truth) / (np.linalg.norm(t) * norm),
            norm_ratio=np.linalg.norm(t) / norm,
            low_tensor=error(t[:, :10, :10, :10], truth[:, :10, :10, :10]),
            low_to_low=error(t[:10, :10, :10, :10], truth[:10, :10, :10, :10]),
            low_to_upper=error(t[10:, :10, :10, :10], truth[10:, :10, :10, :10]),
        )
        for name, q in cases.items():
            row[name] = error(predict(b, q), targets[name])
        rows.append(row)

    for setting in ("diverse", "extended", "symmetric"):
        for rank in RANKS[setting]:
            if rank:
                for seed in (42, 43, 44):
                    b = np.load(folder / f"{setting}-{seed}-fit{rank}.npy")
                    assert b.shape == (rank, MODES, MODES)
                    record(setting, rank, seed, b)
    _, s, v = np.linalg.svd(h.reshape(len(h), -1), full_matrices=False)
    for rank in (16, 32, 128):
        record("svd", rank, "", (s[:rank, None] * v[:rank]).reshape(rank, MODES, MODES))
    for setting, rank in dict.fromkeys((r["setting"], r["rank"]) for r in rows):
        group = [r for r in rows if r["setting"] == setting and r["rank"] == rank]
        print(
            setting,
            rank,
            {
                k: round(float(np.median([r[k] for r in group])), 6)
                for k in list(group[0])[3:]
            },
        )
    with Path(__file__).with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
