"""Fit quartic potentials from clean modal states with known linear dynamics."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from benchmark.plate_modes import simulate
from benchmark.strang_plate import RATE, relative


MODES = 48
SCALE = 1e-4


def trajectory(folder, m, a):
    def load(n):
        return np.load(folder / f"{m}-{a}-{n}.npy", mmap_mode="r")

    return (4 * load(4) - load(2)) / 3


def samples(states, d, k, count=256, *, frames=RATE // 2):
    if not count + 8 <= frames <= states.shape[1]:
        raise ValueError("Window must allow distinct samples and centred differences")
    times = np.linspace(4, frames - 5, count, dtype=int)
    q, v = states[:, times, 0], states[:, times, 1]
    central = sum(
        c * (states[:, times + j, 1] - states[:, times - j, 1])
        for j, c in enumerate([4 / 5, -1 / 5, 4 / 105, -1 / 280], 1)
    )
    force = -RATE * central - v * d - q * k
    return q.reshape(-1, MODES), force.reshape(-1, MODES)


def predict(b, q):
    bq = np.einsum("rij,bj->bri", b, q, optimize=True)
    return np.einsum("bri,br->bi", bq, np.einsum("bri,bi->br", bq, q))


def fit(q, f, rank, mask, seed, iterations, *, weights=None, magnitude=None):
    if magnitude is None:
        magnitude = np.sqrt(np.mean(f**2))
    if weights is not None:
        weights = jnp.asarray(weights / np.mean(weights * (f / magnitude) ** 2))
    x = jnp.asarray(q / SCALE)
    target = jnp.asarray(f / magnitude)

    def loss(raw):
        b = mask * (raw + raw.transpose(0, 2, 1)) / 2
        bx = jnp.einsum("rij,bj->bri", b, x)
        estimate = jnp.einsum("bri,br->bi", bx, jnp.einsum("bri,bi->br", bx, x))
        squared = (estimate - target) ** 2
        return jnp.mean(squared if weights is None else weights * squared)

    objective = jax.jit(jax.value_and_grad(loss))
    initial = np.random.default_rng(seed).standard_normal(
        (rank, q.shape[1], q.shape[1])
    )
    initial *= 0.03 / rank**0.25

    def evaluate(flat):
        value, grad = objective(jnp.asarray(flat.reshape(initial.shape)))
        return float(value), np.asarray(grad).ravel()

    result = minimize(
        evaluate,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=iterations, ftol=1e-12, gtol=1e-9),
    )
    b = result.x.reshape(initial.shape)
    return mask * (b + b.transpose(0, 2, 1)) / 2 * np.sqrt(magnitude / SCALE**3), result


RANKS = {
    "pair": (0, 1, 4, 8),
    "symmetric": (1, 4, 8, 16),
    "diverse": (0, 1, 4, 8, 16, 32),
    "extended": (1, 16, 32),
}


def run(folder, setting, ranks=None):
    model = np.load(folder / "model.npz")
    d, k = model["d"][:MODES], model["k"][:MODES]
    states = trajectory(folder, 48, 128)
    if setting == "pair":
        train_q, train_f = samples(states[:4], d, k)
    else:
        training = np.load(folder / "training.npz")
        train_q, train_f = samples(training["states"], d, k, 32)
        parity = training["i"] % 2 + 2 * (training["j"] % 2)
        sectors = parity[:, None] ^ parity[None, :]
    validation = states[4:] if setting == "pair" else states
    val_q, val_f = samples(validation, d, k)
    rows = []
    iterations = 1200 if setting == "extended" else 400
    for rank in RANKS[setting] if ranks is None else ranks:
        for seed in [42] if setting == "pair" or rank == 0 else [42, 43, 44]:
            if rank:
                mask = (
                    (sectors == np.arange(rank)[:, None, None] % 4)
                    if setting == "symmetric"
                    else 1.0
                )
                b, result = fit(train_q, train_f, rank, mask, seed, iterations)
                print(setting, rank, seed, result.nit, result.message, flush=True)
                np.save(folder / f"{setting}-{seed}-fit{rank}.npy", b)
            else:
                b = np.zeros((1, MODES, MODES))

            def error(q, f):
                return np.linalg.norm(predict(b, q) - f) / np.linalg.norm(f)

            train_error = error(train_q, train_f)
            val_error = error(val_q, val_f)
            forecast = simulate(d, k, b, validation[:, 0, 0], 2, frames=4 * RATE)
            if not np.isfinite(forecast).all():
                raise ValueError(f"Non-finite rollout for rank {rank}")
            for idx, reference in enumerate(validation):
                row = dict(
                    seed=seed,
                    rank=rank,
                    iterations=result.nit if rank else 0,
                    centre=2 if setting == "pair" else idx // 2,
                    peak_mm=(0.25, 0.5)[idx % 2],
                    train_force=train_error,
                    validation_force=val_error,
                )
                for label, start, stop in [
                    ("ms50", 1, 801),
                    ("early", 1, RATE),
                    ("late", RATE, 4 * RATE),
                ]:
                    eq, ev = relative(forecast[idx, start:stop], reference[start:stop])
                    row["q_" + label] = eq
                    row["v_" + label] = ev
                rows.append(row)
            print(rank, seed, train_error, val_error, flush=True)
    output = Path(__file__).with_name(f"steel_fit_{setting}.csv")
    if ranks is not None and output.exists():
        with output.open() as stream:
            previous = [
                r for r in csv.DictReader(stream) if int(r["rank"]) not in ranks
            ]
        rows = previous + rows
    with output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("setting", choices=list(RANKS))
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.rank is not None and args.rank not in RANKS[args.setting]:
        parser.error("Rank unavailable for this setting")
    with jax.enable_x64():
        run(args.folder, args.setting, None if args.rank is None else (args.rank,))
