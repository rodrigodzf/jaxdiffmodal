"""Refine noisy plate models with balanced multiscale and rollout losses."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from benchmark.steel_blind import cubic_average
from benchmark.steel_channels import SPLITS, summarise
from benchmark.steel_energy import write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_holdout import noisy
from benchmark.steel_kinematic import smooth
from benchmark.steel_multiscale import combine
from benchmark.steel_observation import grid_basis
from benchmark.steel_rollout import decode, ITERATIONS, STARTS
from benchmark.steel_weak import evaluate, weak_samples
from benchmark.steel_windows import RADII
from benchmark.strang_plate import RATE


HORIZONS = (256, 512)


def prepare(folder, draw, basis):
    train = np.load(folder / "training.npz")
    phi = grid_basis(train["i"], train["j"])
    rng = np.random.default_rng(draw)
    sampler = np.random.default_rng(124)
    groups = {r: [] for r in RADII}
    batches = []
    for z in train["states"]:
        field = noisy(z @ phi.T, rng, 40)
        rms = np.sqrt(np.mean(field**2, axis=(0, 2)))
        states = smooth(field @ basis, rms[0] / rms[1])
        for r in RADII:
            groups[r].append(weak_samples(states, radius=r))
        edges = np.linspace(16, len(z) - max(HORIZONS) - 16, STARTS + 1, dtype=int)
        starts = sampler.integers(edges[:-1], edges[1:])
        batches.append(states[starts[:, None] + np.arange(max(HORIZONS) + 1)])
    arrays, scales = combine(
        [tuple(map(np.concatenate, zip(*g, strict=True))) for g in groups.values()]
    )
    np.testing.assert_allclose(
        scales, np.load(folder / f"multiscale-40-{draw}" / "scales.npy")
    )
    return np.concatenate(batches), arrays


def forecast(k, d, b, initial, steps):
    # Carry the next half kick through the step boundary to reuse each force.
    h = 0.5 / RATE
    w = jnp.sqrt(k - (d / 2) ** 2)
    decay = jnp.exp(-d * h / 2)
    s = decay * jnp.sin(w * h) / w
    c = decay * jnp.cos(w * h)
    a, e = c + s * d / 2, c - s * d / 2
    forms = b.reshape(-1, len(k))

    def kick(q):
        bq = (q @ forms.T).reshape(len(q), len(b), len(k))
        return (h / 2) * jnp.sum(
            jnp.sum(bq * q[:, None], axis=-1, keepdims=True) * bq, axis=1
        )

    def advance(q, v):
        q, v = a * q + s * v, -k * s * q + e * v
        half = kick(q)
        return q, v - half, half

    def step(state, _):
        q, v, half = advance(*state)
        q, v, half = advance(q, v - half)
        return (q, v - half), jnp.stack([q, v], axis=1)

    q, v = initial[:, 0], initial[:, 1]
    _, result = jax.lax.scan(step, (q, v - kick(q)), None, length=steps)
    return result.swapaxes(0, 1)


def make_loss(arrays):
    q, v, y, x, weights = arrays
    q, v, y = map(jnp.asarray, (q, v, y))
    average = cubic_average(x, weights)

    def losses(delta, params, states, rotation):
        k, d, b = decode(delta, *params)
        residual = (
            y @ rotation
            - (q @ rotation) * k
            - (v @ rotation) * d
            - average(rotation @ b @ rotation.T) @ rotation
        )
        pred = forecast(k, d, b, states[:, 0], states.shape[1] - 1)
        target = states[:, 1:]
        axes = (0, 1, 3)
        rollout = jnp.mean(
            jnp.sum((pred - target) ** 2, axis=axes) / jnp.sum(target**2, axis=axes)
        )
        return jnp.stack([jnp.mean(residual**2), rollout])

    def combined(delta, params, states, rotation, normalisers):
        terms = losses(delta, params, states, rotation)
        return jnp.mean(terms / normalisers), terms

    return jax.jit(jax.value_and_grad(combined, has_aux=True))


def fit(folder, draw, seeds, horizon, *, source="multiscale"):
    src = folder / f"{source}-40-{draw}"
    label = f"hybrid{horizon}" if source == "multiscale" else f"{source}-{horizon}"
    out = folder / f"{label}-40-{draw}"
    out.mkdir(exist_ok=True)
    basis = np.load(src / "blind-basis.npy")
    np.save(out / "blind-basis.npy", basis)
    windows, arrays = prepare(folder, draw, basis)
    objective = make_loss(arrays)
    for seed in seeds:
        model = np.load(src / f"blind-{seed}.npz")
        rotation = model["rotation"]
        states = jnp.asarray(windows[:, : horizon + 1] @ rotation)
        params = tuple(jnp.asarray(model[key]) for key in ("k", "d", "b"))
        initial = np.zeros(len(params[0]) + 1 + params[2].size)

        def run(x, scales):
            return objective(
                jnp.asarray(x), params, states, jnp.asarray(rotation), scales
            )

        (_, before), _ = run(initial, jnp.ones(2))
        print(draw, horizon, seed, "initial", before, flush=True)

        def value(x):
            (val, _), grad = run(x, before)
            return float(val), np.asarray(grad)

        result = minimize(
            value,
            initial,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=ITERATIONS, ftol=1e-12, gtol=1e-9),
        )
        (_, after), _ = run(result.x, before)
        print(
            draw, horizon, seed, result.nit, result.message, after / before, flush=True
        )
        if not np.isfinite(result.fun) or result.fun > 1.000001:
            raise ValueError(result)
        k, d, b = decode(jnp.asarray(result.x), *params)
        np.savez(
            out / f"blind-{seed}.npz",
            k=k,
            d=d,
            b=b,
            rotation=rotation,
            before=before,
            after=after,
            steps=result.nit,
        )


def restart_errors(reference, rotation, model):
    starts = np.linspace(0, RATE // 2 - max(HORIZONS) - 1, 32, dtype=int)
    indices = starts[:, None] + np.arange(max(HORIZONS) + 1)
    states = (reference[:, indices] @ rotation).reshape(
        -1, max(HORIZONS) + 1, 2, len(model["k"])
    )
    params = tuple(jnp.asarray(model[key]) for key in ("k", "d", "b"))
    pred = np.asarray(forecast(*params, jnp.asarray(states[:, 0]), max(HORIZONS)))
    metrics = {}
    for steps in HORIZONS:
        target = states[:, 1 : steps + 1]
        axes = (0, 1, 3)
        q, v = np.sqrt(
            np.sum((pred[:, :steps] - target) ** 2, axis=axes)
            / np.sum(target**2, axis=axes)
        )
        metrics[f"q_{steps}"] = q
        metrics[f"v_{steps}"] = v
    return metrics


def score(folder, split, draw, seeds, reference, method):
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    src = folder / f"multiscale-40-{draw}"
    path = folder / f"{method}-40-{draw}"
    basis = np.load(src / "blind-basis.npy")
    np.testing.assert_array_equal(np.load(path / "blind-basis.npy"), basis)
    diagnostics = []
    for seed in seeds:
        model = np.load(path / f"blind-{seed}.npz")
        base = np.load(src / f"blind-{seed}.npz")
        np.testing.assert_array_equal(model["rotation"], base["rotation"])
        errors = restart_errors(reference, phi.T @ basis @ model["rotation"], model)
        change = {}
        if method != "multiscale":
            weak, roll = model["after"] / model["before"]
            change = dict(
                iterations=int(model["steps"]), weak_ratio=weak, rollout_ratio=roll
            )
        diagnostics.append(
            dict(
                split=split,
                method=method,
                seed=seed,
                iterations=0,
                weak_ratio=1.0,
                rollout_ratio="",
                **errors,
            )
            | change
        )
    group = evaluate(folder, path, reference, split, 40, draw, method, seeds)
    summary = dict(
        split=split, method=method, seeds=len(seeds), **summarise(group, seeds)
    )
    print(summary, flush=True)
    return group, summary, diagnostics


def report(folder):
    rows = []
    summary = []
    changes = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        for method in ("multiscale", "hybrid256", "hybrid512"):
            group, result, diagnostics = score(
                folder, split, draw, seeds, reference, method
            )
            rows.extend(group)
            summary.append(result)
            changes.extend(diagnostics)
    write_table("horizons", rows)
    write_table("horizons_summary", summary)
    write_table("horizons_diagnostics", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for horizon in HORIZONS:
                for _, draw, seeds in SPLITS:
                    fit(args.folder, draw, seeds, horizon)
        report(args.folder)
