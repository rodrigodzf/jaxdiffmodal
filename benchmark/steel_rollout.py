"""Short rollout refinement from jointly reconstructed noisy training fields."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from benchmark.steel_channels import SPLITS, summarise
from benchmark.steel_energy import write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_holdout import noisy
from benchmark.steel_kinematic import smooth
from benchmark.steel_observation import grid_basis
from benchmark.steel_weak import evaluate
from benchmark.strang_plate import RATE
from jaxdiffmodal.time_integrators import solve_strang


STEPS = 32
STARTS = 8
ITERATIONS = 60


def windows(folder, draw, basis):
    train = np.load(folder / "training.npz")
    phi = grid_basis(train["i"], train["j"])
    rng = np.random.default_rng(draw)
    sampler = np.random.default_rng(124)
    batches = []
    for z in train["states"]:
        field = noisy(z @ phi.T, rng, 40)
        rms = np.sqrt(np.mean(field**2, axis=(0, 2)))
        states = smooth(field @ basis, rms[0] / rms[1])
        edges = np.linspace(16, len(z) - STEPS - 16, STARTS + 1, dtype=int)
        starts = sampler.integers(edges[:-1], edges[1:])
        batches.append(states[starts[:, None] + np.arange(STEPS + 1)])
    return np.concatenate(batches)


def decode(delta, k0, d0, b0):
    m = len(k0)
    ratio = jnp.exp(0.001 * delta[:m])
    k = k0 * ratio**2
    d = d0 * ratio * jnp.exp(0.1 * delta[m])
    b = b0
    if delta.size > m + 1:
        change = delta[m + 1 :].reshape(b0.shape)
        b = (
            b0
            + 0.01
            * jnp.sqrt(jnp.mean(b0**2))
            * (change + change.transpose(0, 2, 1))
            / 2
        )
    return k, d, b


def rollout(k, d, b, initial, steps):
    def single(z):
        def force(q):
            bq = b @ q
            return (bq @ q) @ bq

        _, q, v = solve_strang(d, k, 1 / RATE, steps + 1, force, z[0], z[1], substeps=2)
        return jnp.stack([q[1:], v[1:]], axis=1)

    return jax.vmap(single)(initial)


def loss(delta, k0, d0, b0, states):
    k, d, b = decode(delta, k0, d0, b0)
    pred = rollout(k, d, b, states[:, 0], states.shape[1] - 1)
    target = states[:, 1:]
    axes = (0, 1, 3)
    return 1e5 * jnp.mean(
        jnp.sum((pred - target) ** 2, axis=axes) / jnp.sum(target**2, axis=axes)
    )


objective = jax.jit(jax.value_and_grad(loss))


def fit(folder, draw, seeds, joint=True):
    src = folder / f"multiscale-40-{draw}"
    method = "rollout" if joint else "rollout-linear"
    out = folder / f"{method}-40-{draw}"
    out.mkdir(exist_ok=True)
    basis = np.load(src / "blind-basis.npy")
    np.save(out / "blind-basis.npy", basis)
    batches = windows(folder, draw, basis)
    for seed in seeds:
        model = np.load(src / f"blind-{seed}.npz")
        rotation = model["rotation"]
        states = jnp.asarray(batches @ rotation)
        params = tuple(jnp.asarray(model[name]) for name in ("k", "d", "b"))
        initial = np.zeros(len(params[0]) + 1 + (params[2].size if joint else 0))

        def value(delta):
            val, grad = objective(jnp.asarray(delta), *params, states)
            return float(val), np.asarray(grad)

        before = value(initial)[0]
        print(draw, seed, method, "before", before, flush=True)
        result = minimize(
            value,
            initial,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=ITERATIONS, ftol=1e-12, gtol=1e-9),
        )
        k, d, b = decode(jnp.asarray(result.x), *params)
        print(
            draw,
            seed,
            result.nit,
            result.fun,
            result.message,
            float(jnp.sqrt(k[0]) / (2 * jnp.pi)),
            flush=True,
        )
        if not np.isfinite(result.fun) or result.fun > before:
            raise ValueError(result)
        np.savez(
            out / f"blind-{seed}.npz",
            k=k,
            d=d,
            b=b,
            rotation=rotation,
            before=before,
            after=result.fun,
            steps=result.nit,
        )


def short_forecasts(folder):
    train = np.load(folder / "training.npz")
    phi = grid_basis(train["i"], train["j"])
    rows = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        starts = np.linspace(0, RATE // 2 - STEPS - 1, 64, dtype=int)
        segments = reference[:, starts[:, None] + np.arange(STEPS + 1)].reshape(
            -1, STEPS + 1, 2, 48
        )
        for method in ("multiscale", "rollout-linear", "rollout"):
            path = folder / f"{method}-40-{draw}"
            basis = np.load(path / "blind-basis.npy")
            for seed in seeds:
                model = np.load(path / f"blind-{seed}.npz")
                states = segments @ (phi.T @ basis @ model["rotation"])
                pred = rollout(
                    *(jnp.asarray(model[key]) for key in ("k", "d", "b")),
                    jnp.asarray(states[:, 0]),
                    STEPS,
                )
                target = states[:, 1:]
                axes = (0, 1, 3)
                q, v = np.sqrt(
                    np.sum((np.asarray(pred) - target) ** 2, axis=axes)
                    / np.sum(target**2, axis=axes)
                )
                rows.append(dict(split=split, method=method, seed=seed, q=q, v=v))
    write_table("rollout_short", rows)


def report(folder):
    short_forecasts(folder)
    rows = []
    summary = []
    changes = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        src = folder / f"multiscale-40-{draw}"
        for method in ("multiscale", "rollout-linear", "rollout"):
            path = folder / f"{method}-40-{draw}"
            np.testing.assert_array_equal(
                np.load(path / "blind-basis.npy"), np.load(src / "blind-basis.npy")
            )
            for seed in seeds:
                old = np.load(src / f"blind-{seed}.npz")
                new = np.load(path / f"blind-{seed}.npz")
                np.testing.assert_array_equal(new["rotation"], old["rotation"])
                if method == "rollout-linear":
                    np.testing.assert_array_equal(new["b"], old["b"])
                if method != "multiscale":
                    changes.append(
                        dict(
                            split=split,
                            method=method,
                            seed=seed,
                            iterations=int(new["steps"]),
                            initial_loss=float(new["before"]) / 1e5,
                            final_loss=float(new["after"]) / 1e5,
                            coupling_change=np.linalg.norm(new["b"] - old["b"])
                            / np.linalg.norm(old["b"]),
                            fundamental_change_hz=(
                                np.sqrt(new["k"][0]) - np.sqrt(old["k"][0])
                            )
                            / (2 * np.pi),
                        )
                    )
            group = evaluate(folder, path, reference, split, 40, draw, method, seeds)
            rows.extend(group)
            summary.append(
                dict(
                    split=split,
                    method=method,
                    seeds=len(seeds),
                    **summarise(group, seeds),
                )
            )
            print(summary[-1], flush=True)
    write_table("rollout", rows)
    write_table("rollout_summary", summary)
    write_table("rollout_changes", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for _, draw, seeds in SPLITS:
                for joint in (False, True):
                    fit(args.folder, draw, seeds, joint)
        report(args.folder)
