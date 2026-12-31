"""Joint identification of a reduced plate from clean grid observations."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from benchmark.plate_modes import simulate
from benchmark.steel_energy import SEEDS, write_table
from benchmark.steel_fit import SCALE, trajectory
from benchmark.steel_observation import grid_basis, snapshot_pod
from benchmark.strang_plate import RATE, relative


def observations(fields, count=32, modes=24):
    basis = snapshot_pod(a[:, 1] for a in fields())[:, :modes]
    times = np.linspace(4, RATE // 2 - 5, count, dtype=int)
    batches = []
    for field in fields():
        z = field @ basis
        y = -RATE * sum(
            c * (z[times + j, 1] - z[times - j, 1])
            for j, c in enumerate([4 / 5, -1 / 5, 4 / 105, -1 / 280], 1)
        )
        batches.append((z[times, 0], z[times, 1], y))
    return basis, tuple(map(np.concatenate, zip(*batches, strict=True)))


def linear_solver(q, v):
    values, u = jnp.linalg.eigh(q.T @ q)

    def stiffness(r):
        cross = q.T @ r
        return u @ ((u.T @ (cross + cross.T) @ u) / (values[:, None] + values)) @ u.T

    def solve(y):
        k = stiffness(y)
        residual = y - q @ k
        for _ in range(3):
            w, e = jnp.linalg.eigh(k)
            drag = ((v @ e) * jnp.sqrt(jnp.maximum(w, 1.0))) @ e.T
            correction = stiffness(drag)
            direction = drag - q @ correction
            eta = jnp.maximum(
                0.0, jnp.sum(direction * residual) / jnp.sum(direction**2)
            )
            k = stiffness(y) - eta * correction
        return k, eta, residual - eta * direction

    return solve


def cubic_average(samples, weights):
    """Contract each symmetric cubic monomial with the window once."""
    from itertools import combinations_with_replacement

    n, _, m = samples.shape
    triples = np.array(list(combinations_with_replacement(range(m), 3)))
    i, j, k = triples.T
    multiplicity = np.where(i == k, 1.0, np.where((i == j) | (j == k), 3.0, 6.0))
    moments = np.empty((n, len(i)))
    for start in range(0, n, 32):
        block = slice(start, start + 32)
        x = samples[block]
        moments[block] = np.einsum(
            "nt,ntp->np", weights[block], x[:, :, i] * x[:, :, j] * x[:, :, k]
        )
    features = jnp.asarray(moments * (multiplicity / 3))

    def average(b):
        tensor = jnp.einsum("rai,rjk->aijk", b, b)
        coefficients = tensor[:, i, j, k] + tensor[:, j, i, k] + tensor[:, k, i, j]
        return features @ coefficients.T

    return average


def identify(data, folder, *, windows=None, seeds=SEEDS):
    q, v, y = map(jnp.asarray, data)
    solve = linear_solver(q, v)
    k, eta, residual = solve(y)
    magnitude = jnp.sqrt(jnp.mean(residual**2))
    compressed = windows is not None and windows[0].shape[1] > 11
    if compressed:
        average = cubic_average(windows[0] / SCALE, windows[1])
    elif windows is None:
        x = q / SCALE
    else:
        samples, weights = map(jnp.asarray, windows)
        x = samples.reshape(-1, q.shape[1]) / SCALE
    shape = (32, q.shape[1], q.shape[1])

    def model(raw):
        b = (raw + raw.transpose(0, 2, 1)) / 2
        if compressed:
            force = average(b)
        else:
            bx = jnp.einsum("rij,bj->bri", b, x)
            force = jnp.einsum("bri,br->bi", bx, jnp.einsum("bri,bi->br", bx, x))
            if windows is not None:
                force = jnp.einsum("nt,ntm->nm", weights, force.reshape(samples.shape))
        k, eta, error = solve(y - magnitude * force)
        return jnp.mean((error / magnitude) ** 2), (
            k,
            eta,
            b * jnp.sqrt(magnitude / SCALE**3),
        )

    objective = jax.jit(jax.value_and_grad(model, has_aux=True))

    def evaluate(flat):
        (loss, _), grad = objective(jnp.asarray(flat.reshape(shape)))
        return float(loss), np.asarray(grad).ravel()

    for seed in (0, *seeds):
        raw = np.zeros(shape)
        steps = 0
        if seed:
            raw = (
                np.random.default_rng(seed).standard_normal(shape)
                * 0.03
                / shape[0] ** 0.25
            )
            result = minimize(
                evaluate,
                raw.ravel(),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=1200, ftol=1e-12, gtol=1e-9),
            )
            raw = result.x.reshape(shape)
            steps = result.nit
            print(seed, result.message, flush=True)
        loss, (k, eta, b) = model(jnp.asarray(raw))
        w, e = np.linalg.eigh(k)
        if not np.all(w > 0):
            raise ValueError(w)
        print(seed, float(loss), float(eta), np.sqrt(w[:3]) / (2 * np.pi), flush=True)
        np.savez(
            folder / f"blind-{seed}.npz",
            k=w,
            d=eta * np.sqrt(w),
            rotation=e,
            b=e.T @ np.asarray(b) @ e,
            loss=loss,
            steps=steps,
        )


def score(folder):
    training = np.load(folder / "training.npz")
    phi = grid_basis(training["i"], training["j"])
    basis = np.load(folder / "blind-basis.npy")
    actual = np.load(folder / "model.npz")
    k = actual["k"][:48]
    reference = trajectory(folder, 48, 128)
    rows = []
    modes = []
    for seed in (0, *SEEDS):
        model = np.load(folder / f"blind-{seed}.npz")
        rot = phi.T @ basis @ model["rotation"]
        matched, indices = linear_sum_assignment(-(rot.T**2))
        for i, j in zip(matched, indices, strict=True):
            cluster = np.isclose(k, k[j], rtol=1e-10)
            modes.append(
                dict(
                    seed=seed,
                    mode=j + 1,
                    mac=rot[j, i] ** 2,
                    cluster_mac=np.sum(rot[cluster, i] ** 2),
                    true_hz=np.sqrt(k[j]) / (2 * np.pi),
                    hz=np.sqrt(model["k"][i]) / (2 * np.pi),
                    true_d=actual["d"][j],
                    d=model["d"][i],
                )
            )
        variants = (
            {"joint": model["b"], "no_cubic": np.zeros_like(model["b"])}
            if seed
            else {"linear": model["b"]}
        )
        for kind, b in variants.items():
            pred = simulate(
                model["d"], model["k"], b, reference[:, 0, 0] @ rot, 2, frames=4 * RATE
            )
            if not np.isfinite(pred).all():
                raise ValueError(seed)
            for idx, (test, target) in enumerate(zip(pred, reference, strict=True)):
                row = dict(
                    kind=kind, seed=seed, centre=idx // 2, peak_mm=(0.25, 0.5)[idx % 2]
                )
                full = test @ rot.T
                for label, start, stop in [
                    ("ms50", 1, 801),
                    ("early", 1, RATE),
                    ("late", RATE, 4 * RATE),
                ]:
                    row["q_" + label], row["v_" + label] = relative(
                        full[start:stop], target[start:stop]
                    )
                rows.append(row)
            print(
                kind,
                seed,
                np.median([list(r.values())[4:] for r in rows[-6:]], axis=0) * 100,
            )
    write_table("blind", rows)
    write_table("blind_modes", modes)


def run(folder):
    training = np.load(folder / "training.npz")
    phi = grid_basis(training["i"], training["j"])
    z = training["states"]
    basis, data = observations(lambda: (a @ phi.T for a in z))
    np.save(folder / "blind-basis.npy", basis)
    identify(data, folder)
    score(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    with jax.enable_x64():
        run(parser.parse_args().folder)
