"""Amplitude curricula for the multiscale weak plate estimator."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from benchmark.steel_blind import cubic_average, linear_solver
from benchmark.steel_energy import write_table
from benchmark.steel_fit import predict, SCALE
from benchmark.steel_holdout import noisy
from benchmark.steel_kinematic import smooth
from benchmark.steel_multiscale import combine
from benchmark.steel_observation import grid_basis
from benchmark.steel_replication import DRAWS, references, score, SEED, summary
from benchmark.steel_weak import weak_samples
from benchmark.steel_windows import RADII
from benchmark.strang_plate import RATE


def amplitudes(states):
    centres = np.linspace(4, len(states) - 5, 32, dtype=int)
    width = RATE // 40
    starts = np.clip(centres - width // 2, 0, len(states) - width)
    power = np.sum(states[:, 0] ** 2, axis=1)
    return np.sqrt([power[i : i + width].mean() for i in starts])


def prepare(folder, draw, basis):
    train = np.load(folder / "training.npz")
    phi = grid_basis(train["i"], train["j"])
    rng = np.random.default_rng(draw)
    groups = {r: [] for r in RADII}
    levels = []
    for z in train["states"]:
        field = noisy(z @ phi.T, rng, 40)
        rms = np.sqrt(np.mean(field**2, axis=(0, 2)))
        states = smooth(field @ basis, rms[0] / rms[1])
        levels.extend(amplitudes(states))
        for r in RADII:
            groups[r].append(weak_samples(states, radius=r))
    arrays, scales = combine(
        [tuple(map(np.concatenate, zip(*g, strict=True))) for g in groups.values()]
    )
    np.testing.assert_allclose(
        scales, np.load(folder / f"multiscale-40-{draw}" / "scales.npy")
    )
    return arrays, np.array(levels)


def selection(levels, late):
    quiet = levels <= np.quantile(levels, 0.25)
    if late:
        quiet = np.tile(np.arange(32) >= 24, len(levels) // 32)
    return quiet, levels <= np.quantile(levels, 0.625)


def fit(folder, draw, *, late=False, restart=False, late_progressive=False):
    if late_progressive:
        if restart:
            raise ValueError("The restart control uses all samples")
        late = True
    basis = np.load(folder / f"multiscale-40-{draw}" / "blind-basis.npy")
    arrays, levels = prepare(folder, draw, basis)
    q, v, y, x, weights = arrays
    first, middle = selection(levels, late)
    quiet = np.tile(first, len(RADII))
    intermediate = np.tile(middle, len(RADII))
    q, v, y = map(jnp.asarray, (q, v, y))
    solve = linear_solver(q, v)
    k0, eta0, residual = solve(y)
    k1, eta1, _ = linear_solver(q[quiet], v[quiet])(y[quiet])
    print(draw, "linear", np.linalg.eigvalsh(k1)[:2], eta1, flush=True)
    if np.min(np.linalg.eigvalsh(k1)) <= 0:
        raise ValueError("Indefinite quiet stiffness")
    root, axes = jnp.linalg.eigh(k1)
    fixed = y - q @ k1 - eta1 * ((v @ axes) * jnp.sqrt(root)) @ axes.T
    magnitude = jnp.sqrt(jnp.mean(residual**2))
    average = cubic_average(x / SCALE, weights)
    shape = (32, q.shape[1], q.shape[1])

    def model(raw, mask, frozen):
        b = (raw + raw.transpose(0, 2, 1)) / 2
        force = magnitude * average(b)
        if frozen:
            error = fixed - force
            k, eta = k1, eta1
        else:
            k, eta, error = solve(y - force)
        loss = jnp.sum(mask * jnp.mean((error / magnitude) ** 2, axis=1)) / mask.sum()
        return loss, (k, eta, b * jnp.sqrt(magnitude / SCALE**3))

    objective = jax.jit(jax.value_and_grad(model, has_aux=True), static_argnums=2)
    full = np.ones(len(q))
    methods = ("late",) if late else ("jump", "progressive")
    if late_progressive:
        methods = ("late-progressive",)
    for method in ("restart",) if restart else methods:
        out = folder / f"{method}-40-{draw}"
        out.mkdir(exist_ok=True)
        np.save(out / "blind-basis.npy", basis)
        np.savez(
            out / "linear.npz",
            full=k0,
            quiet=k1,
            eta_full=eta0,
            eta_quiet=eta1,
            levels=levels,
        )
        raw = (
            np.random.default_rng(SEED).standard_normal(shape) * 0.03 / shape[0] ** 0.25
        )
        for n, mask, frozen in [
            (
                150,
                intermediate if method in ("progressive", "late-progressive") else full,
                not restart,
            ),
            (150, full, not restart),
            (900, full, False),
        ]:
            active = jnp.asarray(mask, dtype=jnp.float64)

            def value(flat):
                (val, _), grad = objective(
                    jnp.asarray(flat.reshape(shape)), active, frozen
                )
                return float(val), np.asarray(grad).ravel()

            result = minimize(
                value,
                raw.ravel(),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=n, ftol=1e-12, gtol=1e-9),
            )
            raw = result.x.reshape(shape)
            print(draw, method, result.nit, result.fun, flush=True)
        loss, (k, eta, b) = model(jnp.asarray(raw), jnp.asarray(full), False)
        w, e = np.linalg.eigh(k)
        if not np.all(w > 0):
            raise ValueError(w)
        np.savez(
            out / f"blind-{SEED}.npz",
            k=w,
            d=eta * np.sqrt(w),
            rotation=e,
            b=e.T @ np.asarray(b) @ e,
            loss=loss,
        )


METHODS = ("multiscale", "restart", "late", "jump", "progressive")


def diagnostics(folder):
    train = np.load(folder / "training.npz")
    model = np.load(folder / "model.npz")
    phi = grid_basis(train["i"], train["j"])
    gt = np.sqrt(model["k"][:48]) / (2 * np.pi)
    z = train["states"]
    centres = np.linspace(4, z.shape[1] - 5, 32, dtype=int)
    q = z[:, centres, 0].reshape(-1, 48)
    force = predict(model["h"][:128, :48, :48], q)
    linear = q * model["k"][:48]
    results = []
    for draw in DRAWS:
        src = folder / f"multiscale-40-{draw}"
        basis = np.load(src / "blind-basis.npy")
        for method in ("all-linear", "late-linear", "quiet-linear", *METHODS):
            mask = np.ones(len(q), dtype=bool)
            if method.endswith("-linear"):
                late = method == "late-linear"
                key = "full" if method == "all-linear" else "quiet"
                saved = np.load(
                    folder / f"{'late' if late else 'jump'}-40-{draw}" / "linear.npz"
                )
                if key == "quiet":
                    mask = selection(saved["levels"], late)[0]
                k, rotation = np.linalg.eigh(saved[key])
                eta = saved["eta_" + key].item()
            else:
                saved = np.load(folder / f"{method}-40-{draw}" / "blind-42.npz")
                k, rotation = saved["k"], saved["rotation"]
                eta = saved["d"][0] / np.sqrt(k[0])
            mac = (rotation.T @ basis.T @ phi) ** 2
            i, j = linear_sum_assignment(-mac)
            estimates = np.sqrt(k[i]) / (2 * np.pi)
            errors = abs(estimates - gt[j])
            results.append(
                dict(
                    draw=draw,
                    method=method,
                    nonlinear_ratio=np.linalg.norm(force[mask])
                    / np.linalg.norm(linear[mask]),
                    fundamental_hz=estimates[j == 0].item(),
                    eta=eta,
                    top10_error_hz=np.median(errors[j < 10]),
                    high_error_hz=np.median(errors[gt[j] > 500]),
                    median_mac=np.median(mac[i, j]),
                )
            )
    write_table("curriculum_diagnostics", results)


def report(folder):
    refs = references(folder)
    audio = []
    fields = []
    for draw in DRAWS:
        for method in METHODS:
            a, f = score(folder, refs, draw, method, fixed_rotation=False)
            audio.extend(a)
            fields.extend(f)
    write_table("curriculum_summary", summary(audio, fields, DRAWS, METHODS))
    write_table("curriculum_audio", audio)
    write_table("curriculum_fields", fields)
    diagnostics(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for draw in DRAWS:
                fit(args.folder, draw)
                fit(args.folder, draw, late=True)
                fit(args.folder, draw, restart=True)
        report(args.folder)
