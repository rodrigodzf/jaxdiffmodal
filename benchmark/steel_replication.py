"""Cross new training measurement draws with a fixed set of unseen releases."""

import argparse
from pathlib import Path

import jax
import numpy as np

from benchmark import steel_horizons, steel_multiscale
from benchmark.plate_modes import simulate
from benchmark.steel_audio import METHODS, metrics, PICKUPS
from benchmark.steel_energy import write_table
from benchmark.steel_holdout import grid_relative, noisy, POSITIONS
from benchmark.steel_observation import grid_basis, snapshot_pod
from benchmark.steel_plate import release_states
from benchmark.strang_plate import CENTRES, RATE
from jaxdiffmodal.ftm import PlateParameters


DRAWS = (28101, 28102, 28103, 28104, 28105)
SEED = 42
PEAKS = (0.25, 0.5)
N_CENTRES = 12


def positions(training):
    old = np.vstack(
        [
            training,
            CENTRES,
            POSITIONS,
            np.random.default_rng(9521).uniform(0.2, 0.8, (3, 2)),
        ]
    )
    probes = np.random.default_rng(20261230).uniform(0.2, 0.8, (512, 2))
    selected = []
    for p in np.random.default_rng(28100).uniform(0.2, 0.8, (10000, 2)):
        others = np.vstack([old, *selected])
        if np.min(np.linalg.norm(others - p, axis=1)) < 0.055:
            continue
        if np.min(np.linalg.norm(abs(others - 0.5) - abs(p - 0.5), axis=1)) < 0.025:
            continue
        if np.min(np.linalg.norm(abs(probes - 0.5) - abs(p - 0.5), axis=1)) < 0.001:
            continue
        selected.append(p)
        if len(selected) == N_CENTRES:
            return np.array(selected)
    raise RuntimeError("Too few separated positions")


def generate(folder):
    t = np.load(folder / "training.npz")
    model = np.load(folder / "model.npz")
    centres = positions(t["centres"])
    print(centres, flush=True)
    initial = release_states(
        PlateParameters.steel(), t["i"], t["j"], centres, PEAKS, 48
    )
    args = model["d"][:48], model["k"][:48], model["h"][:128, :48, :48]
    np.save(folder / "replication-centres.npy", centres)
    for block, states in enumerate(np.split(initial, 4)):
        coarse = simulate(*args, states, 2, frames=4 * RATE)
        fine = simulate(*args, states, 4, frames=4 * RATE)
        reference = (4 * fine - coarse) / 3
        if not np.isfinite(reference).all():
            raise ValueError(block)
        np.save(folder / f"replication-ref-{block}.npy", reference)
        print("reference", block, flush=True)


def fit(folder, draw):
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    rng = np.random.default_rng(draw)
    basis = snapshot_pod(noisy(z @ phi.T, rng, 40)[:, 1] for z in t["states"])[:, :24]
    path = folder / f"joint-40-{draw}"
    path.mkdir(exist_ok=True)
    np.save(path / "blind-basis.npy", basis)
    steel_multiscale.fit(folder, draw, (SEED,))
    for horizon in steel_horizons.HORIZONS:
        steel_horizons.fit(folder, draw, (SEED,), horizon)


def references(folder):
    t = np.load(folder / "training.npz")
    centres = positions(t["centres"])
    np.testing.assert_array_equal(centres, np.load(folder / "replication-centres.npy"))
    states = np.concatenate(
        [
            np.load(folder / f"replication-ref-{block}.npy", mmap_mode="r")
            for block in range(4)
        ]
    )
    expected = release_states(
        PlateParameters.steel(), t["i"], t["j"], centres, PEAKS, 48
    )
    np.testing.assert_allclose(states[:, 0, 0], expected, atol=1e-14)
    np.testing.assert_array_equal(states[:, 0, 1], 0.0)
    return centres, states, grid_basis(t["i"], t["j"])


def score(folder, refs, draw, method, *, fixed_rotation=True):
    centres, states, phi = refs
    indices = [(i - 1) * 16 + j - 1 for i, j in PICKUPS]
    path = folder / f"{method}-40-{draw}"
    model = np.load(path / f"blind-{SEED}.npz")
    basis = np.load(path / "blind-basis.npy")
    src = folder / f"multiscale-40-{draw}"
    np.testing.assert_array_equal(basis, np.load(src / "blind-basis.npy"))
    if fixed_rotation:
        np.testing.assert_array_equal(
            model["rotation"], np.load(src / f"blind-{SEED}.npz")["rotation"]
        )
    shapes = basis @ model["rotation"]
    rotation = shapes.T @ phi
    pred = simulate(
        model["d"],
        model["k"],
        model["b"],
        states[:, 0, 0] @ rotation.T,
        2,
        frames=4 * RATE,
    )
    if not np.isfinite(pred).all():
        raise ValueError((draw, method))
    audio = []
    fields = []
    for idx, (test, target) in enumerate(zip(pred, states, strict=True)):
        centre = idx // len(PEAKS)
        cx, cy = centres[centre]
        common = dict(
            draw=draw,
            method=method,
            centre=centre + 1,
            cx=cx,
            cy=cy,
            peak_mm=PEAKS[idx % len(PEAKS)],
        )
        row = common.copy()
        for label, start, stop in (("early", 1, RATE), ("late", RATE, 4 * RATE)):
            row["q_" + label], row["v_" + label] = grid_relative(
                test[start:stop], target[start:stop], rotation
            )
        fields.append(row)
        a = target[:, 1] @ phi[indices].T
        b = test[:, 1] @ shapes[indices].T
        for j, (x, y) in enumerate(PICKUPS):
            audio.append(dict(**common, x=x, y=y, **metrics(a[:, j], b[:, j])))
    print(
        draw,
        method,
        "spectral and late displacement (%)",
        100 * np.median([r["spectral_error"] for r in audio]),
        100 * np.median([r["q_late"] for r in fields]),
        flush=True,
    )
    return audio, fields


AUDIO = (
    "spectral_error",
    "cosine",
    "peak_median_cents",
    "peak_within_10",
    "level_mae_db",
    "attack_error",
    "high_error",
    "high_fraction",
    "late_error",
)
FIELD = ("q_early", "v_early", "q_late", "v_late")


def summary(audio, fields, draws=DRAWS, methods=METHODS):
    result = []
    for method in methods:
        for draw in draws:
            for peak in ("all", *PEAKS):
                row = dict(method=method, draw=draw, peak_mm=peak)
                for data, keys, count in [
                    (audio, AUDIO, len(PICKUPS)),
                    (fields, FIELD, 1),
                ]:
                    group = [
                        r
                        for r in data
                        if r["draw"] == draw
                        and r["method"] == method
                        and (peak == "all" or r["peak_mm"] == peak)
                    ]
                    if len(group) != N_CENTRES * count * (
                        len(PEAKS) if peak == "all" else 1
                    ):
                        raise ValueError((method, draw, peak))
                    for key in keys:
                        row[key] = np.median([r[key] for r in group])
                result.append(row)
    return result


def by_position(audio, fields):
    rows = []
    for method in METHODS:
        for centre in range(1, N_CENTRES + 1):
            row = dict(method=method, centre=centre)
            for data, keys in ((audio, AUDIO), (fields, FIELD)):
                group = [
                    r
                    for r in data
                    if r["method"] == method and int(r["centre"]) == centre
                ]
                row.update(cx=group[0]["cx"], cy=group[0]["cy"])
                for key in keys:
                    row[key] = np.median([float(r[key]) for r in group])
            rows.append(row)
    return rows


def paired_stats(audio, fields, by_draw):
    sites = by_position(audio, fields)
    write_table("replication_positions", sites)
    rows = []
    for key in (
        "spectral_error",
        "level_mae_db",
        "peak_median_cents",
        "attack_error",
        "high_error",
        "q_early",
        "q_late",
        "v_late",
    ):
        data = audio if key in AUDIO else fields
        for method in METHODS:

            def vector(source, label):
                return np.array(
                    [
                        float(r[key])
                        for r in source
                        if r["method"] == label and r.get("peak_mm", "all") == "all"
                    ]
                )

            draws = vector(by_draw, method)
            positions = vector(sites, method)
            assert len(draws) == len(DRAWS) and len(positions) == N_CENTRES
            details = [float(r[key]) for r in data if r["method"] == method]
            rows.append(
                dict(
                    metric=key,
                    method=method,
                    median=np.median(draws),
                    min_draw=draws.min(),
                    max_draw=draws.max(),
                    min_position=positions.min(),
                    max_position=positions.max(),
                    pooled_p90=np.quantile(details, 0.9),
                    draws_better_than_baseline=sum(draws < vector(by_draw, METHODS[0])),
                    positions_better_than_baseline=sum(
                        positions < vector(sites, METHODS[0])
                    ),
                )
            )
    write_table("replication_comparison", rows)


def report(folder):
    refs = references(folder)
    audio = []
    fields = []
    for draw in DRAWS:
        for method in METHODS:
            a, f = score(folder, refs, draw, method)
            audio.extend(a)
            fields.extend(f)
    write_table("replication_audio", audio)
    write_table("replication_fields", fields)
    by_draw = summary(audio, fields)
    write_table("replication_summary", by_draw)
    paired_stats(audio, fields, by_draw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            generate(args.folder)
            for draw in DRAWS:
                fit(args.folder, draw)
        report(args.folder)
