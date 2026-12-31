"""Late linear calibration, progressive coupling and joint rollout refinement."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from benchmark import steel_curriculum, steel_horizons
from benchmark.steel_energy import write_table
from benchmark.steel_replication import DRAWS, references, score, SEED, summary


SOURCE = "late-progressive"
REFINED = f"{SOURCE}-256"


def fit(folder, draw):
    steel_curriculum.fit(folder, draw, late_progressive=True)
    steel_horizons.fit(folder, draw, (SEED,), 256, source=SOURCE)


def validate(folder, draw):
    src = folder / f"{SOURCE}-40-{draw}"
    out = folder / f"{REFINED}-40-{draw}"
    init = np.load(src / "linear.npz")
    late = np.load(folder / f"late-40-{draw}" / "linear.npz")
    for key in ("eta_quiet", "quiet", "levels"):
        np.testing.assert_allclose(init[key], late[key], rtol=1e-10, atol=1e-10)
    fitted = np.load(out / f"blind-{SEED}.npz")
    original = np.load(src / f"blind-{SEED}.npz")
    np.testing.assert_array_equal(original["rotation"], fitted["rotation"])
    weak, roll = fitted["after"] / fitted["before"]
    return dict(
        draw=draw, iterations=int(fitted["steps"]), weak_ratio=weak, rollout_ratio=roll
    )


def report(folder):
    refs = references(folder)
    audio = []
    fields = []
    changes = []
    for draw in DRAWS:
        changes.append(validate(folder, draw))
        for method in (SOURCE, REFINED):
            a, f = score(folder, refs, draw, method, fixed_rotation=False)
            audio.extend(a)
            fields.extend(f)
    save(audio, fields, changes)


def comparison(current):
    methods = ("multiscale", "late", "progressive", SOURCE, "hybrid256", REFINED)
    results = list(current)
    for study, selected in [
        ("replication", ("multiscale", "hybrid256")),
        ("curriculum", ("late", "progressive")),
    ]:
        with (
            Path(__file__)
            .with_name(f"steel_energy_{study}_summary.csv")
            .open() as stream
        ):
            results.extend(r for r in csv.DictReader(stream) if r["method"] in selected)
    metrics = (
        "spectral_error",
        "attack_error",
        "high_error",
        "level_mae_db",
        "peak_median_cents",
        "q_early",
        "q_late",
        "v_late",
    )
    rows = []
    for peak in ("all", 0.25, 0.5):
        for metric in metrics:

            def values(method):
                group = [
                    r
                    for r in results
                    if r["method"] == method and str(r["peak_mm"]) == str(peak)
                ]
                ordered = sorted(group, key=lambda r: int(r["draw"]))
                if tuple(int(r["draw"]) for r in ordered) != DRAWS:
                    raise ValueError((method, peak))
                return np.array([float(r[metric]) for r in ordered])

            baseline = values("hybrid256")
            for method in methods:
                vals = values(method)
                rows.append(
                    dict(
                        peak_mm=peak,
                        metric=metric,
                        method=method,
                        median=np.median(vals),
                        minimum=vals.min(),
                        maximum=vals.max(),
                        wins_over_hybrid256=np.sum(vals < baseline),
                        median_paired_change=np.median(vals - baseline),
                    )
                )
    return rows


def save(audio, fields, changes):
    write_table("combined_audio", audio)
    write_table("combined_fields", fields)
    write_table("combined_changes", changes)
    current = summary(audio, fields, DRAWS, (SOURCE, REFINED))
    write_table("combined_summary", current)
    write_table("combined_comparison", comparison(current))


def listening(folder):
    import json

    from benchmark.plate_modes import simulate
    from benchmark.steel_audio import listening_example, PICKUPS
    from benchmark.strang_plate import RATE

    _, reference, phi = references(folder)
    i, j = PICKUPS[0]
    pickup = (i - 1) * 16 + j - 1
    clips = [reference[:, :, 1] @ phi[pickup]]
    for method in ("hybrid256", REFINED, SOURCE):
        path = folder / f"{method}-40-{DRAWS[0]}"
        model = np.load(path / f"blind-{SEED}.npz")
        shapes = np.load(path / "blind-basis.npy") @ model["rotation"]
        initial = reference[:, 0, 0] @ (shapes.T @ phi).T
        pred = simulate(model["d"], model["k"], model["b"], initial, 2, frames=4 * RATE)
        clips.append(pred[:, :, 1] @ shapes[pickup])
    examples = [
        listening_example(
            signals, f"Position {idx // 2 + 1} · {(0.25, 0.5)[idx % 2]} mm"
        )
        for idx, signals in enumerate(np.stack(clips, axis=1))
    ]
    template = Path(__file__).with_name("steel_audio.html").read_text()
    template = (
        template.replace(">256 steps<", ">Curriculum + 256<")
        .replace(">512 steps<", ">Curriculum only<")
        .replace(">Multiscale<", ">Original 256<")
        .replace("Seed 42,", f"Noise draw {DRAWS[0]}, seed 42,")
    )
    (folder / "combined-listening.html").write_text(
        template.replace("__EXAMPLES__", json.dumps(examples))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            for draw in DRAWS:
                fit(args.folder, draw)
        report(args.folder)
        listening(args.folder)
