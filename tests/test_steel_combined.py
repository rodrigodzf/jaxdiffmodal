"""Checks for the combined curriculum and rollout experiment."""

from pathlib import Path

import numpy as np

from benchmark import steel_combined as run


def test_refinement_starts_from_late_progressive_fit(monkeypatch):
    calls = []

    def curriculum(folder, draw, *, late_progressive):
        calls.append(("initial", draw, late_progressive))

    def refine(folder, draw, seeds, horizon, *, source):
        calls.append((source, draw, seeds, horizon))

    monkeypatch.setattr(run.steel_curriculum, "fit", curriculum)
    monkeypatch.setattr(run.steel_horizons, "fit", refine)
    run.fit(Path("."), 28101)
    assert calls == [("initial", 28101, True), ("late-progressive", 28101, (42,), 256)]


def test_matched_late_and_rotation_check(tmp_path):
    for method in ("late", run.SOURCE, run.REFINED):
        p = tmp_path / f"{method}-40-28101"
        p.mkdir()
        np.savez(
            p / "linear.npz", eta_quiet=0.003, quiet=np.eye(2), levels=np.arange(4)
        )
        np.savez(
            p / "blind-42.npz",
            rotation=np.eye(2),
            steps=60,
            before=np.array([1.0, 2.0]),
            after=np.array([1.1, 1.0]),
        )
    assert run.validate(tmp_path, 28101)["rollout_ratio"] == 0.5
    np.savez(p / "blind-42.npz", rotation=-np.eye(2))
    with np.testing.assert_raises(AssertionError):
        run.validate(tmp_path, 28101)
