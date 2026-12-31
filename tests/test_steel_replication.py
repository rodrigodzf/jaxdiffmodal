"""Checks for separation and pairing in the new noisy plate evaluation."""

import numpy as np
import pytest

from benchmark.steel_replication import (
    AUDIO,
    CENTRES,
    DRAWS,
    FIELD,
    METHODS,
    N_CENTRES,
    PEAKS,
    PICKUPS,
    POSITIONS,
    positions,
    summary,
)


def test_separated_positions_and_reflections():
    training = np.random.default_rng(2026).uniform(0.2, 0.8, (16, 2))
    old = np.vstack(
        [
            training,
            CENTRES,
            POSITIONS,
            np.random.default_rng(9521).uniform(0.2, 0.8, (3, 2)),
        ]
    )
    new = positions(training)
    assert new.shape == (N_CENTRES, 2)
    assert np.all((new >= 0.2) & (new <= 0.8))
    for index, p in enumerate(new):
        others = np.vstack([old, new[:index]])
        assert np.min(np.linalg.norm(others - p, axis=1)) >= 0.055
        assert np.min(np.linalg.norm(abs(others - 0.5) - abs(p - 0.5), axis=1)) >= 0.025
    assert len(set(DRAWS)) == len(DRAWS)
    assert not set(DRAWS).intersection({8150, 9522})


def test_per_draw_and_per_amplitude_summary():
    audio = []
    fields = []
    for draw in DRAWS[:2]:
        for method in METHODS:
            for peak in PEAKS:
                for centre in range(N_CENTRES):
                    meta = dict(
                        draw=draw, method=method, centre=centre + 1, peak_mm=peak
                    )
                    fields.append(dict(**meta, **dict.fromkeys(FIELD, peak)))
                    for x, y in PICKUPS:
                        audio.append(
                            dict(**meta, x=x, y=y, **dict.fromkeys(AUDIO, draw))
                        )
    rows = summary(audio, fields, DRAWS[:2])
    assert len(rows) == len(METHODS) * 2 * (len(PEAKS) + 1)
    for row in rows:
        assert row["spectral_error"] == row["draw"]
        assert row["q_late"] == (
            np.median(PEAKS) if row["peak_mm"] == "all" else row["peak_mm"]
        )
    with pytest.raises(ValueError):
        summary(audio[:-1], fields, DRAWS[:2])
