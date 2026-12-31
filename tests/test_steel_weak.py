"""Discrete weak plate equations including the two end windows."""

import numpy as np

from benchmark.steel_fit import predict
from benchmark.steel_weak import weak_samples
from benchmark.strang_plate import RATE


def test_windowed_residual_matches_average_of_full_equations():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(64, 2, 4))
    b = rng.normal(size=(3, 4, 4))
    b = b + b.transpose(0, 2, 1)
    k, d = rng.random((2, 4))
    q, v, y, samples, weights = weak_samples(z, count=5)
    force = predict(b, samples.reshape(-1, 4)).reshape(samples.shape)
    actual = y - q * k - v * d - np.einsum("nt,ntm->nm", weights, force)
    t = np.arange(4, len(z) - 4)
    acceleration = RATE * sum(
        c * (z[t + j, 1] - z[t - j, 1])
        for j, c in enumerate([4 / 5, -1 / 5, 4 / 105, -1 / 280], 1)
    )
    residual = -acceleration - z[t, 0] * k - z[t, 1] * d - predict(b, z[t, 0])
    for row, centre in enumerate(np.linspace(4, len(z) - 5, 5, dtype=int)):
        w = np.where(abs(t - centre) < 6, 1 + np.cos(np.pi * (t - centre) / 6), 0)
        np.testing.assert_allclose(
            actual[row], np.average(residual, axis=0, weights=w), atol=1e-10
        )


def test_velocity_noise_reduction():
    rng = np.random.default_rng(44)
    z = rng.normal(size=(8000, 2, 24))
    raw = weak_samples(z, radius=1)[2]
    averaged = weak_samples(z)[2]
    assert averaged.std() < 0.2 * raw.std()


def test_channel_ablation_preserves_matched_noise_across_releases():
    from benchmark.steel_weak import corrupt

    rngs = {key: np.random.default_rng(8150) for key in ("q", "v", "both")}
    field = np.random.default_rng(22).normal(size=(20, 2, 12))
    original = field.copy()
    for _ in range(2):
        data = {key: corrupt(field, rng, 40, key) for key, rng in rngs.items()}
        for idx, key in enumerate(("q", "v")):
            np.testing.assert_array_equal(data[key][:, idx], data["both"][:, idx])
            np.testing.assert_array_equal(data[key][:, 1 - idx], original[:, 1 - idx])
            assert not np.array_equal(data[key][:, idx], original[:, idx])
    np.testing.assert_array_equal(field, original)
