"""Check the shared multiscale objective against individual residuals."""

import jax
import numpy as np

from benchmark.steel_blind import cubic_average
from benchmark.steel_fit import predict
from benchmark.steel_multiscale import combine, RADII
from benchmark.steel_weak import weak_samples


def test_equal_normalised_residuals():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(500, 2, 5))
    groups = [weak_samples(z, radius=r) for r in RADII]
    k, d = rng.normal(size=(2, 5, 5))
    b = rng.normal(size=(4, 5, 5))
    b += b.transpose(0, 2, 1).copy()
    with jax.enable_x64():
        (q, v, y, x, w), scales = combine(groups)
        residual = y - q @ k - v @ d - cubic_average(x, w)(b)
    expected = []
    for (q, v, y, x, w), scale in zip(groups, scales, strict=True):
        force = predict(b, x.reshape(-1, 5)).reshape(x.shape)
        avg = np.einsum("nt,ntm->nm", w, force)
        expected.append((y - q @ k - v @ d - avg) / scale)
    np.testing.assert_allclose(
        np.asarray(residual) / scales[1],
        np.concatenate(expected),
        rtol=1e-12,
        atol=1e-11,
    )
