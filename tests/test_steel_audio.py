"""Checks for spectral comparisons and calibrated listening clips."""

import base64
import io

import numpy as np
from scipy.io import wavfile

from benchmark.steel_audio import encode, metrics, RATE, strongest


def test_polarity_and_gain():
    x = np.random.default_rng(42).standard_normal(RATE * 4)
    result = metrics(x, -0.5 * x)
    np.testing.assert_allclose(result["cosine"], 1)
    np.testing.assert_allclose(result["spectral_error"], 0.5)
    np.testing.assert_allclose(result["level_mae_db"], 20 * np.log10(2))
    np.testing.assert_allclose(result["peak_median_cents"], 0, atol=1e-8)


def test_tone_and_audio_encoding():
    x = 0.25 * np.sin(2 * np.pi * 249.27 * np.arange(4 * RATE) / RATE)
    np.testing.assert_allclose(strongest(x), 249.27, atol=0.005)
    rate, data = wavfile.read(io.BytesIO(base64.b64decode(encode(x))))
    assert rate == RATE
    np.testing.assert_allclose(data / 32767, x, atol=1 / 32767)
