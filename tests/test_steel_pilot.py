"""Regression tests for the clean steel plate pilot."""

import jax
import numpy as np

from benchmark.steel_fit import fit, MODES, predict, samples
from benchmark.steel_plate import release_states
from benchmark.strang_plate import RATE
from jaxdiffmodal.ftm import PlateParameters


def test_force_inference_from_analytic_signal():
    time = np.arange(RATE // 2) / RATE
    omega = 2 * np.pi * 100
    q = np.sin(time * omega)
    v = omega * np.cos(time * omega)
    states = np.broadcast_to(
        np.stack((q, v), axis=-1)[None, :, :, None], (1, len(q), 2, MODES)
    )
    sample_q, force = samples(states, 0.0, 0.25 * omega**2, 32)
    np.testing.assert_allclose(force, 0.75 * omega**2 * sample_q, atol=2e-6)


def test_potential_units_and_symmetry():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(64, MODES)) * 1e-4
    b = rng.normal(size=(2, MODES, MODES)) * 1e5
    b = (b + b.transpose(0, 2, 1)) / 2
    target = predict(b, q)
    with jax.enable_x64():
        estimated, result = fit(q, target, 2, 1.0, 42, 8)
    np.testing.assert_allclose(estimated, estimated.transpose(0, 2, 1))
    np.testing.assert_allclose(
        result.fun,
        np.sum((predict(estimated, q) - target) ** 2) / np.sum(target**2),
        rtol=1e-10,
    )
    np.testing.assert_allclose(predict(estimated, 2 * q), 8 * predict(estimated, q))


def test_releases_are_nested_and_peak_normalised():
    plate = PlateParameters.steel()
    i = np.repeat([1, 2], 5)
    j = np.tile(np.arange(1, 6), 2)
    centres = [(0.3, 0.4), (0.45, 0.6)]
    peaks = [0.25, 0.5]
    q = release_states(plate, i, j, centres, peaks, 48)
    refined = release_states(plate, i, j, centres, peaks, 128)
    np.testing.assert_array_equal(q, refined[:, :48])
    np.testing.assert_array_equal(refined[:, 10:], 0)
    sx = np.sin(np.pi * np.linspace(0, 1, 101)[:, None] * i)
    sy = np.sin(np.pi * np.linspace(0, 1, 151)[:, None] * j)
    peak_mm = [1e3 * np.max(abs((sx * state[:10]) @ sy.T)) for state in q]
    np.testing.assert_allclose(peak_mm, peaks * len(centres))


def test_cubic_tensor_is_invariant_to_form_rotations():
    from benchmark.steel_coupling import cubic_tensor

    rng = np.random.default_rng(42)
    raw = rng.normal(size=(5, 7, 7))
    forms = (raw + raw.transpose(0, 2, 1)) / 2
    tensor = cubic_tensor(forms)
    rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    rotated = np.einsum("ab,bij->aij", rotation, forms)
    np.testing.assert_allclose(cubic_tensor(rotated), tensor, atol=1e-13)
    for axis in (1, 2, 3):
        np.testing.assert_allclose(tensor, tensor.swapaxes(0, axis), atol=1e-13)
    q = rng.normal(size=(20, 7))
    force = np.einsum("ijkl,nj,nk,nl->ni", tensor, q, q, q)
    np.testing.assert_allclose(force, predict(forms, q), atol=1e-12)


def test_modal_releases_match_total_energy_and_preserve_pairs():
    from benchmark.steel_excitation import matched_releases

    rng = np.random.default_rng(42)
    initial = rng.normal(size=(32, 6))
    k = np.arange(1, 7) ** 2
    raw = rng.normal(size=(4, 6, 6))
    h = raw + raw.transpose(0, 2, 1)
    modal, mask = matched_releases(initial, k, h)

    def energy(x):
        return 0.5 * np.sum(k * x * x) + 0.25 * np.sum(((h @ x) @ x) ** 2)

    for x, y in zip(initial, modal, strict=True):
        np.testing.assert_allclose(energy(x), energy(y), rtol=1e-12)
    assert mask.sum() == 16
    np.testing.assert_array_equal(mask[::2], mask[1::2])
    unit = modal / np.linalg.norm(modal, axis=1, keepdims=True)
    np.testing.assert_allclose(unit[::2], unit[1::2])


def test_sobolev_force_objective_and_scaling():
    from benchmark.steel_sobolev import metrics

    i = np.arange(1, MODES + 1)
    j = np.ones_like(i)
    lam = (np.pi * i / 0.2) ** 2 + (np.pi / 0.3) ** 2
    weights = metrics(i, j)
    np.testing.assert_array_equal(weights["L2"], np.ones(MODES))
    np.testing.assert_allclose(weights["H1"], 1 + lam)
    np.testing.assert_allclose(weights["H2"], 1 + lam + lam**2)
    rng = np.random.default_rng(42)
    q = rng.normal(size=(64, MODES)) * 1e-4
    f = rng.normal(size=q.shape)
    with jax.enable_x64():
        for w in weights.values():
            b, result = fit(q, f, 2, 1.0, 42, 4, weights=w, magnitude=2.5)
            expected = np.sum(w * (predict(b, q) - f) ** 2) / np.sum(w * f**2)
            np.testing.assert_allclose(result.fun, expected, rtol=1e-10)


def test_early_sampling_uses_only_requested_frames():
    z = np.zeros((1, RATE // 2, 2, MODES))
    frames = RATE // 20
    z[0, :, 0] = np.arange(len(z[0]))[:, None]
    z[:, frames:] = np.nan
    q, f = samples(z, 0, 0, 32, frames=frames)
    assert np.isfinite(f).all()
    np.testing.assert_array_equal(q[:, 0], np.linspace(4, frames - 5, 32, dtype=int))


def test_cubic_gram_matches_explicit_feature_spectrum():
    from benchmark.steel_spectrum import spectrum

    q = np.random.default_rng(42).normal(size=(12, 5))
    explicit = np.einsum("ni,nj,nk->nijk", q, q, q).reshape(len(q), -1)
    np.testing.assert_allclose(
        spectrum(q), np.linalg.svd(explicit, compute_uv=False), rtol=1e-10
    )


def test_velocity_pod_and_energy_use_training_power():
    from benchmark.steel_energy import energy_share
    from benchmark.steel_observation import grid_basis, snapshot_pod

    z = np.zeros((1, 3, 2, 3))
    z[0, :, 1] = np.diag([2.0, 1.0, 3.0])
    z[0, 0, 0, 0] = 1.0
    np.testing.assert_allclose(
        energy_share(z, np.array([2.0, 1.0, 1.0])), np.array([6, 1, 9]) / 16
    )
    basis = grid_basis(np.array([1, 1, 2]), np.array([1, 2, 1]))
    estimated = snapshot_pod([z[0, :, 1] @ basis.T])
    np.testing.assert_allclose(
        abs(estimated[:, :3].T @ basis), np.eye(3)[[2, 0, 1]], atol=1e-12
    )


def test_reduced_fit_keeps_selected_dimension():
    rng = np.random.default_rng(43)
    q = rng.normal(size=(24, 8)) * 1e-4
    f = rng.normal(size=q.shape)
    with jax.enable_x64():
        b, result = fit(q, f, 4, 1.0, 42, 4)
    assert b.shape == (4, 8, 8)
    np.testing.assert_allclose(
        result.fun, np.sum((predict(b, q) - f) ** 2) / np.sum(f**2)
    )
