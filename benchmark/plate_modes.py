"""Spatial refinement of the rectangular plate at fixed physical excitation."""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmark.strang_plate import (
    CENTRES,
    damping_term_simple,
    gaussian_projection,
    plate_eigenvalues,
    plate_wavenumbers,
    PlateParameters,
    RATE,
    select_modes_from_eigenvalues,
    solve_strang,
    stiffness_term,
)
from jaxdiffmodal import coupling


COUNTS = (10, 24, 48, 64, 87)
STRESSES = (10, 32, 64, 96, 128)
PEAKS = (0.25, 0.5, 1.0)
FRAMES = RATE // 20 + 1


def tensor(p, i, j, basis):
    count = {10: 10, 16: 128, 18: 160, 20: 200, 24: 256}[basis]
    h = coupling.compute_coupling_matrix(
        count, len(i), p.l1, p.l2, i, j, basis_size=basis
    )[1]
    np.testing.assert_allclose(h, h.swapaxes(1, 2), atol=1e-8)
    return h * np.sqrt(p.E * p.l1 * p.l2 / (8 * p.rho))


def setup():
    p = PlateParameters()
    wn = plate_wavenumbers(20, 20, p.l1, p.l2)
    i, j, lam, _ = select_modes_from_eigenvalues(plate_eigenvalues(*wn), COUNTS[-1])
    k = np.asarray(stiffness_term(p, lam))
    d = np.asarray(damping_term_simple(np.sqrt(k)))
    releases = []
    for cx, cy in CENTRES:
        q = gaussian_projection(p, i, j, cx, cy)
        releases.extend(q * peak * 0.001 for peak in PEAKS)
    return p, i, j, d, k, np.stack(releases)


def simulate(d, k, h, initial, n, frames=FRAMES):
    @jax.jit
    def run(h, initial):
        def force(q):
            hq = h @ q
            return (hq @ q) @ hq

        def single(q):
            _, u, v = solve_strang(
                jnp.asarray(d), jnp.asarray(k), 1 / RATE, frames, force, q, substeps=n
            )
            return jnp.stack([u, v], axis=1)

        return jax.vmap(single)(initial)

    return np.asarray(run(h, initial))


def configurations():
    yield 10, [(10, 10)], [(10, 10)]
    yield (
        16,
        [(m, 128) for m in COUNTS] + [(87, a) for a in STRESSES[:-1]],
        [(87, 128), (48, 128), (24, 128), (10, 128), (87, 64)],
    )
    yield 18, [(87, 128), (87, 160)], []
    yield 20, [(87, 128), (87, 200)], []
    yield (
        24,
        [(87, 128), (87, 192), (87, 256)],
        [(87, 256), (48, 128), (48, 192), (64, 256)],
    )


def rollouts(d, k, h, initial, tight):
    def integrate(n):
        return simulate(d, k, h, initial, n)

    coarse = integrate(2)
    fine = integrate(4)
    yield "R2/4", (4 * fine - coarse) / 3
    if tight:
        yield "R4/8", (4 * integrate(8) - fine) / 3


def generate():
    from benchmark.strang_plate import system

    p, i, j, d, k, q = setup()
    _, k0, h0, releases = system()
    np.testing.assert_allclose(k0, k[:10])
    np.testing.assert_allclose(
        abs(tensor(p, i[:10], j[:10], 10)[:10]), abs(h0), atol=1e-4
    )
    limited = np.zeros_like(q)
    limited[:, :10] = releases.reshape(3, 4, 10)[:, 1:].reshape(-1, 10)
    for basis, full_pairs, limited_pairs in configurations():
        h = tensor(p, i, j, basis)
        for label, initial, pairs in [
            ("Gaussian", q, full_pairs),
            ("limited", limited, limited_pairs),
        ]:
            for m, a in pairs:
                print(label, basis, m, a, flush=True)
                selected = h0 if basis == 10 and label == "limited" else h[:a, :m, :m]
                assert selected.shape == (a, m, m)
                tight = (basis, m, a) == (16, 87, 128) or (
                    label == "Gaussian" and (basis, m, a) == (24, 87, 256)
                )
                for method, y in rollouts(
                    d[:m], k[:m], selected, initial[:, :m], tight
                ):
                    if not np.isfinite(y).all():
                        raise ValueError((label, basis, m, a))
                    yield (label, basis, m, a, method), y


def score(data):
    for (label, basis, m, a, method), y in data.items():
        references = (
            [(16, 128), (24, 256)] if basis in (10, 16, 18, 20) else [(24, 256)]
        )
        for b, r in references:
            target = data[label, b, 87, r, "R2/4"]
            pred = np.pad(y, ((0, 0), (0, 0), (0, 0), (0, 87 - m)))
            for steps in (16, FRAMES - 1):
                for modes in (10, 87):
                    obs = np.s_[:, 1 : steps + 1, :, :modes]
                    error = np.sqrt(
                        np.sum((pred[obs] - target[obs]) ** 2, axis=(1, 3))
                        / np.sum(target[obs] ** 2, axis=(1, 3))
                    )
                    for idx, (eq, ev) in enumerate(error):
                        yield dict(
                            release=label,
                            basis=basis,
                            transverse=m,
                            airy=a,
                            method=method,
                            ref_basis=b,
                            ref_airy=r,
                            steps=steps,
                            observed=modes,
                            centre=idx // 3,
                            peak_mm=PEAKS[idx % 3],
                            q_relative=eq,
                            v_relative=ev,
                        )


def save(data):
    rows = list(score(data))
    with Path(__file__).with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with jax.enable_x64():
        save(dict(generate()))
