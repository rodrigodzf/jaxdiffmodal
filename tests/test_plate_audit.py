"""Independent checks for the rectangular von Kármán benchmarks."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from benchmark.plate_modes import setup
from benchmark.strang_plate import CENTRES, PEAKS, system
from jaxdiffmodal import coupling
from jaxdiffmodal.time_integrators import make_vk_nl_fn


def test_nonlinear_force_against_static_stress_solve():
    """Solve the weak Airy equation in the original, nonorthogonal coordinates."""
    lx, ly = 0.2, 0.3
    basis = 3
    i = np.array([1, 1, 2, 3])
    j = np.array([1, 2, 1, 2])
    h = coupling.compute_coupling_matrix(
        basis**2, len(i), lx, ly, i, j, basis_size=basis
    )[1]
    k, _ = coupling.assemble_K_and_M(basis, lx, ly)
    x, w = np.polynomial.legendre.leggauss(52)
    t = (x + 1) / 2
    weights = np.outer(w, w) * lx * ly / 4
    trial = np.array([coupling._basis(m, t, 1) for m in range(basis)])
    psi = np.array([np.outer(a, b) for a in trial for b in trial])
    phi = np.array(
        [
            np.outer(np.sin(a * np.pi * t), np.sin(b * np.pi * t))
            for a, b in zip(i, j, strict=True)
        ]
    )
    xx = -((np.pi * i[:, None, None] / lx) ** 2) * phi
    yy = -((np.pi * j[:, None, None] / ly) ** 2) * phi
    xy = np.array(
        [
            np.pi**2
            * a
            * b
            / (lx * ly)
            * np.outer(np.cos(a * np.pi * t), np.cos(b * np.pi * t))
            for a, b in zip(i, j, strict=True)
        ]
    )
    q = np.array([0.3, -0.5, 0.2, 0.1]) * 1e-3
    uxx, uyy, uxy = (np.einsum("m,mxy->xy", q, z) for z in (xx, yy, xy))
    load = np.sum(psi * weights * (uxx * uyy - uxy**2), axis=(1, 2))
    stress = np.einsum("m,mxy->xy", np.linalg.solve(k, load), psi)
    young, density = 2e12, 7800
    expected = (
        young
        / density
        * np.sum(weights * stress * (xx * uyy + yy * uxx - 2 * xy * uxy), axis=(1, 2))
        / (lx * ly / 4)
    )
    with jax.enable_x64():
        scaled = jnp.asarray(h * np.sqrt(young * lx * ly / (8 * density)))
        actual = make_vk_nl_fn(scaled)(jnp.asarray(q))
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)


def test_basis_refinement_and_energy_gradient():
    with jax.enable_x64():
        p, i, j, _, _, initial = setup()
        q = jnp.asarray(initial[-1])
        forces = []
        for size in (16, 20, 24):
            h = jnp.asarray(
                coupling.compute_coupling_matrix(
                    128, len(i), p.l1, p.l2, i, j, basis_size=size
                )[1]
            )
            f = make_vk_nl_fn(h)(q)
            grad = jax.grad(lambda u: jnp.sum(((h @ u) @ u) ** 2) / 4)(q)
            np.testing.assert_allclose(f, grad, rtol=1e-10, atol=1e-14)
            forces.append(np.asarray(f))
        assert np.linalg.norm(forces[1] - forces[2]) < 0.001 * np.linalg.norm(forces[2])
        assert np.linalg.norm(forces[1] - forces[2]) < np.linalg.norm(
            forces[0] - forces[2]
        )


def test_modes_and_releases():
    with jax.enable_x64():
        p, i, j, d, k, q = setup()
        _, _, _, limited = system()
    pairs = sorted(
        (np.pi**2 * ((a / p.l1) ** 2 + (b / p.l2) ** 2), a, b)
        for a in range(1, 32)
        for b in range(1, 32)
    )
    lam = np.array([v[0] for v in pairs])
    freq = np.sqrt(
        (p.E * p.h**3 / (12 * (1 - p.nu**2)) * lam**2 + p.Ts0 * lam) / (p.rho * p.h)
    )
    assert set(zip(i, j, strict=True)) == {
        (a, b) for value, a, b in pairs if value <= lam[len(i) - 1]
    }
    assert freq[len(i) - 1] < np.pi * 16000 < freq[len(i)]
    np.testing.assert_allclose(k, freq[: len(i)] ** 2, rtol=1e-12)
    np.testing.assert_allclose(d, 0.001 * np.sqrt(k))
    sx = np.sin(np.pi * np.linspace(0, 1, 101)[:, None] * i[:10])
    sy = np.sin(np.pi * np.linspace(0, 1, 151)[:, None] * j[:10])
    for n, (cx, cy) in enumerate(CENTRES):

        def project(length, centre, mode):
            return (
                2
                * quad(
                    lambda t: (
                        np.exp(-0.5 * ((t - centre) * length / 0.02) ** 2)
                        * np.sin(mode * np.pi * t)
                    ),
                    0,
                    1,
                    epsabs=1e-13,
                )[0]
            )

        expected = np.array(
            [
                project(p.l1, cx, a) * project(p.l2, cy, b)
                for a, b in zip(i, j, strict=True)
            ]
        )
        for z, peak in enumerate(PEAKS):
            if z:
                np.testing.assert_allclose(
                    q[3 * n + z - 1], expected * peak * 1e-3, atol=1e-15
                )
            expected_peak = np.max(abs((sx * expected[:10]) @ sy.T))
            np.testing.assert_allclose(
                limited[4 * n + z],
                expected[:10] * peak * 1e-3 / expected_peak,
                atol=1e-15,
            )


def test_steel_preset():
    from jaxdiffmodal.ftm import damping_term, PlateParameters, stiffness_term

    plate = PlateParameters.steel()
    assert plate.Ts0 == 0
    np.testing.assert_allclose(plate.density, 3.925)
    np.testing.assert_allclose(plate.bending_stiffness, 2.403846153846154)
    axis = np.arange(1, 41)
    lam = np.pi**2 * ((axis[:, None] / plate.l1) ** 2 + (axis / plate.l2) ** 2)
    omega = np.sqrt(stiffness_term(plate, lam))
    np.testing.assert_allclose(omega.min() / (2 * np.pi), 44.39092888)
    assert np.count_nonzero(omega < np.pi * 16000) == 289
    np.testing.assert_allclose(damping_term(plate, lam), 0.004 * omega)
    np.testing.assert_array_equal(damping_term(PlateParameters.steel(0), lam), 0)
