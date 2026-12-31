"""Regression checks for the paired spline reconstruction."""

import numpy as np
from scipy.interpolate import BSpline

from benchmark.steel_kinematic import design, smooth
from benchmark.strang_plate import RATE


def test_spline_derivative_in_seconds():
    length = 131
    values, derivative = design(length)
    knots = (
        np.r_[np.zeros(7), np.arange(0, length - 1, 4), np.full(8, length - 1)] / RATE
    )
    coefficients = np.random.default_rng(42).normal(size=(values.shape[1], 3))
    spline = BSpline(knots, coefficients, 7)
    t = np.arange(length) / RATE
    np.testing.assert_allclose(values @ coefficients, spline(t), atol=1e-12)
    np.testing.assert_allclose(derivative @ coefficients, spline(t, nu=1), atol=1e-9)


def test_joint_reproduces_consistent_measurements():
    values, derivative = design(128)
    c = np.random.default_rng(42).normal(size=(values.shape[1], 4))
    z = np.stack([values @ c, derivative @ c], axis=1)
    np.testing.assert_allclose(smooth(z, 0.001), z, atol=1e-7)


def test_joint_constraint_and_separate_control():
    rng = np.random.default_rng(23)
    z = rng.normal(size=(255, 2, 3))
    z[:, 1] *= 1000
    values, derivative = design(len(z))
    result = smooth(z, 0.001)
    c = np.linalg.lstsq(values.toarray(), result[:, 0], rcond=None)[0]
    np.testing.assert_allclose(derivative @ c, result[:, 1], atol=1e-8)
    separate = smooth(z, 0.001, joint=False)
    z[:, 1] = 0
    np.testing.assert_allclose(smooth(z, 0.001, joint=False)[:, 0], separate[:, 0])
    assert not np.allclose(smooth(z, 0.001)[:, 0], result[:, 0])
