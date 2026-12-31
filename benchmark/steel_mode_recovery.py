"""Audit learnt spatial modes against the 48-mode simulator after fitting."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.steel_channels import SPLITS
from benchmark.steel_energy import energy_share, write_table
from benchmark.steel_observation import grid_basis


def match(phi, shapes, k):
    np.testing.assert_allclose(shapes.T @ shapes, np.eye(shapes.shape[1]), atol=1e-10)
    mac = (shapes.T @ phi) ** 2
    learnt, true = linear_sum_assignment(-mac)
    for i, j in zip(learnt, true, strict=True):
        cluster = np.isclose(k, k[j], rtol=1e-10, atol=0.0)
        yield i, j, mac[i, j], mac[i, cluster].sum(), int(cluster.sum())


def report(folder):
    train = np.load(folder / "training.npz")
    model = np.load(folder / "model.npz")
    phi = grid_basis(train["i"], train["j"])
    k, d = model["k"][:48], model["d"][:48]
    share = energy_share(train["states"], k)
    rank = np.argsort(np.argsort(-share)) + 1
    rows = []
    for split, draw, seeds in SPLITS:
        for seed in seeds:
            original = None
            for method in ("multiscale", "hybrid256", "hybrid512"):
                path = folder / f"{method}-40-{draw}"
                fitted = np.load(path / f"blind-{seed}.npz")
                shapes = np.load(path / "blind-basis.npy") @ fitted["rotation"]
                if original is None:
                    original = shapes
                else:
                    np.testing.assert_array_equal(original, shapes)
                for i, j, mac, overlap, size in match(phi, shapes, k):
                    f = np.sqrt(k[j]) / (2 * np.pi)
                    estimate = np.sqrt(fitted["k"][i]) / (2 * np.pi)
                    rows.append(
                        dict(
                            split=split,
                            seed=seed,
                            method=method,
                            learnt=i + 1,
                            mode=j + 1,
                            ix=train["i"][j],
                            iy=train["j"][j],
                            energy_rank=rank[j],
                            share=share[j],
                            mac=mac,
                            cluster_mac=overlap,
                            multiplicity=size,
                            hz=f,
                            estimate=estimate,
                            error_hz=abs(f - estimate),
                            relative_hz_error=abs(estimate / f - 1),
                            true_decay=d[j] / 2,
                            decay=fitted["d"][i] / 2,
                            relative_decay_error=abs(fitted["d"][i] / d[j] - 1),
                        )
                    )
    write_table("mode_recovery", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
