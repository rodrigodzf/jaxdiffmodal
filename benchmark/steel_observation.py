"""Estimate energetic subspaces from a spatial grid without modal labels."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.steel_energy import COUNTS, load, write_table


def snapshot_pod(snapshot_batches):
    moment = sum(x.T @ x for x in snapshot_batches)
    _, vectors = np.linalg.eigh(moment)
    return vectors[:, ::-1]


def grid_basis(i, j):
    x = np.arange(1, 13) / 13
    y = np.arange(1, 17) / 17
    basis = (
        np.sin(np.pi * x[:, None, None] * i) * np.sin(np.pi * y[None, :, None] * j)
    ).reshape(-1, len(i))
    basis /= np.sqrt(13 * 17 / 4)
    np.testing.assert_allclose(basis.T @ basis, np.eye(len(i)), atol=1e-12)
    return basis


def run(folder):
    z, _, _, _, share = load(folder)
    training = np.load(folder / "training.npz")
    phi = grid_basis(training["i"], training["j"])
    all_i, all_j = np.meshgrid(np.arange(1, 13), np.arange(1, 17))
    candidates = grid_basis(all_i.ravel(), all_j.ravel())
    indices = {
        (int(i), int(j)): mode
        for mode, (i, j) in enumerate(zip(training["i"], training["j"], strict=True))
    }
    reference = np.argsort(-share)
    rows = []
    for channel, name in [(1, "velocity"), (0, "displacement")]:
        modes = snapshot_pod(state[:, channel] @ phi.T for state in z)
        for n in COUNTS:
            overlap = modes[:, :n].T @ phi
            mac = (modes[:, :n].T @ candidates) ** 2
            idx, dictionary_ids = linear_sum_assignment(-mac)
            match = np.array(
                [indices[(all_i.flat[r], all_j.flat[r])] for r in dictionary_ids]
            )
            selected = reference[:n]
            singular = np.linalg.svd(overlap[:, selected], compute_uv=False)
            captured = (overlap**2).sum(0) @ share
            angle = np.rad2deg(np.arccos(np.clip(singular[-1], 0, 1)))
            print(
                name,
                n,
                "energy",
                captured,
                "angle",
                angle,
                "matched",
                len(set(selected) & set(match)),
                "median MAC",
                np.median(mac[idx, dictionary_ids]),
                "min",
                np.min(mac[idx, dictionary_ids]),
                "overlap",
                np.mean(singular**2),
            )
            for a, b in zip(idx, match, strict=True):
                rows.append(
                    dict(
                        channel=name,
                        count=n,
                        pod=a + 1,
                        matched_mode=b + 1,
                        mac=mac[a, dictionary_ids[a]],
                        in_top=b in selected,
                        energy_overlap=captured,
                        mean_overlap=np.mean(singular**2),
                        max_angle_deg=angle,
                    )
                )
    write_table("observations", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
