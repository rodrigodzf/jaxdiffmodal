"""Compare cubic restoring forces on identical clean release states."""

import argparse
from pathlib import Path

import numpy as np

from benchmark.steel_channels import SPLITS
from benchmark.steel_energy import energy_share, write_table
from benchmark.steel_fit import predict, trajectory
from benchmark.steel_observation import grid_basis
from benchmark.strang_plate import RATE


def forces(b, q):
    return np.concatenate([predict(b, q[i : i + 512]) for i in range(0, len(q), 512)])


def report(folder):
    train = np.load(folder / "training.npz")
    model = np.load(folder / "model.npz")
    phi = grid_basis(train["i"], train["j"])
    share = energy_share(train["states"], model["k"][:48])
    order = np.argsort(-share)
    rows = []
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        q = reference[:, : RATE // 2, 0].reshape(-1, 48)
        target = forces(model["h"][:128, :48, :48], q)
        power = np.sum(target**2, axis=0)
        for method in ("multiscale", "hybrid256", "hybrid512"):
            path = folder / f"{method}-40-{draw}"
            basis = np.load(path / "blind-basis.npy")
            for seed in seeds:
                fitted = np.load(path / f"blind-{seed}.npz")
                transform = phi.T @ basis @ fitted["rotation"]
                estimate = forces(fitted["b"], q @ transform) @ transform.T
                error = np.sum((estimate - target) ** 2, axis=0)
                for label, idx in [("top10", order[:10])] + [
                    (str(j + 1), np.array([j])) for j in order[:11]
                ]:
                    rows.append(
                        dict(
                            split=split,
                            method=method,
                            seed=seed,
                            mode=label,
                            energy=share[idx].sum(),
                            force_share=power[idx].sum() / power.sum(),
                            relative=np.sqrt(error[idx].sum() / power[idx].sum()),
                        )
                    )
                print(
                    split,
                    method,
                    seed,
                    np.round([r["relative"] * 100 for r in rows[-12:]], 3),
                    flush=True,
                )
    write_table("force_recovery", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
