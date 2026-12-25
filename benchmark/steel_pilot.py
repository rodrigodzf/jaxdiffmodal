"""Long-horizon validation and identification pilot for the steel plate."""

import argparse
from pathlib import Path

import jax
import numpy as np

from benchmark import plate_modes
from benchmark.steel_plate import CENTRES, PEAKS, RATE, setup


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    d, k, h, q = setup()
    q = q.reshape(len(CENTRES), len(PEAKS), 128)[:, :2].reshape(-1, 128)
    np.savez(folder / "model.npz", d=d, k=k, h=h, q=q)
    for m, a in [(48, 128), (64, 256), (128, 256)]:
        for n in (2, 4):
            path = folder / f"{m}-{a}-{n}.npy"
            print(path, flush=True)
            z = plate_modes.simulate(
                d[:m], k[:m], h[:a, :m, :m], q[:, :m], n, frames=4 * RATE
            )
            assert np.isfinite(z).all()
            np.save(path, z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    with jax.enable_x64():
        generate(parser.parse_args().folder)
