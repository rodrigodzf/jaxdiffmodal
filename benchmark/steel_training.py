"""Generate 16 independent training positions for the steel pilot."""

import argparse
from pathlib import Path

import jax
import numpy as np

from benchmark.plate_modes import simulate
from benchmark.steel_fit import MODES
from benchmark.steel_plate import release_states
from benchmark.strang_plate import RATE
from jaxdiffmodal.ftm import (
    plate_eigenvalues,
    plate_wavenumbers,
    PlateParameters,
    select_modes_from_eigenvalues,
)


def generate(folder):
    model = np.load(folder / "model.npz")
    plate = PlateParameters.steel()
    i, j, _, _ = select_modes_from_eigenvalues(
        plate_eigenvalues(*plate_wavenumbers(40, 40, plate.l1, plate.l2)), 40**2
    )
    centres = np.random.default_rng(2026).uniform(0.2, 0.8, (16, 2))
    initial = release_states(plate, i, j, centres, (0.25, 0.5), MODES)
    args = (
        model["d"][:MODES],
        model["k"][:MODES],
        model["h"][:128, :MODES, :MODES],
        initial,
    )
    coarse = simulate(*args, 2, frames=RATE // 2)
    fine = simulate(*args, 4, frames=RATE // 2)
    states = (4 * fine - coarse) / 3
    if not np.isfinite(states).all():
        raise ValueError("Non-finite training simulation")
    np.savez(
        folder / "training.npz",
        centres=centres,
        states=states,
        i=i[:MODES],
        j=j[:MODES],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    with jax.enable_x64():
        generate(parser.parse_args().folder)
