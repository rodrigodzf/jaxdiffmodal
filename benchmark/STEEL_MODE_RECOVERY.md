# Spatial mode recovery at 1% training noise

The 256-step model matches the 24 highest training linear-energy labels, together accounting for 99.916% of the simulator's linear energy. All three validation seeds and the second noise draw gave the same set. Mode 18 belongs to a repeated frequency and its individual label is ambiguous. The 24-dimensional models cannot recover all 48 modes.

Match unit-length spatial vectors on the 12 × 16 interior grid to the simulator after fitting. Use one-to-one assignment maximising summed modal assurance criterion (MAC), the squared inner product for these unit vectors. This ignores sign. For the repeated frequency at 614.64 Hz also report the sum of squared overlaps with modes 18 and 19. Only one direction is retained there. Direct checks on the saved matrices confirm identical spatial modes before and after both rollout refinements.

| Validation group | Median MAC | Minimum MAC | Median absolute frequency error |
|---|---:|---:|---:|
| Ten largest energy contributions | 0.99999957 | 0.99998717 | 0.014 Hz |
| All 14 at or below 500 Hz | 0.99999740 | 0.99964725 | 0.017 Hz |
| Ten above 500 Hz, repeated frequency scored by subspace | 0.99474545 | 0.85045330 | 5.377 Hz |
| All 24 | 0.99995367 | 0.85045330 | 0.425 Hz |

Pool matched mode and seed pairs across validation seeds 42–44. The first ten carry 91.59% of training linear energy. The median relative error in the amplitude decay rate d/2 is 2.06% over all modes. The shared damping law is an assumption. For the second draw with seed 42, median MAC is 0.999954 and median absolute frequency error is 0.536 Hz.

Modes 21 and 22 near 700 and 710 Hz mix. The minimum squared singular value of the overlap between their true and learnt two-dimensional subspaces is 0.9922 across validation seeds. Their frequencies are distinct, so this does not remove the individual identification errors. The greatest frequency error is 36.43 Hz on mode 28 near 891 Hz, despite its median MAC of 0.995.

These comparisons use the same simulator and grid as the training observations. They measure spatial recovery and linear parameters, without establishing unique recovery of the nonlinear coupling.

After the [long rollout experiments](STEEL_HORIZONS.md), run

```sh
source .venv/bin/activate
python -m benchmark.steel_mode_recovery outputs/steel-pilot
```

[Per-mode results](steel_energy_mode_recovery.csv) · [Code](steel_mode_recovery.py)

## Nonlinear force on the dominant modes

Use all 8,000 clean displacement snapshots in the first half-second of each of six evaluation releases. Compute the simulator cubic force with all 48 modes and 128 Airy factors. Project each identical state into the learnt basis, evaluate the learnt cubic force, then project its output back to the physical modes. Pool squared differences and reference power over time, releases and the ten highest training-energy outputs before taking the relative L² norm. This weights releases with stronger forces more heavily and excludes rollout phase drift.

| Fit | Validation median over three seeds | Second draw, one seed |
|---|---:|---:|
| Multiscale | 5.60% | 6.61% |
| Plus 256 steps | 5.25% | 6.37% |
| Plus 512 steps | 5.38% | 6.41% |

For 256 steps, mode 7 has 3.04% median error. Mode 14 ranks eleventh by energy and gains energy through nonlinear transfer from a zero initial state. Its error rises to 11.05% on validation and 19.77% on the second draw. This measures the effective restoring force on sampled states, without uniquely identifying the underlying coupling coefficients.

Run `python -m benchmark.steel_force_recovery outputs/steel-pilot` with the virtual environment active. [Per-mode force errors](steel_energy_force_recovery.csv)
