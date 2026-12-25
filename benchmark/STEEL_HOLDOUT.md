# Plate forecasts at unseen release positions

The frozen models generalised to new positions with 2.98% median late displacement error. The largest release produced a worst case of 12.92% across all seeds and positions.

| Peak | Relative to training | Displacement 0–1 s | Displacement 1–4 s | Velocity 1–4 s |
|---|---|---:|---:|---:|
| 0.125 mm | Below | 0.87% | 2.87% | 3.06% |
| 0.375 mm | Between | 1.63% | 2.00% | 2.19% |
| 0.500 mm | Upper endpoint | 2.61% | 3.63% | 3.91% |
| 0.625 mm | Above | 5.62% | 6.56% | 8.57% |

| Training noise | Initial displacement noise | Displacement 1–4 s | Velocity 1–4 s |
|---|---|---:|---:|
| Clean | Clean | 2.98% | 3.55% |
| Clean | 1% | 3.10% | 3.56% |
| 0.1% | Clean | 76.51% | 59.96% |
| 1% | Clean | 134.40% | 126.99% |

Even at 1% training noise the minimum squared cosine between the clean and noisy POD subspaces exceeded 0.99999. The fitted fundamental shifted from 44.394 Hz to 44.301 Hz at 0.1% noise and 42.913 Hz at 1% noise (seed medians). A 0.093 Hz shift alone would accumulate about 0.37 cycles over four seconds for a linear oscillator. Damping and coupling estimates can also affect the forecasts.

Next, compare the pointwise acceleration fit with an integrated equation over short windows on the original validation split. Integrating by parts moves differentiation from noisy velocity measurements onto smooth test functions. This is a hypothesis to test, since displacement noise also affects the force regressors. Reserve fresh centres and noise draws for a new final evaluation.

## Protocol

Freeze the three [24-mode fits](STEEL_BLIND.md) and their shared velocity POD basis. Draw six fresh Gaussian centres uniformly in [0.2, 0.8]² with seed 8149. Check for overlap with the 16 training and three validation centres. Cross each new position with four peaks. The training peaks were 0.25 and 0.5 mm. All initial displacements use the same ten-mode projection and start at rest. This tests generalisation within one excitation family on the same simulated plate.

Use clean four-second reference trajectories with 48 transverse modes and 128 Airy modes, extrapolated from two and four Strang substeps at 16 kHz. Forecast from the initial displacement with no state corrections. Measure relative L² error on the full grid per release and time window. Take the median across releases within each seed, then the median across seeds. The pooled result uses all 24 releases before taking the seed median.

Separate two sources of measurement noise.

- For the frozen models, add independent Gaussian noise to the initial displacement at each grid point, with standard deviation 1% of the spatial RMS for that release. Initial velocity stays zero.
- For separate fits, corrupt the training fields before POD and differentiation. Use independent Gaussian noise with standard deviation 0.1% (60 dB) or 1% (40 dB) of each trajectory's RMS, calculated separately for displacement and velocity over time and space. Reuse the same standardised noise across levels and optimiser seeds. Forecast from clean initial conditions. This tests one noise realisation per trajectory. The three seeds measure optimisation variability.

## Reproduction

Run after the clean identification benchmark. The noisy fits are stored in separate directories.

```sh
source .venv/bin/activate
python -m benchmark.steel_holdout outputs/steel-pilot
python -m pytest -q tests/test_steel_holdout.py tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Per-release results](steel_energy_holdout.csv) · [Summary](steel_energy_holdout_summary.csv) · [Identification diagnostics](steel_energy_holdout_diagnostics.csv)
