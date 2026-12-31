# Selecting plate modes for prediction

**The 24 energy-selected modes gave the best median late displacement and velocity forecasts in this sweep.** They also use 9,600 symmetric matrix coefficients across the 32 forms, compared with 37,632 for 48 modes. The full model still gave the lowest first-second velocity error.

## What we can identify from observations

The 32 Gaussian training releases start with only the first ten modes displaced. All velocities start at zero. Rank modes by the sum of v² + ω²q² over every training sample and release in the first 500 ms. This counts kinetic and linear bending energy. The common mass factor cancels. The shared quartic potential is excluded because assigning it to individual modes would require an extra convention. Larger releases carry more weight. The [ranking](steel_energy_ranking.csv) uses one-based mode indices sorted by natural frequency before ranking.

Modes 7 and 8 carry 20.41% and 12.33% respectively. The fundamental ranks tenth with 4.54%. Mode 14, the (3,4) shape at 495.13 Hz, carries 4.00% despite starting with zero displacement and velocity. This is evidence of nonlinear transfer beyond the initially excited modes.

We also reconstructed clean synthetic fields on a 12 × 16 interior grid. Uncentred proper orthogonal decomposition (POD) received only the grid snapshots. We then matched the resulting shapes one-to-one against 192 sine products for the rectangular geometry, maximising squared spatial correlation (MAC). This uses a known shape family to assign physical labels. It does not estimate the linear frequencies or damping.

| Number retained | Linear energy in training | Velocity POD matches | Median MAC | Minimum MAC | Displacement POD matches |
|---:|---:|---:|---:|---:|---:|
| 12 | 97.991% | 12 | 0.9996 | 0.9966 | 12 |
| 16 | 99.521% | 16 | 0.9995 | 0.9930 | 15 |
| 24 | 99.916% | 24 | 0.9987 | 0.9112 | 23 |
| 32 | 99.992% | 32 | 0.9962 | 0.5246 | 32 |

The matches count agreement with the energy-selected set, irrespective of order. Mode shapes become less individually reliable at larger ranks. In particular, modes 18 and 19 share a frequency. Energy rankings within degenerate subspaces depend on the chosen basis. [Observation results](steel_energy_observations.csv)

## Forecast experiment

For each retained set, refit 32 symmetric quadratic forms to the selected coordinates using 1,024 force samples from the same training releases as the [48-mode pilot](STEEL_PILOT.md). No discarded coordinates enter the fit. Use the same L² objective, known linear parameters, seeds 42–44 and 1,200 L-BFGS-B iterations. The energy-selected sets equal those found by matching velocity POD. The forecasts use the exact matched sine shapes and simulator linear coefficients. They do not use the raw POD vectors as eigenmodes.

Each four-second forecast starts once from the true release and uses two Strang substeps. Pad discarded modes with zero and score relative L² error (%) against the full 48-mode trajectory, taking the median of six validation releases per seed, then the median across seeds. Early is the first second excluding the initial state, late is seconds 1–4. These are exploratory comparisons on reused validation releases.

| Modes | Selection | Early displacement | Early velocity | Late displacement | Late velocity |
|---:|---|---:|---:|---:|---:|
| 12 | Energy | 9.93 | 15.62 | 9.89 | 11.10 |
| 12 | Frequency | 18.61 | 23.49 | 19.72 | 26.49 |
| 16 | Energy | 2.53 | 6.55 | 1.78 | 2.17 |
| 16 | Frequency | 4.56 | 7.72 | 4.07 | 4.38 |
| 24 | Energy | 1.40 | 2.74 | 1.52 | 1.84 |
| 24 | Frequency | 2.02 | 3.43 | 2.24 | 2.67 |
| 32 | Energy | 1.35 | 2.42 | 2.17 | 1.97 |
| 32 | Frequency | 1.35 | 2.49 | 1.99 | 1.89 |
| 48 | All | 1.48 | 2.27 | 2.73 | 2.33 |

The 24-mode energy fit beat the 24 lowest frequencies and all 48 modes on median late displacement for every seed. The median at 0.25 mm was 0.72%, rising to 2.42% at 0.5 mm. The worst individual late displacement error was 6.82%. This selection replaces modes 19 and 23 with 26 and 28 relative to a frequency cutoff.

The [forecast CSV](steel_energy_forecasts.csv) includes two controls. Projection retains exact reference coordinates and zeroes omitted modes. Physical truncation simulates only the retained modes using the true restricted coupling matrices. At 12 energy-selected modes the late displacement errors were 0.030% for projection and 10.21% for physical truncation. Small instantaneous reconstruction error can hide substantial feedback through omitted modes. At 24 these errors fell to 0.0003% and 0.76%. Physical truncation uses the same two substeps as learning, so this comparison also includes small integration differences.

## Cubic feature spectra

For 1,024 displacement samples from each excitation distribution, the Gram matrix of full symmetric cubic features is Gᵢⱼ = (qᵢᵀqⱼ)³. This weights distinct monomials by permutation multiplicity in the squared norm. Singular values are the square roots of the Gram eigenvalues. The counts below give directions required for 99% of squared feature norm. The unit column first scales every displacement vector to length one to separate direction coverage from amplitude variation.

| Excitation | Raw | Unit |
|---|---:|---:|
| Gaussian | 77 | 143 |
| Equal expected linear energy before rescaling | 36 | 264 |
| Equal displacement variance before rescaling | 112 | 510 |

Both modal draws use the same random directions, with inverse-frequency weighting only in the energy case. The total initial mechanical energy is matched to the corresponding Gaussian release including the quartic potential. Each distribution uses 32 half-second trajectories with 32 samples per trajectory. The new equal-displacement trajectories are used only for the spectrum. These counts describe the sampled cubic inputs, not the rank of the learnt potential, a Jacobian test of parameter identifiability or evidence that every weak direction matters to prediction. [Spectra](steel_spectrum.csv)

## Reproduction

After the [Gaussian pilot](STEEL_PILOT.md) and [modal data generation](STEEL_EXCITATION.md), run from the repository root.

```sh
source .venv/bin/activate
python -m benchmark.steel_spectrum outputs/steel-pilot
python -m benchmark.steel_observation outputs/steel-pilot
python -m benchmark.steel_energy outputs/steel-pilot
python -m pytest -q tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```
