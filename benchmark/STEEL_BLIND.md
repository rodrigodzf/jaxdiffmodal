# Identifying the energetic plate modes and their nonlinear dynamics

On six validation releases, fitting the linear dynamics and the cubic force together gave 1.97% median late displacement error. Removing the cubic force from those same fits raised the error to 106.76%. This supports learning an effective nonlinear model for prediction. Many different coupling coefficients could give similar trajectories.

## Protocol

The [earlier sweep](STEEL_ENERGY.md) informed the choice of 24 dimensions. The six validation releases were excluded from fitting, but have been used for model selection. These results are exploratory.

- Synthesise clean displacement and velocity on a 12 × 16 interior grid from the 48-mode simulator. Use all 32 half-second Gaussian training releases at 16 kHz. Only the simulator and scoring code use the true mode shapes.
- Take the leading 24 eigenvectors of the uncentred velocity second moment. This selects by kinetic energy, without frequencies or a shape dictionary. Project the observations into this subspace. Estimate acceleration from velocity with eighth-order centred differences at 32 times per release.
- Fit −q″ = Kq + η√K v + Σᵣ (qᵀBᵣq) Bᵣq. K and the 32 matrices Bᵣ are symmetric. The shared damping ratio and quartic potential structure are physical assumptions. For each trial cubic force, solve the symmetric least squares problem for K and refine the non-negative scalar η and K with three fixed-point updates. Diagonalise K to rotate the spatial basis and the learnt forces into modal coordinates. Each seed reached the 1,200 iteration L-BFGS-B limit. Convergence is unverified.
- Initialise each four-second forecast with projected displacement and zero velocity. Use two Strang substeps per sample. Score against all 48 reference coordinates, equivalent to grid error because the synthesis columns are orthonormal. Report relative L² error separately for displacement and velocity, taking the median over six releases then over seeds 42, 43 and 44.

| Model | Displacement 0–1 s | Velocity 0–1 s | Displacement 1–4 s | Velocity 1–4 s |
|---|---:|---:|---:|---:|
| Known linear modes and damping, learnt cubic | 1.40% | 2.74% | 1.52% | 1.84% |
| Joint fit from grid | 1.26% | 3.06% | 1.97% | 2.05% |
| Same joint fit, cubic switched off | 113.30% | 113.94% | 106.76% | 106.40% |
| Separate linear fit | 184.32% | 237.66% | 612.23% | 1908.19% |

The separate linear fit drove η to zero, so its forecast failed to decay. The switched-off control isolates the role of the nonlinear term with the same damping. Joint late displacement medians ranged from 1.33% to 2.26% by seed. The worst individual error was 6.75%. The third centre at 0.5 mm was also difficult with known linear physics.

## Identification checks

One-to-one matching by squared spatial correlation after fitting recovered the same 24 labels as the training linear-energy ranking (99.916% cumulative). At 614.64 Hz, modes 18 and 19 share a frequency. Only one direction was retained, so its physical label is ambiguous. Measuring overlap with the entire equal-frequency subspace gives a minimum squared overlap of 0.9939 across all fits. Median absolute frequency error by seed was 0.017–0.025 Hz. The largest error was 1.03 Hz on mode 28. Estimated η was 0.004017–0.004018 against 0.004.

The next check is to freeze the model and evaluate fresh release centres and amplitudes. Then test measurement noise separately, since numerical differentiation can amplify velocity noise.

[Forecasts](steel_energy_blind.csv) · [Mode diagnostics](steel_energy_blind_modes.csv) · [Known linear baseline](steel_energy_forecasts.csv)

After generating the [pilot data](STEEL_PILOT.md), run

```sh
source .venv/bin/activate
python -m benchmark.steel_blind outputs/steel-pilot
python -m pytest -q tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```
