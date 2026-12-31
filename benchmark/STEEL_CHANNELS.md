# Which measurement limits plate identification at 1% noise?

With the weak loss, displacement noise caused the larger forecast error in both comparisons. Even velocity noise alone led to substantial drift. All fits reached the 1,200 iteration cap.

| Noisy channels | Point 1–4 s | Weak 0–1 s | Weak 1–4 s | Weak 1–4 s, second draw |
|---|---:|---:|---:|---:|
| Displacement | 146.33% | 30.34% | 125.17% | 86.18% |
| Velocity | 138.48% | 9.79% | 49.37% | 60.57% |
| Both | 132.97% | 37.28% | 134.15% | 115.84% |

These are displacement errors. The first three numerical columns use validation releases. The weak median fitted fundamental was 44.235 Hz with displacement noise, 44.335 Hz with velocity noise and 44.204 Hz with both, compared with 44.391 Hz in the simulator. The errors need not add because the fits change and phase errors accumulate.

A useful next control is to estimate displacement locally from both measured channels using the kinematic relation q′ = v, then repeat the same weak fit. This tests whether better state estimation improves prediction before changing the nonlinear model.

## Isolating the terms

Keep the clean pointwise model from seed 42 fixed, including its spatial basis. Perturb the training grid with the original 40 dB noise draw and measure each change in the fitted equation at the 1,024 training centres. Divide each change's L² norm by the clean cubic force norm for the corresponding window. The percentages below are perturbations on this common scale. They are separate diagnostics, so they do not sum to a forecast error.

| Training equation | Stiffness Kq | Cubic F(q) | Damping Dv | Acceleration |
|---|---:|---:|---:|---:|
| Pointwise | 43.87% | 0.44% | 0.037% | 54.13% |
| Weak | 19.27% | 0.23% | 0.016% | 7.12% |

The window suppresses derivative noise strongly. In the weak equation the largest direct perturbation is in Kq. This is consistent with the amplification of displacement noise by squared modal frequency. These measurements do not identify how much each fitted parameter contributes to phase drift.

## Protocol

Retain the [weak-form comparison](STEEL_WEAK.md) with 24 dimensions, 32 symmetric potential factors, 32 residuals per training release and 1,200 L-BFGS-B iterations. Add independent Gaussian noise at 1% of each channel's grid RMS per training trajectory. Generate both noise arrays every time, then restore the channel designated clean. This keeps noise samples paired across conditions and releases. Reuse the original both-channel fits. The POD basis comes from the velocity observations. The scoring code checks it matches the clean basis for displacement-only noise and the both-channel basis for velocity-only noise.

Forecast from clean initial displacement and zero velocity against clean four-second references. Errors are relative spatial and temporal L² norms per release, summarised by the median over six releases and then over seeds. Validation uses noise draw 8150, three positions at 0.25 and 0.5 mm and optimiser seeds 42–44. The second comparison uses the previous independent draw 9522, three different positions at 0.375 and 0.5 mm and seed 42 only. The same 32 clean releases underlie training in both comparisons. The seeds do not represent independent noise draws.

## Reproduction

After the [weak-form benchmark](STEEL_WEAK.md), run

```sh
source .venv/bin/activate
python -m benchmark.steel_channels outputs/steel-pilot
python -m pytest -q tests/test_steel_weak.py tests/test_steel_holdout.py tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Summary](steel_energy_channels_summary.csv) · [Per-release forecasts](steel_energy_channels.csv) · [Equation perturbations](steel_energy_channels_terms.csv) · [Code](steel_channels.py)
