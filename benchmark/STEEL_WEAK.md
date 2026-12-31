# Weak identification of nonlinear plate dynamics

At 0.1% training noise, the weak fit reduced median validation displacement error over seconds 1–4 by a factor of 19.4. The gain carried over to a fresh noise draw and new positions. At 1% noise neither method predicted the late waveform reliably.

| Split | Noise | Point 0–1 s | Weak 0–1 s | Point 1–4 s | Weak 1–4 s |
|---|---:|---:|---:|---:|---:|
| Validation | Clean | 1.29% | 1.35% | 1.97% | 4.50% |
| Validation | 0.1% | 14.44% | 1.87% | 79.33% | 4.08% |
| Validation | 1% | 100.59% | 37.28% | 132.97% | 134.15% |
| Fresh | 0.1% | 14.36% | 2.35% | 91.76% | 3.05% |
| Fresh | 1% | 132.80% | 31.40% | 133.82% | 115.84% |

At 0.1% noise the three weak late validation medians ranged from 2.11% to 5.04%. Median late velocity error fell from 62.37% to 4.07%. The median estimated fundamental moved from 44.301 to 44.392 Hz against 44.391 Hz in the simulator. The paired POD bases were identical for both noise levels and draws. At 1% noise the weak median fundamental was 44.204 Hz, enough for substantial phase drift. This does not isolate a single error source. All fits reached the iteration cap.

Keep the pointwise clean baseline. The next controlled comparison at 1% noise should separate noisy displacement from noisy velocity before tuning window duration. The displacement enters both linear and cubic regressors and may bias the fit even with accurate velocity.

## Matched comparison

Use the [joint estimator](STEEL_BLIND.md) with the same 24 velocity POD dimensions, 32 symmetric potential factors, 32 centres per training release and 1,200 L-BFGS-B iterations. The original noisy fits come from the [noise benchmark](STEEL_HOLDOUT.md). Each pair shares the input fields, random initialisation draws and temporal centres. The weak objective uses more observations per residual and more computation per iteration.

Write the dynamics as v′ + Kq + Dv + F(q) = 0. For a normalised test window w and the original eighth-order centred difference matrix A, minimise the squared norm of

    (Aᵀw)ᵀv + K⟨q⟩w + D⟨v⟩w + ⟨F(q)⟩w

The implementation applies the transposed stencil to w, then takes a weighted sum of measured velocities. It averages each cubic force after evaluating it at the observed displacement. This discrete weak form is equivalent to smoothing the entire equation residual before squaring it. A regression test compares both calculations including the boundary windows.

A 13-point Hann window spans 0.75 ms at 16 kHz, with 11 nonzero weights. Truncate and renormalise the first and last windows where the stencil would leave the trajectory. For independent white velocity noise, an interior window reduces the standard deviation of the derivative noise to 9.15% of its pointwise value, given by the ratio of stencil norms. The window also attenuates the identification signal, with gains 0.999 at 44 Hz, 0.913 at 500 Hz and 0.739 at 900 Hz. The forecast integrator is unchanged.

## Evaluation

Training noise is independent Gaussian noise added separately to the grid displacement and velocity relative to each channel's RMS per release. Forecasts use clean initial conditions and clean references. All runs train on the same 32 half-second releases. Report median relative grid L² error over six releases, then median over optimisation seeds.

- Validation uses the original three positions, peaks 0.25 and 0.5 mm, noise draw 8150 and seeds 42–44. The clean control uses seed 42 only.
- An independent check uses three new positions from seed 9521, peaks 0.375 and 0.5 mm and a fresh training noise draw 9522. Both methods use seed 42 only. The new positions and noise change together, so this check cannot isolate their individual effects.

## Reproduction

After the clean and noisy fits above, run from the repository root.

```sh
source .venv/bin/activate
python -m benchmark.steel_weak outputs/steel-pilot
python -m pytest -q tests/test_steel_weak.py tests/test_steel_holdout.py tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Summary](steel_energy_weak_summary.csv) · [Per-release errors](steel_energy_weak.csv) · [Implementation](steel_weak.py)
