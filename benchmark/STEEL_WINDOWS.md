# Weak window duration at 1% training noise

**1.5 ms gave the lowest median displacement error in both comparisons.** This is the best of three durations tested. All three validation seeds improved over 0.75 ms in the late window, though seed 42 performed best at 3 ms.

| Hann duration | Validation 0–1 s | Validation 1–4 s | Second draw 0–1 s | Second draw 1–4 s |
|---|---:|---:|---:|---:|
| 0.75 ms | 12.41% | 48.12% | 16.30% | 69.21% |
| 1.5 ms | 7.86% | 19.75% | 9.13% | 17.79% |
| 3 ms | 14.87% | 24.50% | 31.38% | 47.36% |

For 1.5 ms, validation late displacement medians by seed ranged from 18.99% to 31.90%. Median validation late velocity error fell from 43.45% to 19.08%.

## Noise and frequency trade-off

| Duration | Weak acceleration error relative to baseline | Gain at 500 Hz | Gain at 900 Hz | Fitted fundamental | Median absolute frequency error above 500 Hz |
|---|---:|---:|---:|---:|---:|
| 0.75 ms | 100% | 91.3% | 73.9% | 44.335 Hz | 4.99 Hz |
| 1.5 ms | 38.7% | 68.6% | 25.5% | 44.371 Hz | 7.52 Hz |
| 3 ms | 15.4% | 17.0% | 1.5% | 44.379 Hz | 211.49 Hz |

These diagnostics use the validation training draw. Compare the weak acceleration target for reconstructed observations with the same window applied to clean projected states. The table normalises that absolute error norm by the 0.75 ms error. Gain is the amplitude response of the normalised interior Hann window in the training equations. It does not filter the output waveform. Match estimated modes to reference shapes by one-to-one maximum squared spatial correlation. Large frequency errors can include ambiguous assignments when modes are poorly recovered. The true fundamental is 44.391 Hz.

## Protocol

Retain the [joint reconstruction](STEEL_KINEMATIC.md), both noisy channels, POD basis, 1,024 residual centres, model and optimiser settings. Use 13, 25 and 49 point Hann windows at 16 kHz, truncating and renormalising at the two boundary centres. For longer windows precompute the weighted symmetric cubic monomials. A regression test compares forces and gradients with direct integration. All fits reached 1,200 iterations.

Report relative grid L² error per release, median over six releases and then over seeds. Validation uses draw 8150 and seeds 42–44. The second comparison uses draw 9522, different positions and seed 42 only. Both sets have been used in prior experiments. A new test set is needed before claiming generalisation of the selected duration.

A useful next experiment is to combine 0.75 and 1.5 ms residuals with fixed total weight, checking whether this retains high-frequency accuracy without losing late prediction accuracy.

After the joint baseline, run

```sh
source .venv/bin/activate
python -m benchmark.steel_windows outputs/steel-pilot
python -m pytest -q tests/test_steel_windows.py tests/test_steel_kinematic.py tests/test_steel_weak.py tests/test_steel_holdout.py tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Summary](steel_energy_windows_summary.csv) · [Forecasts](steel_energy_windows.csv) · [Mode diagnostics](steel_energy_windows_modes.csv) · [Implementation](steel_windows.py)
