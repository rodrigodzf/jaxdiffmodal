# Equal-weight multiscale weak loss

Combining all three windows improved first-second displacement in every matched fit. Median late displacement was essentially unchanged on both noise draws. Median late velocity and matched frequency errors improved.

| Noise draw | Loss | Displacement 0–1 s | Displacement 1–4 s | Velocity 0–1 s | Velocity 1–4 s |
|---|---|---:|---:|---:|---:|
| 8150 | 1.5 ms | 7.86% | 19.75% | 9.77% | 19.08% |
| 8150 | Three windows | 4.97% | 19.99% | 6.78% | 16.56% |
| 9522 | 1.5 ms | 9.13% | 17.79% | 14.85% | 16.84% |
| 9522 | Three windows | 5.72% | 17.88% | 9.65% | 15.31% |

Late displacement was sensitive to initialisation. On draw 8150 the paired seed medians changed from 31.90% to 8.18%, 18.99% to 22.05% and 19.75% to 19.99%. The first seed alone would give a misleading impression of the benefit.

Median absolute frequency errors on draw 8150 fell from 0.0298 to 0.0169 Hz at or below 500 Hz and from 7.52 to 5.89 Hz above 500 Hz. On draw 9522 the corresponding changes were 0.0367 to 0.0235 Hz and 5.91 to 4.72 Hz. Modes were matched by maximum squared spatial correlation after fitting as in the [single-window study](STEEL_WINDOWS.md).

## Protocol

Retain the joint spline reconstruction, noisy velocity POD, 1% noise on both channels and the 24-dimensional model. At each of the same 1,024 centres, form three weak residuals for 0.75, 1.5 and 3 ms. For each duration divide the residual by the RMS training residual of a separate linear-only fit at that duration. The scales in duration order were 1.4444, 1.1075 and 0.6974 on draw 8150 and 1.4466, 1.1087 and 0.6971 on draw 9522.

Average the three normalised squared losses with equal weights, up to a common scale. Fit a single stiffness matrix, damping ratio and cubic force across all durations. This uses three times as many residuals on the same observations. All multiscale runs reached 1,200 iterations.

Forecast errors are relative grid L² norms per release, summarised by median over six releases and then over optimiser seeds. Draw 8150 uses seeds 42–44. Draw 9522 uses seed 42 and different release positions and amplitudes. Both sets have been used in prior comparisons. Further evaluation should use independent noise draws and release centres.

After the single-window benchmark, run

```sh
source .venv/bin/activate
python -m benchmark.steel_multiscale outputs/steel-pilot
python -m pytest -q tests/test_steel_multiscale.py tests/test_steel_windows.py tests/test_steel_kinematic.py tests/test_steel_weak.py tests/test_steel_holdout.py tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Summary](steel_energy_multiscale_summary.csv) · [Per-release forecasts](steel_energy_multiscale.csv) · [Mode diagnostics](steel_energy_multiscale_modes.csv) · [Code](steel_multiscale.py)
