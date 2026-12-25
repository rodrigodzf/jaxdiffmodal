# Late calibration, progressive amplitude training and 256-step refinement

See the [consolidated research note](STEEL_RESULTS.md) for all six training schedules, release strengths and interpretation limits.

The combined fit lowered median full-signal spectral error from 3.81% to 3.13% against the original 256-step fit. The improvement held for all five noise draws and all 12 position medians. Position medians pool both amplitudes, the three pickups and all noise draws per centre. The evaluation set has been reused across experiments, so this is a paired exploratory comparison.

| Fit | Full spectrum | Attack | Attack ≥500 Hz | Level MAE | Late displacement |
|---|---:|---:|---:|---:|---:|
| Original 256 | 3.81% | 3.14% | 38.11% | 0.34 dB | 15.69% |
| Late + progressive | 3.81% | 2.92% | 38.01% | 0.19 dB | 26.34% |
| Late + progressive + 256 | 3.13% | 2.86% | 32.38% | 0.26 dB | 10.65% |

At 0.5 mm the combined fit reduced spectral error from 5.30% to 4.66% and attack error from 4.98% to 4.44% versus the original 256-step fit. Across both amplitudes the earlier late-then-jump fit still gave lower overall attack error (2.74%). The combined model's strongest-peak error was 0.14 cents. The high-band error remains large relative to the small signal in that band. No listening results have been collected.

| Draw | Original 256 spectral | Before refinement | After refinement | After refinement, late displacement |
|---|---:|---:|---:|---:|
| 28101 | 3.53% | 4.03% | 3.13% | 10.87% |
| 28102 | 3.77% | 3.81% | 3.07% | 7.26% |
| 28103 | 3.81% | 3.11% | 3.32% | 10.65% |
| 28104 | 4.28% | 4.07% | 3.04% | 9.51% |
| 28105 | 3.84% | 3.64% | 3.68% | 20.47% |

## Protocol

Retain the [replication study](STEEL_REPLICATION.md) data and metrics. Use five paired 1% training-noise draws, optimiser seed 42, 12 positions, two amplitudes and three virtual velocity pickups. The positions are excluded from training. Report medians over pickup and release pairs per draw for audio and over releases for grid errors, then median across draws. The attack is the first 250 ms and late displacement covers seconds 1–4.

Estimate the linear dynamics from the final eight of 32 centres per training release. With linear parameters fixed, learn cubic forces for 150 iterations on the lowest 62.5% of local displacement RMS values, then 150 on all samples. Jointly fit all samples for 900 iterations. The saved linear initialisation matches the [late calibration](STEEL_CURRICULUM.md) control. Refine for 60 iterations with the [combined 256-step and multiscale weak loss](STEEL_HORIZONS.md) with the rotation fixed. All fits reached the budget. Spectra enter evaluation only.

After the replication and curriculum studies, run

```sh
source .venv/bin/activate
python -m benchmark.steel_combined outputs/steel-pilot
python -m pytest -q tests/test_steel*.py tests/test_plate_audit.py tests/test_strang.py
```

Open combined-listening.html in the output folder for draw 28101 and the first pickup. Every release has the same gain across the four clips. [Comparison](steel_energy_combined_comparison.csv) · [Per draw](steel_energy_combined_summary.csv) · [Audio metrics](steel_energy_combined_audio.csv) · [Grid errors](steel_energy_combined_fields.csv) · [Training changes](steel_energy_combined_changes.csv)
