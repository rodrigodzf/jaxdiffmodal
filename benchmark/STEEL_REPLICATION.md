# Repeated training noise and unseen plate releases

The 256-step model had the lowest spectral magnitude error on four draws. The multiscale model won draw 28103 and tracked the RMS level envelope best on all five draws. The 512-step model had the lowest median late displacement error. This ranking depends on the metric.

| Method | Spectral error (range across draws) | Spectral cosine | Peak error (cents) | Envelope MAE | Displacement 1–4 s | Velocity 1–4 s |
|---|---:|---:|---:|---:|---:|---:|
| Multiscale | 4.44% (3.43–5.02%) | 0.99870 | 1.46 | 0.18 dB | 36.90% | 27.97% |
| Plus 256 | 3.81% (3.53–4.28%) | 0.99934 | 0.41 | 0.34 dB | 15.69% | 14.48% |
| Plus 512 | 3.98% (3.71–4.31%) | 0.99931 | 0.57 | 0.38 dB | 12.92% | 13.96% |

For the 256-step fit, the spectral error median was 2.94% at 0.25 mm and 5.30% at 0.5 mm. Position medians ranged from 3.20% to 4.89%. Each of the 12 position medians improved relative to multiscale after pooling the five draws, two amplitudes and three pickups. Individual pickup errors reached 9.74% and the pooled 90th percentile was 6.29%.

The 256-step attack error at 500 Hz and above was 38.11% even though the median reference power fraction in this band was only 0.36%. The small full-spectrum error does not establish perceptual equivalence. The gap between the two fine-tuning horizons was 0.17 percentage points in the overall spectral metric. The draw ranges overlap.

| Draw | Spectral error, multiscale | Plus 256 | Plus 512 | Late displacement, multiscale | Plus 256 | Plus 512 |
|---|---:|---:|---:|---:|---:|---:|
| 28101 | 4.19% | 3.53% | 4.29% | 34.88% | 15.69% | 24.68% |
| 28102 | 5.02% | 3.77% | 3.98% | 45.96% | 9.68% | 10.80% |
| 28103 | 3.43% | 3.81% | 3.71% | 11.75% | 16.25% | 11.14% |
| 28104 | 4.78% | 4.28% | 4.31% | 42.18% | 22.26% | 20.32% |
| 28105 | 4.44% | 3.84% | 3.94% | 36.90% | 12.03% | 12.92% |

## Design

The [methods](STEEL_HORIZONS.md) and [spectral measures](STEEL_AUDIO.md) were fixed before this comparison. Spectra enter evaluation only. Each of five new training noise draws (28101–28105) gets a new velocity POD basis, joint spline reconstruction and multiscale weak fit. Fine-tune that same fit independently at 256 and 512 steps while retaining the weak objective. Optimiser seed 42, window sampler, physical parameters, clean training trajectories and iteration budgets remain fixed. Noise is independent Gaussian noise at 1% of the RMS of each training channel per release. This measures sensitivity to the training observations conditional on a single optimiser seed.

Generate 12 positions with seed 28100 in the interior [0.2, 0.8]². Reject candidates within 0.055 of any training centre, earlier evaluation centre or other selected centre. Also exclude distances below 0.025 after folding both axes about the plate centre to avoid near-reflections. Exclude direct and reflected matches within 0.001 of the 512 earlier force probes. Distances use coordinates normalised by side lengths. Nearest training distances for the selected positions range from 0.062 to 0.161. This is a separated sample, not a uniform estimate for arbitrary locations.

Cross each position with both training amplitudes (0.25 and 0.5 mm) using the same ten-mode Gaussian release family and zero initial velocity. No noise is added to the test input or reference. Generate four-second 48-mode simulator references using 128 Airy modes with Richardson extrapolation from two and four substeps. Test every method and noise draw on the same releases.

## Reading the results

The 15 models produce 360 four-second forecasts. Each forecast has three velocity pickup signals. The 1,080 pickup comparisons share 24 physical reference releases. The independent measurement draws number five. No additional tuning was performed on the evaluation releases.

- The main comparison uses the median over 72 pickup signals or 24 grid forecasts for each draw, then the median across draws. Ranges give the minimum and maximum of the five draw medians.
- Position summaries pool both amplitudes, all draws and all relevant pickups within each position. The pooled 90th percentiles describe individual cases. These descriptive summaries are not confidence intervals.
- Relative spectral error is the average relative magnitude STFT error at window sizes 256, 1,024 and 4,096. Level error is mean absolute deviation of 100 ms RMS levels in dB. Peak error tracks the strongest spectral peak, which may change partial. High-band error uses the first 250 ms at 500 Hz and above. Grid errors use displacement or velocity over space and time.
- The pickup signals are synthetic surface velocities. No perceptual listening test or acoustic radiation model is included. This evaluation covers the same simulated plate, excitation family and noise level.

## Reproduction

After generating the original model and training trajectories, run

```sh
source .venv/bin/activate
python -m benchmark.steel_replication outputs/steel-pilot
python -m pytest -q tests/test_steel_replication.py tests/test_steel_audio.py tests/test_steel_horizons.py
```

[Comparison](steel_energy_replication_comparison.csv) · [Per draw and amplitude](steel_energy_replication_summary.csv) · [Per position](steel_energy_replication_positions.csv) · [Audio](steel_energy_replication_audio.csv) · [Fields](steel_energy_replication_fields.csv) · [Code](steel_replication.py)
