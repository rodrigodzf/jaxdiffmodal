# Joint reconstruction of plate displacement and velocity

Joint reconstruction improved the displacement forecasts in every validation seed and on the second noise draw. Late waveform error remains large.

| Preprocessing | Validation 0–1 s | Validation 1–4 s | Second draw 0–1 s | Second draw 1–4 s |
|---|---:|---:|---:|---:|
| None | 37.28% | 134.15% | 31.40% | 115.84% |
| Separate splines | 31.54% | 121.26% | 29.59% | 104.91% |
| Joint spline | 12.41% | 48.12% | 16.30% | 69.21% |

The joint fit reduced the projected training error norm by 84% for displacement and 53% for velocity on draw 8150. The error in the weak acceleration target fell by only 10%. These ratios compare against clean signals in the same noisy POD coordinates. The fitted fundamental moved from 44.204 to 44.335 Hz, compared with the true 44.391 Hz. A 0.056 Hz discrepancy alone would accumulate about 0.22 cycles in four seconds for a linear oscillator. All fits reached the iteration cap.

The next comparison should keep the joint reconstruction and vary weak window duration, tracking frequency errors and phase drift alongside attenuation of higher modes.

## Matched experiment

Use the [1% noise experiment](STEEL_CHANNELS.md) with both training channels corrupted by independent Gaussian noise. Keep its 24-dimensional noisy velocity POD basis, 32 training releases, 1,024 weak equations, 32 symmetric potential factors, random initialisations and 1,200 L-BFGS-B iterations. The forecast starts from clean initial displacement and zero velocity. Denoising uses the complete half-second training record offline. Forecasts receive no future observations.

Compare three preprocessing choices before the same [weak fit](STEEL_WEAK.md).

1. Pass the original noisy observations through unchanged.
2. Fit displacement and velocity separately with degree-seven B-splines with knots every four samples (0.25 ms at 16 kHz).
3. Fit one displacement spline per projected coordinate and use its analytic time derivative as velocity. Use the same knot grid. For each release, minimise

   ‖Bc − q‖² / RMS(q)² + ‖B′c − v‖² / RMS(v)².

Here B evaluates the spline and B′ evaluates its derivative in seconds. The RMS scales come from the noisy grid over space and time, consistent with the equal relative noise assumption. Only the diagnostic comparisons use the clean projected states. The separate control uses two coefficient sets and a degree-seven velocity spline. The joint fit ties velocity to the degree-six derivative of displacement.

Errors are grid L² norms per release relative to the reference in each time window. Validation uses noise draw 8150, three positions at 0.25 and 0.5 mm and optimiser seeds 42–44. Report the median of six releases within each seed, then the median across seeds. The second comparison uses draw 9522, three different positions at 0.375 and 0.5 mm and seed 42. Both splits have been examined in earlier experiments.

## Reproduction

After the noisy weak fits, run

```sh
source .venv/bin/activate
python -m benchmark.steel_kinematic outputs/steel-pilot
python -m pytest -q tests/test_steel_kinematic.py tests/test_steel_weak.py tests/test_steel_holdout.py tests/test_steel_blind.py tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Summary](steel_energy_kinematic_summary.csv) · [Per-release forecasts](steel_energy_kinematic.csv) · [Implementation](steel_kinematic.py)
