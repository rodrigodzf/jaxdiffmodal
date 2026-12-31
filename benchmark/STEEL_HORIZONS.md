# Longer rollouts with the multiscale weak loss

Both horizons improved median late displacement on both noise draws. Use 256 steps as the working default. It requires half as many simulated steps per update and produced lower median late velocity error on both draws. The difference in median late validation displacement between horizons was only 0.08 percentage points.

| Model | Validation displacement 0–1 s | Validation displacement 1–4 s | Validation velocity 1–4 s | Second draw displacement 1–4 s | Second draw velocity 1–4 s |
|---|---:|---:|---:|---:|---:|
| Multiscale | 4.97% | 19.99% | 16.56% | 17.88% | 15.31% |
| Plus 256 steps | 4.41% | 12.22% | 11.78% | 7.74% | 9.31% |
| Plus 512 steps | 6.13% | 12.30% | 14.38% | 8.15% | 11.57% |

Late validation displacement medians for seeds 42, 43 and 44 were 8.18%, 22.05% and 19.99% before refinement, 5.88%, 23.41% and 12.22% at 256 steps, and 15.30%, 12.30% and 11.85% at 512 steps. Each horizon worsened one seed. First-second validation velocity also deteriorated from 6.78% to 7.78% and 8.52% respectively.

All eight fits reached the 60-iteration cap. Rollout training loss fell by 34–40% and weak loss rose by 6–7%. The projected 32 ms restart displacement error improved from 1.10% to 0.85% and 0.86% respectively on validation. A new set of training noise draws and release centres would help quantify sensitivity to seed and noise.

## Matched experiment

Start each fine-tune from the [multiscale fit](STEEL_MULTISCALE.md) on the same 32 training releases with 1% noise on both channels and joint spline reconstruction. Keep the 24 spatial modes fixed. Update the frequencies, shared damping coefficient and 32 symmetric coupling matrices together. Use 60 full-batch L-BFGS-B iterations per fit.

The objective is ½ W/W₀ + ½ R/R₀. W is the mean squared residual over 0.75, 1.5 and 3 ms Hann windows with the original training-only normalisation. W₀ is its value at the saved starting model. Evaluate the weak equations at the current dynamics, with the cubic force rotated back to the original POD basis for the window averages. R is the mean of the relative squared displacement and velocity errors over all future samples and training windows. R₀ is the starting value for that horizon. Both denominators stay fixed. Equal initial weighting allows either component to increase.

Sample eight starts per release from eight equal time bins with seed 124, excluding the first and last 16 samples and leaving room for 512 steps. Both horizons use the same 256 initial states. The 256-step targets are the first half of the 512-step targets. At 16 kHz these cover 16 and 32 ms, about 0.71 and 1.42 fundamental periods. Both use two Strang substeps per sample. The training implementation combines adjacent half kicks and uses the analytic underdamped linear flow. Regression tests compare 512 steps with the existing solver and verify the combined gradient against finite differences.

The [32-step experiment](STEEL_ROLLOUT.md) replaced the weak objective and used different start positions. It cannot isolate the effect of horizon from the effect of retaining the weak objective.

## Evaluation

Full-grid relative L² errors are computed per clean four-second release, then summarised by the median over six releases and the median over optimiser seeds. Validation uses draw 8150 and seeds 42–44. Draw 9522 uses different positions and amplitudes and seed 42 only. Both sets have been examined in earlier studies.

The restart diagnostic uses 32 evenly spaced clean projected initial states per evaluation release in the first half-second. Errors at each horizon pool all future samples, retained modes and 192 starts before taking the relative L² norm. This diagnostic excludes spatial projection error. Training loss ratios in the diagnostics compare each final component against its starting value.

## Reproduction

After multiscale training, run

```sh
source .venv/bin/activate
python -m benchmark.steel_horizons outputs/steel-pilot
python -m pytest -q tests/test_steel_horizons.py tests/test_steel_rollout.py
```

[Summary](steel_energy_horizons_summary.csv) · [Per-release forecasts](steel_energy_horizons.csv) · [Training and restart diagnostics](steel_energy_horizons_diagnostics.csv) · [Code](steel_horizons.py)
