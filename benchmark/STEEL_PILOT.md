# How many quadratic forms does the steel plate need?

The single-form model that worked on the nonlinear string gave poor free forecasts on this plate. Thirty-two learnt forms gave the lowest median displacement and velocity errors over seconds 1–4 among the dense models tested. The experiment tests predictive capacity with known modes and linear dynamics. It cannot identify a unique physical number of stress variables.

![Held-out forecast errors by model size](steel_pilot.svg)

## Four-second forecasts

Relative L2 errors in percent. Each seed contributes the median of six free rollouts, then we take the median across seeds 42–44. Force errors pool samples and modes before taking the median across seeds. The linear baseline is deterministic. Every forecast starts from the true release and uses no further observations.

| Dense forms | Iterations | Validation force | Displacement, 50 ms | Displacement, first second | Displacement, 1–4 s | Velocity, 1–4 s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 100 | 48.30 | 113.64 | 106.90 | 106.83 |
| 1 | 400 | 79.87 | 17.06 | 89.53 | 115.92 | 117.17 |
| 4 | 400 | 48.42 | 5.44 | 25.43 | 44.48 | 49.53 |
| 8 | 400 | 28.61 | 3.51 | 15.89 | 20.78 | 26.18 |
| 16 | 400 | 16.87 | 1.32 | 3.32 | 5.26 | 4.92 |
| 32 | 400 | 14.35 | 0.96 | 2.76 | 3.02 | 3.49 |
| 1 | 1,200 | 81.20 | 16.85 | 88.78 | 116.76 | 116.65 |
| 16 | 1,200 | 12.48 | 0.98 | 3.40 | 3.60 | 4.62 |
| 32 | 1,200 | 9.41 | 0.49 | 1.48 | 2.73 | 2.33 |

## Paired comparison of 16 and 32 forms

At 400 iterations, 32 forms improved both late errors for every seed. At 1,200 iterations they improved late displacement for 14 of 18 paired rollouts and velocity for 17 of 18. These are six releases repeated across three seeds. Seed 43 had a slightly higher median late displacement error with 32 forms (2.73% versus 2.68%). The other two seeds improved.

| Peak | 16 forms, displacement | 32 forms, displacement | 16 forms, velocity | 32 forms, velocity |
|---|---:|---:|---:|---:|
| 0.25 mm | 1.98% | 1.05% | 1.72% | 0.94% |
| 0.5 mm | 5.94% | 5.02% | 7.08% | 5.16% |

The amplitude breakdown uses seconds 1–4 at 1,200 iterations. The worst individual displacement error fell from 12.14% to 10.04%. All nonlinear fits reached the L-BFGS-B iteration limit. Doubling the number of forms doubles the number of symmetric matrix coefficients, from 18,816 to 37,632. The comparisons match iteration budgets and initialisation seeds. They do not establish equal compute cost or convergence.

[Dense fits](steel_fit_diverse.csv) and [extended fits](steel_fit_extended.csv) contain fractional errors. The force columns are pooled across releases and repeated on each row of a fit.

## Design

- [Nominal steel plate](STEEL_PLATE.md), 48 transverse and 128 Airy modes, 24 clamped trial functions per axis. The first 10 transverse modes receive a 20 mm Gaussian, scaled after projection to 0.25 or 0.5 mm, with zero initial velocity. Outputs are float64 modal displacement and velocity at 16 kHz. Richardson combines independent Strang runs with two and four substeps.
- Train on 32 half-second releases from 16 centres drawn uniformly from the central 60% of each dimension with seed 2026. Evaluate at (0.31, 0.37), (0.47, 0.62) and (0.68, 0.53) in fractional coordinates. These validation positions also informed the earlier numerical study. There is no independent test set.
- Fit 1,024 samples, 32 per training release, spaced across the first half-second. Infer the nonlinear restoring force from the negative velocity derivative minus the known damping and stiffness terms. Use an eighth-order centred difference with four neighbours on each side. This requires clean velocity data. No simulator coupling tensors enter fitting.
- Each form contributes (qᵀBq)Bq to the force with a learnt symmetric 48 by 48 matrix B. Minimise squared force residuals divided by training force power. Displacement is expressed in units of 0.1 mm during optimisation. There is no Sobolev weighting or multistep training. Forecast with two Strang substeps per output. Early covers frames 1–15,999 and late covers frames 16,000–63,999.
- The [reflection control](steel_fit_symmetric.csv) assigns forms cyclically to four reflection parity classes using known sine indices. At 16 forms and 400 iterations it reduced validation force error from 16.87% to 12.38%, while late displacement error rose from 5.26% to 6.16%. Better force regression alone did not guarantee better forecasts.
- The [preliminary two-centre fit](steel_fit_pair.csv) uses the first two validation positions for fitting and only the third for evaluation. It is separate from the main study. With eight forms and seed 42 the third-position force error was 88.30%. With the larger set at equal sample count it was 36.42%. The locations and temporal sampling also changed.

## Numerical checks

The [audit](steel_validation.py) checked finite states, initial conditions, disjoint training and validation centres, and decreasing mechanical energy every 100 samples. Inferred forces differed from the simulator by 0.000282% on training samples and 0.000363% on validation samples. The following comparisons take the maximum across the six validation releases and both channels. Missing high modes are padded with zeros.

| Comparison | First 50 ms | First second | Seconds 1–4 |
|---|---:|---:|---:|
| Two substeps versus Richardson 2/4 at 48/128 | 0.0114% | 0.0187% | 0.0263% |
| 48/128 versus 64/256 | 0.3544% | 0.2116% | 0.0694% |
| 48/128 versus 128/256 | 0.3745% | 0.2197% | 0.0639% |

Both spatial comparisons use Richardson 2/4. The finest comparison still truncates the spectrum. These differences support the reduced model for the six tested releases. They cannot establish accuracy for unrestricted Gaussian releases, higher amplitudes or measurements on a real plate. [Per-release comparisons](steel_validation.csv) are fractions.

## Reproduce locally

Run from the repository root. Large arrays and learnt matrices stay under the ignored output directory.

```sh
source .venv/bin/activate
folder=outputs/steel-pilot
python -m benchmark.steel_pilot "$folder"
python -m benchmark.steel_training "$folder"
python -m benchmark.steel_validation "$folder"
for setting in pair diverse symmetric extended
do
    python -m benchmark.steel_fit "$folder" "$setting"
done
MPLBACKEND=Agg uv run --no-sync --with matplotlib python -m benchmark.steel_report
python -m pytest -q tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Coupling recovery and force probes](STEEL_COUPLING.md)
