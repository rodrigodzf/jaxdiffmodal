# Spatial weighting and early sampling for steel plate coupling

**Sampling time mattered more than spatial weighting.** For every loss and seed, the shorter window improved full tensor error and Gaussian validation force error, but worsened both late forecast errors. None of the tested conditions recovered the full coupling tensor.

## Results

Relative errors in percent, with the same unweighted evaluation metrics for every fit. Force errors pool the six Gaussian validation trajectories. Forecasts use the median of those six per seed, then the median across seeds 42–44. Late covers seconds 1–4 with no resets. The tensor metric compares the [symmetric cubic coefficients](STEEL_COUPLING.md).

| Sample window | Force loss | Full tensor | Validation force | Force in modes 11–48 | Late displacement | Late velocity |
|---|---|---:|---:|---:|---:|---:|
| 500 ms | L² | 99.32 | 20.49 | 26.56 | 3.24 | 4.50 |
| 500 ms | H¹ | 99.29 | 20.29 | 26.06 | 3.30 | 5.26 |
| 500 ms | H² | 99.31 | 22.55 | 28.63 | 6.50 | 7.66 |
| 50 ms | L² | 96.49 | 15.91 | 20.66 | 11.58 | 11.64 |
| 50 ms | H¹ | 96.88 | 17.18 | 22.07 | 15.24 | 14.95 |
| 50 ms | H² | 97.25 | 18.52 | 23.27 | 12.47 | 11.87 |

With L², early sampling reduced the coefficient error for interactions entirely within the lowest ten modes from 19.22% to 9.39%. On random inverse-frequency probes the force error fell from 67.01% to 57.32%. Even so, early sampling gave worse free forecasts on the validation releases. These results concern regression of instantaneous forces. They do not measure Sobolev weighting in a multistep training objective.

I would keep 500 ms L² for forecasting on this mixed set and next compare a split schedule with 16 samples in the first 50 ms and 16 in the remaining 450 ms. The Gaussian-only baseline from the earlier study still has lower median late displacement error (2.73%). All fits reached the 1,200-iteration cap. The three seeds share the same data and the validation positions have been used in prior experiments.

## Design

We crossed three spatial losses with two sampling windows. Every condition uses the same [mixed training set](STEEL_EXCITATION.md) of 16 Gaussian and 16 energy-matched modal releases. The simulator retains 48 displacement modes and 128 Airy modes. All fits use 32 dense symmetric quadratic forms, known linear dynamics, 1,024 samples and the same three initialisations. No data are regenerated.

At 16 kHz we take 32 equally spaced sample indices per release within either 500 ms or 50 ms. The eighth-order velocity derivative uses four neighbours on each side inside the chosen window. This changes both the sampled times and their density. Validation stays fixed, including the first 500 ms of force samples and six free Gaussian rollouts of four seconds each.

For sine mode (i,j), let λ = (πi/Lx)² + (πj/Ly)² with lengths in metres. We weight the squared nonlinear force residual in each output mode by 1 for L², 1 + λ for H¹ and 1 + λ + λ² for H². The objective divides the weighted sum by the training targets' weighted squared norm. We keep the original 500 ms force scale for parameter initialisation across all six conditions. The highest-to-lowest mode weight ratio is 32.5 for H¹ and 1,061 for H². This emphasises higher output modes. It does not directly weight input interactions or equalise excitation groups.

## Data checks

| Window | Displacement power above mode 10 | Modal share of L² target power | H¹ | H² |
|---|---:|---:|---:|---:|
| 500 ms | 1.14% | 3.04% | 4.14% | 5.97% |
| 50 ms | 2.44% | 5.40% | 7.87% | 10.93% |

Target power describes the denominator of the loss. It does not determine the contribution to the gradient. The largest relative discrepancy between inferred and exact training forces was 0.072% in the corresponding weighted norm.

## Reproduction

Run after the [mixed excitation study](STEEL_EXCITATION.md). The 500 ms L² checkpoints are reused. The remaining 15 fits are generated locally.

```sh
source .venv/bin/activate
python -m benchmark.steel_sobolev outputs/steel-pilot
python -m pytest -q tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

[Code](steel_sobolev.py) and [raw results](steel_sobolev.csv). Use `--evaluate-only` for existing checkpoints. The CSV stores errors as fractions. Force and tensor statistics repeat across the six rollout rows for each fit.

[Energy-based mode selection and forecasts](STEEL_ENERGY.md)
