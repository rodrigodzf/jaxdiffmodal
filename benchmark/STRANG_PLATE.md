# Strang splitting for the rectangular von Kármán plate

## Accuracy at 16 kHz

Recomputed after correcting Airy assembly and Gaussian quadrature. The previous 0.094% late error estimate for R4/8 is superseded. All twelve DOP853 trajectories have the expected initial displacement, zero initial velocity, finite values and monotonically decreasing mechanical energy. See the [spatial checks](PLATE_MODES.md) for the limits of this reduced model.

Each entry is the worst relative L2 error (%) across 12 releases and both modal displacement and velocity. Each channel is normalised separately by its reference norm over time and modes. The 16-step column pools 64 windows per release, initialised from DOP853 states across the first second. The other columns measure one continuous rollout from rest, with no reset at 1 s. The initial state is excluded.

| Method | 16 steps | 0 to 1 s | 1 to 4 s | Median CPU ms |
|---|---:|---:|---:|---:|
| S1 | 0.2974 | 48.58 | 103.3 | 24.4 |
| S2 | 0.07324 | 12.06 | 29.73 | 34.5 |
| R1/2 | 0.001717 | 7.47 | 26.17 | 58.9 |
| S4 | 0.01824 | 2.996 | 7.344 | 55.4 |
| R2/4 | 0.0001014 | 0.5453 | 1.893 | 90.1 |
| S8 | 0.004557 | 0.7477 | 1.825 | 120.4 |
| R4/8 | 6.256e-06 | 0.03415 | 0.117 | 176.1 |
| StepR1/2 | 0.002168 | 8.532 | 14.89 | 1082.1 |
| StepR2/4 | 0.0001291 | 0.4986 | 0.8608 | 1056.8 |
| StepR4/8 | 7.972e-06 | 0.03064 | 0.05297 | 1195.3 |

S denotes Strang substeps per output sample. R combines two independently integrated trajectories as (4 fine − coarse) / 3. StepR starts both solvers from the same state each sample and feeds back the extrapolated state. Other benchmarks ran concurrently, so timings are indicative. Timings cover one warmed four-second JAX forward pass per release. R sums both solver times and excludes array combination. StepR repeatedly invokes the two-frame solver inside a scan, so its timings apply only to this prototype.

## Choosing a solver

- For 16-step windows (1 ms), S2 kept the error below 0.074%. Doubling substeps roughly quartered this error, consistent with second-order convergence.
- Across the full amplitude range, R4/8 reached 0.117% late error. StepR4/8 reduced that to 0.053% at higher cost.
- Amplitude matters. At peaks up to 0.5 mm, R2/4 reached only 0.00154% worst late error. Including 1 mm raised it to 1.89%. Check further positions and amplitudes before treating these maxima as bounds.

## Reproduction

Run from the repository root.

```sh
source .venv/bin/activate
python -m benchmark.strang_plate /tmp/pmj-vk-strang
```

Use `--reuse` only with unchanged system and reference settings. [Raw CSV](strang_plate.csv) errors are fractions. Case numbers follow the centre order in [the script](strang_plate.py), with peak amplitude varying fastest.

The benchmark uses float64, default rectangular PlateParameters, 10 transverse modes, 10 Airy stress modes and simple modal damping. Gaussian releases have 20 mm standard deviation and zero initial velocity. The projected displacement is scaled to 0.05, 0.25, 0.5 or 1 mm peak on a 101 by 151 grid at each of three centres.

SciPy DOP853 uses an independent NumPy force calculation with the same coupling tensor. Tightening relative tolerance from 1e-11 to 2e-13 on the final 1 mm case changed the rollout by less than 2.5e-9 in relative norm. This tests temporal integration for a fixed modal truncation. Physical parameters, spatial convergence and training performance need separate checks.
