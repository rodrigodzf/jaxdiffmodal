# Spatial refinement of the nonlinear rectangular plate

The original 10 transverse and 10 Airy modes are adequate for a controlled reduced model. Their trajectories change substantially under refinement. The [time integration check](STRANG_PLATE.md) measured accuracy within that fixed model.

## Protocol

Three centres from the integrator benchmark, three peak displacements, zero initial velocity, float64 and 16 kHz. We compare the first 16 and 800 steps from release (1 and 50 ms). All runs use whole-trajectory Richardson 2/4 unless specified. Each table reports the maximum relative L2 difference (%) over three positions and two channels. Displacement and velocity are normalised separately over time and modes. Missing modes are padded with zeros. The raw CSV also scores only the lowest ten modes to isolate changes in shared coordinates.

The finest transverse model contains all 87 linear modes below 8 kHz for these parameters. This is a finite comparison model. Higher modes could still affect lower modes through nonlinear coupling.

## Projecting a physical Gaussian

We project the same 20 mm standard deviation Gaussian onto each basis without rescaling after projection. This holds the physical input fixed. The following comparisons hold the Airy basis at 16 functions per axis and use 87 transverse and 128 retained Airy modes as the reference.

| Transverse | Airy | 0.25 mm, 50 ms | 0.5 mm, 50 ms | 1 mm, 50 ms |
|---:|---:|---:|---:|---:|
| 10 | 128 | 94.79 | 115.05 | 132.46 |
| 24 | 128 | 70.75 | 92.39 | 161.72 |
| 48 | 128 | 32.25 | 38.15 | 64.70 |
| 64 | 128 | 19.85 | 22.91 | 36.13 |
| 87 | 10 | 31.53 | 108.35 | 149.30 |
| 87 | 32 | 11.87 | 47.85 | 134.89 |
| 87 | 64 | 3.01 | 12.75 | 60.55 |
| 87 | 96 | 0.59 | 2.59 | 15.10 |

At 0.5 mm, 64 versus 87 transverse modes gives 5.08% displacement and 22.91% velocity differences. With 24 Airy basis functions per axis and 87 transverse modes, increasing retained Airy modes from 192 to 256 changes the result by 0.126% at 0.5 mm and 0.730% at 1 mm.

## Identical band-limited releases

We reuse the original ten-mode projected and peak-normalised initial states, setting every other coefficient to zero. Differences now arise during evolution. The comparison uses 87 transverse and 256 retained Airy modes with 24 basis functions per axis. The first row uses the original 10-function basis. All other rows use 24.

| Transverse | Airy | 0.5 mm, 1 ms | 0.25 mm, 50 ms | 0.5 mm, 50 ms | 1 mm, 50 ms |
|---:|---:|---:|---:|---:|---:|
| 10 | 10 | 8.25 | 23.59 | 80.79 | 119.94 |
| 48 | 128 | 0.53 | 0.10 | 0.66 | 15.33 |
| 48 | 192 | 0.53 | 0.10 | 0.68 | 15.64 |
| 64 | 256 | 0.18 | 0.03 | 0.19 | 5.13 |

For a controlled 50 ms pilot, 48 transverse and 192 Airy modes with ten-mode releases up to 0.5 mm are a candidate. The extra 64 Airy modes over 128 do not improve the worst result here. Neither this test nor the temporal benchmark establishes convergence over seconds at this resolution.

## Implementation and data audit

These results supersede the first sweep. The legacy MATLAB comparison helper discards part of each eigenvector. The raw two-dimensional mass matrix also had a condition number near 4e18 at basis size 20. The [simulation code](../jaxdiffmodal/coupling.py) now orthonormalises the one-dimensional clamped basis by weighted QR before forming products, solves the symmetric stiffness problem and keeps every row of each retained eigenvector. Gaussian coefficients use 96-point Gauss–Legendre quadrature on each axis.

- At fixed 87/128 and 0.5 mm, refining the basis from 16 to 20 changes the 50 ms result by 0.423%. The old calculation gave 31.85%. The projection was also refined between runs.
- The [audit tests](../tests/test_plate_audit.py) compare the nonlinear acceleration with a direct static Airy solve on a small basis, check the quartic energy gradient and verify mode indices, frequencies and Gaussian projections against adaptive quadrature.
- Switching Richardson 2/4 to 4/8 for the 87/256 physical Gaussian changes the 50 ms result by up to 0.050% at 0.5 mm and 2.16% at 1 mm. For the band-limited 87/128 case the corresponding differences are 0.00053% and 0.0121%.
- The synthetic plate keeps the repository defaults of 2 TPa Young’s modulus, 7800 kg/m³ density, 0.5 mm thickness, 100 N/m tension and a velocity coefficient of 0.001 times angular frequency. The [MATLAB example](../tests/mainRectangularCustom_reference.m) uses 7850 kg/m³ and a different damping convention. Its linear model omits tension. No experimental calibration or MATLAB trajectory comparison was performed.

## Reproduction

```sh
source .venv/bin/activate
python -m benchmark.plate_modes
```

[Script](plate_modes.py) and [raw results](plate_modes.csv). CSV errors are fractions. Reference runs use 87 transverse modes and Richardson 2/4. The centre index is zero-based.
