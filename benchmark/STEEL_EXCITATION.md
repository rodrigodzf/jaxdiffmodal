# Does excitation diversity improve coupling recovery?

Gaussian training gave the best median Gaussian forecasts. Exciting all 48 modes at matched initial energy reduced full tensor error by just 0.41 percentage points. None of the three fits recovered the global interaction law.

## Results

All errors are relative norms in percent. We report the median across seeds. For each seed the rollout score is the median across six validation releases, while force errors pool all samples and modes.

| Training | Full tensor | Modes 1–10 to 1–10 | Gaussian validation force | Displacement 0–1 s | Displacement 1–4 s | Velocity 1–4 s |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 99.54 | 7.50 | 9.41 | 1.48 | 2.73 | 2.33 |
| Mixed | 99.32 | 19.22 | 20.49 | 3.23 | 3.24 | 4.50 |
| Modal | 99.13 | 40.82 | 40.59 | 11.28 | 6.84 | 14.32 |

| Training | New Gaussian releases | Random low modes | Random all modes | Inverse-frequency probes | Training displacement power in modes 11–48 |
|---|---:|---:|---:|---:|---:|
| Gaussian | 5.86 | 21.58 | 98.76 | 68.49 | 0.57 |
| Mixed | 15.77 | 38.77 | 98.06 | 67.01 | 1.14 |
| Modal | 35.49 | 58.48 | 96.34 | 69.37 | 1.96 |

The first four columns in the second table measure instantaneous force. Modal training improved full tensor error in all three seeds, yet its tensor norm was only 8.12% of the true norm. Even inverse-frequency probes showed little benefit. The mixed fit improved late displacement over Gaussian training in one of three seeds and worsened late velocity in all three.

Equalising initial energy left relatively little high-mode displacement over the sampled half-second. This experiment cannot isolate the effects of excitation, rapid high-mode decay, optimiser conditioning and limited data. A useful next control would sample earlier times and balance force losses by excitation group while keeping validation fixed.

## Matched comparison

We held the [steel plate](STEEL_PLATE.md), known linear dynamics, 32 learnt quadratic forms, optimisation settings, sample count and [validation releases](STEEL_PILOT.md) fixed. The same six Gaussian validation trajectories are used throughout this exploratory series. No independent test set was used.

- **Gaussian** uses the original 16 training positions with two peak amplitudes each. The release displacement lies in modes 1–10. The three saved 1,200-iteration fits were evaluated again.
- **Modal** uses 16 independent standard normal vectors over all 48 modes, divided by modal angular frequency to equalise expected linear potential energy before scaling. Each direction is used twice. We rescale each release to the corresponding Gaussian's total initial energy, including the quartic potential. All releases start from rest. Matching total energy couples the final amplitudes.
- **Mixed** replaces eight randomly selected pairs of Gaussian releases with their modal counterparts. The excitation draw and split use seed 20261231. The three fit seeds 42–44 share the same data. The split and the 16 modal directions were drawn once.

Each fit uses 32 half-second trajectories at 16 kHz, with 32 equally spaced force samples per trajectory. The inputs are clean modal displacements. The force targets use the eighth-order velocity derivative and known linear terms. All fits reached 1,200 L-BFGS-B iterations. The full [coupling audit](STEEL_COUPLING.md) defines the symmetric cubic tensor and the common force probes.

## Controls

Matching energy still leaves different force scales. In the mixed data, the modal half accounts for only 3.04% of the sum of squared force targets. This measures target power, not the fraction of gradient or residual loss. The objective uses a single normalisation across the 1,024 samples. In the modal data, inferred forces differ from the simulator by 0.077% in pooled relative norm. Mechanical energy decreased at every 100-frame check for all 32 modal trajectories.

## Reproduction

After generating the [pilot](STEEL_PILOT.md) including the extended Gaussian fits, run the following from the repository root.

```sh
source .venv/bin/activate
python -m benchmark.steel_excitation outputs/steel-pilot
python -m pytest -q tests/test_steel_pilot.py tests/test_plate_audit.py tests/test_strang.py
```

Use `--evaluate-only` to reuse all saved fits. The [CSV](steel_excitation.csv) records errors as fractions. Force and tensor statistics are repeated for each of the six forecast rows per fit.

[Spatial weighting and sampling windows](STEEL_SOBOLEV.md)
