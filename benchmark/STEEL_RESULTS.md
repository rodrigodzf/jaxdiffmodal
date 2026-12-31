# Learning nonlinear steel plate sounds from noisy measurements

**Research question.** Can a reduced model learnt from noisy displacement and velocity fields reproduce the sound of a simulated von Kármán plate at release positions withheld from training?

**Main result.** Late-decay calibration, progressive amplitude training and 256-step refinement gave the lowest median four-second spectral magnitude error in this comparison. It fell from **3.81% to 3.13%** relative to the original 256-step fit. The combined model improved this metric on all five training-noise draws and at all 12 positions after pooling draws, amplitudes and pickups within each position. The result concerns simulated surface velocity. Perceptual equivalence remains untested.

## Musical acoustics results

All rows use the same release positions, amplitudes, pickups, noise draws and optimiser seed. Lower is better. The attack covers the first 250 ms. Level error is the mean absolute difference between 100 ms RMS levels.

| Training schedule | Full spectrum | Attack | Attack ≥500 Hz | Level error | Displacement, 1–4 s |
|---|---:|---:|---:|---:|---:|
| Multiscale weak fit | 4.44% | 3.06% | 41.03% | 0.18 dB | 36.90% |
| Late decay, then all amplitudes | 3.90% | **2.74%** | 32.66% | 0.20 dB | 31.46% |
| Quietest samples, then progressive amplitudes | 3.71% | 3.03% | 37.91% | **0.17 dB** | 26.04% |
| Late decay, then progressive amplitudes | 3.81% | 2.92% | 38.01% | 0.19 dB | 26.34% |
| Original multiscale fit + 256 steps | 3.81% | 3.14% | 38.11% | 0.34 dB | 15.69% |
| Late decay + progressive amplitudes + 256 steps | **3.13%** | 2.86% | **32.38%** | 0.26 dB | **10.65%** |

The combined fit had a spectral cosine similarity of 0.99955 and a median strongest-peak error of 0.14 cents. The strongest peak can switch between partials. It is not a measure of perceived pitch. Above 500 Hz the median reference power fraction during the attack was only 0.36%. The relatively large error within this band warrants separate listening checks even when the full spectrum agrees closely.

### Effect of release strength

| Peak displacement | Original 256 spectrum | Combined spectrum | Original 256 attack | Combined attack |
|---|---:|---:|---:|---:|
| 0.25 mm | 2.94% | 2.40% | 1.81% | 1.47% |
| 0.50 mm | 5.30% | 4.66% | 4.98% | 4.44% |

The stronger release remains harder to reproduce, especially at onset. For a fixed release shape, doubling displacement multiplies the initial cubic-to-linear force ratio by four. This comparison alone cannot separate coupling error, modal truncation and errors in the recovered linear parameters.

### What the paired comparisons establish

- **Changing the training schedule at fixed rollout horizon.** Spectral error ranged from 3.04% to 3.68% for the combined fit and 3.53% to 4.28% for the original 256-step fit. The median paired reduction was 0.48 percentage points. The difference between the two overall medians was 0.67 percentage points before rounding the displayed values.
- **Adding refinement after the curriculum.** Spectral error improved on three draws and worsened on two. The median level error rose from 0.19 to 0.26 dB. The [per-draw comparison](STEEL_COMBINED.md) shows the spread.
- **Changing the evaluation metric.** The combined model led on full-signal magnitude error. The late-start model with an immediate jump to all amplitudes led on attack magnitude error. The quiet-start progressive model tracked the level envelope most closely.

## Experiment record

The [simulator](STEEL_PLATE.md) represents a simply supported 200 × 300 × 0.5 mm steel plate with zero applied tension. The reference uses 48 transverse modes and 128 Airy stress functions. Gaussian releases start at rest and are projected onto the first ten transverse modes. Sampling is at 16 kHz.

1. **Observations.** Use 32 half-second releases from 16 training positions and two peak displacements. Add independent Gaussian noise at 1% of each channel's spatial and temporal RMS per release on a 12 × 16 grid. Estimate a 24-dimensional velocity POD subspace from the full training records and [jointly reconstruct displacement and velocity](STEEL_KINEMATIC.md) with a shared spline satisfying v = dq/dt.
2. **Linear calibration.** Fit symmetric stiffness and a shared damping ratio using the last eight of 32 sample centres per release. This is a decaying, weakly nonlinear regime. The [curriculum controls](STEEL_CURRICULUM.md) show that the quietest samples gave better initial dominant frequencies, while late samples gave better initial frequencies above 500 Hz.
3. **Cubic coupling.** Use 32 symmetric matrices to represent the restoring force as a sum of terms (qᵀBᵣq)Bᵣq. Freeze linear parameters for 150 iterations on the lowest 62.5% of local displacement RMS values and another 150 on all samples. Jointly fit for 900 iterations using [normalised weak equations](STEEL_MULTISCALE.md) over 0.75, 1.5 and 3 ms.
4. **Forecast refinement.** Keep spatial modes fixed. Update frequencies, damping and coupling together for 60 iterations with equal initial weight on the weak and [256-step rollout losses](STEEL_HORIZONS.md). Each rollout spans 16 ms. Spectral metrics enter evaluation only.
5. **Evaluation.** Start clean four-second forecasts at 12 positions withheld from training, each at both training amplitudes. Take virtual velocity pickups at fractional coordinates (5/13, 7/17), (9/13, 5/17) and (3/13, 12/17). Average the relative magnitude spectrogram errors for 256, 1,024 and 4,096 sample Hann windows with 75% overlap. For each draw, take the median over 72 pickup signals for spectral metrics and over 24 releases for full-grid metrics. Then take the median over draws 28101–28105. The [replication protocol](STEEL_REPLICATION.md) details the position exclusions.

## Interpretation and limits

The five noise draws share the same training releases, evaluation positions and optimiser seed 42. The 360 pickup signals per model variant share 24 physical reference releases. These are exploratory comparisons because the same evaluation set informed several design decisions. A confirmatory study would require an untouched set of release positions and noise draws, with multiple optimiser seeds.

The [mode and force recovery study](STEEL_MODE_RECOVERY.md) concerns the earlier 256-step model on different draws. Its dominant-mode accuracy should not be attributed to the combined fit. The current experiment measures predictive behaviour for one simulated plate and one family of initial conditions. It does not establish unique physical coupling coefficients, transfer to recordings or perceptual indistinguishability.

## Evidence and reproduction

[Paired comparisons](steel_energy_combined_comparison.csv) · [Per draw and amplitude](steel_energy_combined_summary.csv) · [Pickup measurements](steel_energy_combined_audio.csv) · [Grid errors](steel_energy_combined_fields.csv) · [Training changes](steel_energy_combined_changes.csv) · [Experiment code](steel_combined.py)

From the repository root, the following commands regenerate the supporting experiments. They write checkpoints under the output directory and update the benchmark CSVs.

```sh
source .venv/bin/activate
python -m benchmark.steel_pilot outputs/steel-pilot
python -m benchmark.steel_training outputs/steel-pilot
python -m benchmark.steel_replication outputs/steel-pilot
python -m benchmark.steel_curriculum outputs/steel-pilot
python -m benchmark.steel_combined outputs/steel-pilot
```

With those checkpoints and prior comparison tables available, use `python -m benchmark.steel_combined outputs/steel-pilot --score-only` to regenerate the combined evaluation and listening player without fitting. Open `outputs/steel-pilot/combined-listening.html` locally for the 24 releases from draw 28101 at the first pickup. Every release uses a shared gain across its reference and predictions. The clips omit acoustic radiation, microphone response and room acoustics. No listener responses have been collected.
