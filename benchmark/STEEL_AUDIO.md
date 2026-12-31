# What does the plate model sound like?

The 256-step prediction follows the strongest spectral peak and the overall level closely. The main discrepancy is the distribution of higher partials during the attack. The weak-only model is competitive on magnitude spectra despite its larger time-domain displacement error.

| Fit | Magnitude error | Cosine | Level MAE | Strongest peak error | Attack error above 500 Hz |
|---|---:|---:|---:|---:|---:|
| Multiscale | 3.78% | 0.99917 | 0.09 dB | 0.80 cents | 38.30% |
| Plus 256 | 4.00% | 0.99933 | 0.29 dB | 0.52 cents | 37.60% |
| Plus 512 | 4.33% | 0.99923 | 0.38 dB | 0.58 cents | 37.00% |

These are validation medians across 18 release and pickup pairs per seed, then three seeds. On the second draw with one seed, 256-step magnitude error was 5.51%, level MAE 0.16 dB and strongest peak error 0.42 cents. Median fraction of frames within 10 cents was 98.3% on both sets. The largest spectral peak can switch between plate partials and is not a perceptual pitch estimate.

Above 500 Hz the median fraction of reference attack spectral power was 0.55% on validation and 1.56% on the second set. The 256-step model's level in that band differed by a median −0.44 and −0.31 dB respectively. The relative spectral error in this weak band measures differences in the distribution of magnitude across frequency and time, not an equivalent loss of brightness. Audibility requires listening.

## Protocol

Sample surface velocity on the 12 × 16 interior grid at indices (5,7), (9,5) and (3,12), one-based. These are virtual contact pickups. No radiation, microphone response or room is modelled. Use clean initial conditions and four-second forecasts from the [1% noise study](STEEL_HORIZONS.md).

Compute relative Frobenius error and cosine similarity between magnitude spectrograms over the whole signal. Average metrics over 256, 1024 and 4096 sample periodic Hann windows with 75% overlap. Full frames only, no boundary padding. Compare attack (first 250 ms) with a 1024-sample window. Measure level differences in non-overlapping 100 ms RMS blocks. Track the largest peak using 4096 samples, fourfold zero padding and quadratic interpolation in log magnitude. These metrics ignore explicit phase differences but interference can still affect magnitudes.

## Listening

Open the generated offline plate-listening.html. Use A for reference, B for prediction and X for either clip at random. Guess after listening. The player uses seed 42, pickup (5/13, 7/17), a common gain across all models and reference per release, and a 10 ms end fade. Plots use RMS spectra from 2048-sample frames. WAV examples correspond to the first set, second position, 0.5 mm. No human listening results have been collected.

```sh
source .venv/bin/activate
python -m benchmark.steel_audio outputs/steel-pilot
python -m pytest -q tests/test_steel_audio.py
```

[Metrics](steel_energy_audio_summary.csv) · [Per pickup](steel_energy_audio.csv) · [Code](steel_audio.py)
