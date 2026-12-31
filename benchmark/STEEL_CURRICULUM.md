# Does learning the quiet regime first improve plate identification?

The progressive schedule yielded the lowest median full-signal spectral error. The late start followed by an immediate jump to all amplitudes reduced attack error versus the original baseline and the restart control on all five draws. No schedule dominated every measure.

| Schedule | Full spectrum | Attack | Attack at 0.5 mm | Attack above 500 Hz | Late displacement |
|---|---:|---:|---:|---:|---:|
| Joint baseline | 4.44% | 3.06% | 5.57% | 41.03% | 36.90% |
| Restart control | 4.19% | 3.07% | 5.29% | 40.24% | 34.95% |
| Late then jump | 3.90% | 2.74% | 4.86% | 32.66% | 31.46% |
| Quiet then jump | 4.07% | 2.89% | 5.09% | 35.05% | 31.55% |
| Progressive | 3.71% | 3.03% | 5.06% | 37.91% | 26.04% |

## Linear initialisation

| Samples | Cubic / linear force | Median frequency error, dominant ten | Median frequency error, above 500 Hz |
|---|---:|---:|---:|
| All | 8.08% | 3.14 Hz | 24.36 Hz |
| Last quarter | 1.28% | 0.57 Hz | 14.85 Hz |
| Quietest quarter | 0.39% | 0.20 Hz | 33.71 Hz |

The quietest windows gave the most accurate initial dominant frequencies but the least accurate initial upper frequencies. After joint refinement the late-start fit had the lowest median error above 500 Hz (3.29 Hz compared with 5.45 Hz for the baseline). This is consistent with the attack results. It does not establish a causal link or perceptual preference.

## Protocol

Reuse the [five 1% training-noise draws and 12 evaluation positions](STEEL_REPLICATION.md), two amplitudes per position and three virtual velocity pickups. All methods use the same velocity POD subspace from the full training records, joint spline reconstruction, seed 42, normalised 0.75, 1.5 and 3 ms weak equations, and 1,200 L-BFGS-B iterations. The final rotation within the 24-dimensional POD subspace is learnt. No spectral training or rollout fine-tuning is included here. The evaluation positions were excluded from fitting but were examined in the earlier replication.

Rank 1,024 training centres by the RMS norm of the reconstructed displacement over a local 25 ms window. Shift the window inward at the endpoints. This is a measured amplitude proxy, independent of the simulator's true modes. The quietest quarter and the latest quarter each contain 256 centres. The latter uses the last eight centres from every half-second training record. These are decaying oscillations with a finite noise floor.

| Schedule | Linear-only fit | First 150 iterations | Next 150 | Final 900 |
|---|---|---|---|---|
| Joint baseline | All samples | Joint, all | Joint, all | Joint, all |
| Restart control | All samples | Joint, all | Joint, all | Joint, all |
| Late then jump | Latest quarter | Cubic only, all | Cubic only, all | Joint, all |
| Quiet then jump | Quietest quarter | Cubic only, all | Cubic only, all | Joint, all |
| Progressive | Quietest quarter | Cubic only, lowest 62.5% | Cubic only, all | Joint, all |

The baseline keeps optimiser history throughout. All other methods restart L-BFGS-B at iterations 150 and 300, retaining the fitted parameters. The staged fits hold stiffness and damping fixed for the first 300 iterations. In the joint phase the existing symmetric linear solver re-estimates stiffness and shared damping for each proposed cubic force. The linear starting point therefore influences the final fit through the learnt coupling. The multiscale normalisation and initial coupling draw are identical across schedules.

For each draw, report median magnitude STFT error across release and pickup pairs and median grid displacement error across releases. Then take the median across draws. The attack covers 0–250 ms, the full spectrum covers four seconds and late displacement covers 1–4 s. The diagnostic force ratio is the pooled norm of the simulator cubic force divided by the pooled norm of the linear stiffness force at selected centres, computed after fitting. Frequency labels are assigned by spatial overlap. The top ten modes by training energy coincide with the first ten by frequency here.

## Reproduction

After the replication benchmark, run

```sh
source .venv/bin/activate
python -m benchmark.steel_curriculum outputs/steel-pilot
python -m pytest -q tests/test_steel_curriculum.py tests/test_steel_replication.py
```

[Summary](steel_energy_curriculum_summary.csv) · [Identification diagnostics](steel_energy_curriculum_diagnostics.csv) · [Pickup results](steel_energy_curriculum_audio.csv) · [Field results](steel_energy_curriculum_fields.csv) · [Code](steel_curriculum.py)
