# Short rollout fine-tuning at 1% training noise

Keep the [multiscale model](STEEL_MULTISCALE.md) for long forecasts. Both forms of fine-tuning increased median late displacement error for every paired seed and noise draw.

| Parameters updated | Validation 0–1 s | Validation 1–4 s | Second draw 0–1 s | Second draw 1–4 s |
|---|---:|---:|---:|---:|
| None | 4.97% | 19.99% | 5.72% | 17.88% |
| Frequencies and shared damping | 13.34% | 59.08% | 6.84% | 21.35% |
| Also cubic coupling | 8.70% | 39.16% | 10.05% | 37.47% |

These are full-grid relative displacement errors per release, median over six releases and then over optimiser seeds. Validation uses draw 8150 and seeds 42–44. The second comparison uses draw 9522, different positions and amplitudes and seed 42 only. Both were used in previous comparisons. The joint fit also increased median late validation velocity error from 16.56% to 33.03%.

## Did short forecasts improve?

Restart from clean projected displacement and velocity at 64 evenly spaced times per evaluation release within the first half-second. Pool squared errors and reference norms across all 384 windows, future samples and retained coordinates before computing relative L² error. Take medians across validation seeds.

| Parameters updated | 2 ms displacement | 2 ms velocity |
|---|---:|---:|
| None | 0.200% | 0.780% |
| Frequencies and shared damping | 0.192% | 0.721% |
| Also cubic coupling | 0.216% | 0.731% |

The linear update improved both short metrics, yet its long-term predictions deteriorated. The joint update reduced the training objective by roughly 47% but failed to improve short validation displacement. A 2 ms window covers only 0.089 cycles of the fundamental. These results leave longer horizons and combined weak and rollout losses open.

## Protocol

Start from saved multiscale parameters and freeze spatial modes. Use the same joint spline reconstruction on the same 32 noisy training releases. Choose one random start in each of eight equal time bins per release with sampler seed 124. Use 32 future steps at 16 kHz from the reconstructed state, with two Strang substeps per step. The objective averages the relative squared displacement and velocity errors pooled over the 256 windows. It replaces the weak objective during fine-tuning. Use full-batch L-BFGS-B for at most 60 iterations with no validation selection. Frequencies and shared damping stay positive through exponential scaling. Coupling changes preserve symmetry.

Run after multiscale fitting.

```sh
source .venv/bin/activate
python -m benchmark.steel_rollout outputs/steel-pilot
python -m pytest -q tests/test_steel_rollout.py
```

[Summary](steel_energy_rollout_summary.csv) · [Per-release forecasts](steel_energy_rollout.csv) · [Training changes](steel_energy_rollout_changes.csv) · [Short forecasts](steel_energy_rollout_short.csv) · [Code](steel_rollout.py)
