# IIT and Strang in float32

All six configurations used one step per sample, zero initial velocity and no external excitation. JAX 0.10.0 ran on CPU. Inputs and outputs used the stated precision. Metrics were computed in float64. Displacement and velocity errors are relative L2 percentages over time and modes, excluding the initial state. Energy drift measures departure from the expected energy, so a phase error alone need not cause drift.

The delta variants preserve the IIT impulse convention. For each mode, write θ = dt √(ω² − γ²) and r = exp(−γ dt), where 2γ is the damping coefficient. Standard delta IIT stores the displacement increment and evaluates the small stiffness coefficient as (1 − r)² + 4r sin²(θ/2). The solver uses expm1 for small damping differences. This avoids subtracting two nearly equal displacements or rounding 2r cos(θ) to 2.

The optional mirrored variant uses the sum of successive displacements when θ exceeds π/2 and replaces the squared sine with a squared cosine there. It improves resolution for poles near −1. Both variants use one nonlinear evaluation per sample. Neither changes the integration order.

The two fourth-order configurations share the same shifted midpoint impulse and three new nonlinear evaluations per step. The default (`Fourth`) uses two state-space half-steps. With `mirrored_delta=True` (`FourthMirrored`), the solver carries the full-step increment of the free response and adds the driven response and nonlinear impulses separately. Using the full step places the mirror threshold at 12 kHz for a 48 kHz sample rate. Critical and overdamped modes retain the state-space update. The new option is off by default.

## Reproduce

From the repository root, generate the plate reference cache once if needed, then run the comparison.

```sh
source .venv/bin/activate
python -c 'from pathlib import Path; from benchmark.strang_plate import generate; generate(Path("/tmp/plate-reference"))'
python -m benchmark.iit_strang_precision /tmp/plate-reference
```

The [script](iit_strang_precision.py) checks the cached parameters and reference trajectories before writing the [CSV](iit_strang_precision.csv). Each row describes one case, precision, solver and duration. The benchmark uses the [plate system and DOP853 generator](strang_plate.py) from the current workspace.

## Undamped oscillators

At 48 kHz, each mode starts at unit displacement. The reference is the analytical sinusoid. The CSV includes 64 logarithmically spaced frequencies from 20 Hz to 20 kHz (`audio`) and 13 individual probes including the band edges (`linear`). The probes are excluded from the audio summaries. The energy metric is the maximum absolute percentage deviation from initial mechanical energy over the rollout.

| Float32 median over 64 frequencies | Duration | Displacement error | Velocity error | Peak energy deviation |
|---|---:|---:|---:|---:|
| IIT | 1 s | 0.369% | 0.369% | 0.0090% |
| Strang | 1 s | 0.0752% | 0.0752% | 0.231% |
| Delta IIT | 1 s | 0.00626% | 0.00626% | 0.00112% |
| Mirrored delta IIT | 1 s | 0.00626% | 0.00626% | 0.00107% |
| Fourth-order IIT | 1 s | 0.155% | 0.155% | 0.536% |
| Fourth-order mirrored | 1 s | 0.00626% | 0.00626% | 0.00107% |
| IIT | 10 s | 3.705% | 3.705% | 0.0283% |
| Strang | 10 s | 0.755% | 0.754% | 2.293% |
| Delta IIT | 10 s | 0.0630% | 0.0630% | 0.00306% |
| Mirrored delta IIT | 10 s | 0.0630% | 0.0630% | 0.00298% |
| Fourth-order IIT | 10 s | 1.544% | 1.544% | 5.337% |
| Fourth-order mirrored | 10 s | 0.0630% | 0.0630% | 0.00298% |

All outputs in the audio sweep were finite. The largest displacement errors at 10 s were 154.62% for IIT, 3.78% for Strang, 5.58% for fourth-order IIT and 5.28% for all three delta variants. In float64, maximum waveform error was below 0.000001% for every solver.

| Band | Modes | IIT | Strang | Delta IIT | Mirrored delta IIT |
|---|---:|---:|---:|---:|---:|
| 20 to below 500 Hz | 30 | 37.12% | 0.511% | 0.00841% | 0.00841% |
| 500 to below 5,000 Hz | 21 | 1.022% | 0.747% | 0.176% | 0.176% |
| 5,000 to 20,000 Hz | 13 | 0.519% | 1.545% | 1.428% | 0.958% |

The fourth-order mirrored solver matched the second-order mirrored solver in the linear sweep, as expected with no nonlinear force. The corresponding band medians for the original fourth-order solver were 1.443%, 1.501% and 2.395%.

These are median float32 displacement errors over 10 s. The low-frequency improvement dominates the overall median on this logarithmic grid. Original IIT still had the lowest median displacement error in the highest band.

The IIT coefficient 2 cos(ω dt) loses frequency resolution near ±2. At 1 Hz, IIT stayed at unit displacement with zero velocity for all ten seconds. Both delta variants reached 0.000417% displacement error. At 23,999 Hz, just below Nyquist, IIT and standard delta IIT both reached 173.21% displacement error and 391,801% peak energy deviation. Mirroring reduced those to 2.64% and 0.0226%. Strang reached 5.85% and 12.65%. These probes fall outside the audio sweep.

## Damped nonlinear plate

Twelve ten-mode releases at 16 kHz ran continuously for four seconds. The table gives median errors across releases. The first pair compares with independent DOP853 trajectories. The second pair compares with float64 Strang for second-order methods and float64 state-space fourth-order IIT for fourth-order methods at the same timestep to isolate the effect of precision, including input rounding. Float64 IIT and Strang agreed within 7e-9% relative error across all releases and both channels.

| Float32 solver | Displacement vs DOP853 | Velocity vs DOP853 | Displacement vs float64 | Velocity vs float64 |
|---|---:|---:|---:|---:|
| IIT | 1.675% | 0.809% | 0.968% | 0.374% |
| Strang | 0.918% | 0.605% | 0.102% | 0.070% |
| Delta IIT | 0.748% | 0.522% | 0.0122% | 0.0121% |
| Mirrored delta IIT | 0.748% | 0.522% | 0.0122% | 0.0121% |
| Fourth-order IIT | 0.207% | 0.150% | 0.203% | 0.148% |
| Fourth-order mirrored | 0.0171% | 0.0142% | 0.0125% | 0.0122% |

All runs stayed finite. Peak energy exceeded the initial value by at most 0.0035% for fourth-order methods and never exceeded it for second-order methods. The plate modes fall below the mirroring threshold. At 0.05 mm, median displacement errors against DOP853 were 1.154% for IIT, 0.064% for Strang and 0.0105% for both second-order delta variants. At 1 mm all second-order methods reached roughly 45%.

| Peak displacement | Fourth-order IIT | Fourth-order mirrored |
|---|---:|---:|
| 0.05 mm | 0.0194% | 0.0111% |
| 0.25 mm | 0.115% | 0.0130% |
| 0.5 mm | 0.448% | 0.0185% |
| 1 mm | 1.974% | 0.451% |

These are median displacement errors against DOP853 for the three releases at each amplitude. The two fourth-order formulations agreed in float64 to within 1.5e-8% across all releases and both channels. In float32 the worst mirrored fourth-order errors were 0.717% in displacement and 0.777% in velocity.

## Nonlinear stress test

Each of 64 independent oscillators starts at unit displacement and obeys q'' + ω²(q + strength × q³) = 0. Eight frequencies from 100 to 23,000 Hz and eight initial nonlinear-to-linear force ratios from 0.01 to 8 form a grid. Each simulation runs for one second at 48 kHz. A failure means a non-finite trajectory or energy. The CSV records infinite peak energy for failures.

All four second-order configurations failed on the same 29 cases in both precisions. None of the 35 finite trajectories exceeded twice its initial energy. Both fourth-order formulations failed on the same 15 cases in both precisions. One finite case at 23 kHz and strength 0.1 reached about 3.35 times the initial energy. Finite output alone does not establish accuracy. These counts apply to the sampled grid and do not establish a general stability boundary. The benchmark does not measure external excitation, gradient accuracy or GPU behaviour.
