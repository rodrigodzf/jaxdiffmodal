# Training with mirrored delta IIT in float32

For this ten-mode nonlinear plate at 16 kHz, second order was the cheaper choice for weak, short releases. Fourth order was the more reliable choice for strong releases. At four seconds its median relative gradient error was 0.0763% versus 4.18%, at 2.67 times the loss-and-gradient runtime and 1.61 times the compiled buffer footprint.

## Runtime and memory

Apple M5 CPU, JAX 0.10.0, one release per call, one step per sample. Both solvers used their mirrored delta options. The plate modes fall below the mirror threshold. The timings use release 3 (1 mm). Forward returns displacement and velocity. Training returns the scalar loss and its four gradients via JAX reverse mode, with no optimiser update. Training includes the forward computation. Values are median milliseconds over seven synchronised blocks after compilation and two warm-ups. Each block contains 16 calls at 256 frames or one call otherwise. Inputs were resident before measurement.

| Frames | Forward 2nd | Forward 4th | Training 2nd | Training 4th | Training MiB 2nd | Training MiB 4th |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.091 | 0.218 | 0.582 | 1.597 | 0.53 | 0.87 |
| 4,096 | 0.968 | 2.964 | 9.299 | 24.922 | 8.44 | 13.61 |
| 16,000 | 3.793 | 11.273 | 36.888 | 106.387 | 32.96 | 53.12 |
| 64,000 | 14.875 | 45.131 | 148.607 | 397.107 | 131.85 | 212.42 |

[Compiled memory and timing data](iit_cost.csv) include XLA argument, output and temporary buffer sizes, less aliases. Forward alone took about 7.33 MiB for either method at 64,000 frames. Buffer estimates exclude Python, compilation and runtime overhead. [Separate, fresh processes](iit_process_memory.csv) reached peak resident sizes of 548 and 585 MiB for training and 323 and 337 MiB for forward alone at that length. Those high-water marks include compilation. Forward process memory peaked during compilation. These CPU results do not predict GPU memory or throughput.

## Gradient accuracy

Each of 12 [plate releases](strang_plate.py) used zero initial velocity and no external excitation. The four variables are log multipliers on damping, squared modal frequencies, nonlinear restoring force and initial displacement. All start at zero. For a reproducible nonzero residual the fixed target is the DOP853 trajectory delayed by one sample and scaled by 0.9. The loss is half the sum of squared displacement and velocity errors, each divided by its own target's squared norm over time and modes. The first state is excluded. This is a synthetic tracking objective, not a trained model.

The independent reference integrates the physical ODE and its four forward sensitivity equations together with SciPy DOP853 in float64 at relative tolerance 2e-11. The force Jacobian is evaluated analytically in NumPy. Vector errors are 100 times the Euclidean norm of the gradient difference divided by the reference gradient norm. The [raw gradients](iit_gradients.csv) also report cosine similarity and separate comparisons of float32 against the same discrete solver in float64 and of float64 against DOP853. The errors need not add.

| Frames | Median 2nd | Median 4th | Worst 2nd | Worst 4th | Minimum cosine 2nd | Minimum cosine 4th |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.130% | 0.00142% | 4.41% | 0.0847% | 0.999993 | >0.999999 |
| 4,096 | 1.15% | 0.0152% | 63.87% | 0.964% | 0.982794 | >0.999999 |
| 16,000 | 2.86% | 0.0436% | 251.03% | 3.22% | −0.926149 | 0.999963 |
| 64,000 | 4.18% | 0.0763% | 318.19% | 4.03% | −0.995446 | 0.999954 |

At 64,000 frames the median float32 versus float64 gradient differences were 0.0344% and 0.0351%. The corresponding median float64 versus DOP853 errors were 4.216% and 0.0233%. Timestep error accounts for most of the second-order discrepancy. Higher precision alone would not resolve it.

| Peak release | Median 2nd at 4 s | Median 4th at 4 s |
|---:|---:|---:|
| 0.05 mm | 0.0331% | 0.0326% |
| 0.25 mm | 0.571% | 0.0452% |
| 0.5 mm | 9.49% | 0.110% |
| 1 mm | 160.64% | 2.19% |

Stiffness often dominates the vector norm. Across all releases at four seconds, median absolute relative errors by component were 6.45%, 4.17%, 4.85% and 4.71% for second order, and 0.100%, 0.0763%, 0.0748% and 0.0715% for fourth order, in the parameter order above.

The second-order gradient pointed against the reference in releases 7 and 11 at both one and four seconds. For release 7 at four seconds, the derivative of the reference loss along the normalised negative second-order gradient was +230.0330861. A central difference of independent DOP853 solves with step 1e-7 gave +230.0330864, confirming that a small step in that direction increases the reference loss. A separate componentwise central difference at 4,096 frames on release 11 with step 1e-6 agreed with all four sensitivities within 2e-8 relative error.

## Reproduce

Run from the repository root with a dedicated cache directory. The first command after activation generates the references and benchmarks both solvers. Pass `--reuse` to skip generation only when the system, reference and loss settings are unchanged. The optional process memory check uses Unix resource counters.

```sh
source .venv/bin/activate
python -m benchmark.iit_training /tmp/jdm-grad
python -m benchmark.iit_training /tmp/jdm-grad --memory-only
```
