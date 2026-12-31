# Modal integrator benchmarks

## Mirrored delta IIT in float32

For the ten-mode nonlinear plate, **fourth order reduced median gradient error by 55× at four seconds**. It took 2.67× as long to compute the loss and gradient and used 1.61× as much compiled buffer memory. For the weakest releases, the two solvers gave nearly identical gradient accuracy.

The comparison uses [second-order IIT with `mirror=True` and fourth-order IIT with `mirrored_delta=True`](../jaxdiffmodal/time_integrators.py). Both ran at one step per sample on an Apple M5 CPU with JAX 0.10.0. All releases started at rest without external excitation. See the [A100 comparison](#ten-mode-gpu-benchmarks) for the corresponding GPU runs.

### Runtime and memory

The 16 kHz plate benchmark used one 1 mm release per call. Times are medians of seven synchronised blocks following compilation and two warm-ups. Forward returns modal displacement and velocity. Loss and gradient include the forward computation and reverse-mode differentiation of four parameters, excluding the optimiser update.

| Window | Frames | Forward 2nd (ms) | Forward 4th (ms) | Loss and gradient 2nd (ms) | Loss and gradient 4th (ms) |
|---|---:|---:|---:|---:|---:|
| 16 ms | 256 | 0.091 | 0.218 | 0.582 | 1.597 |
| 256 ms | 4,096 | 0.968 | 2.964 | 9.299 | 24.922 |
| 1 s | 16,000 | 3.793 | 11.273 | 36.888 | 106.387 |
| 4 s | 64,000 | 14.875 | 45.131 | 148.607 | 397.107 |

| Window | Forward 2nd (MiB) | Forward 4th (MiB) | Loss and gradient 2nd (MiB) | Loss and gradient 4th (MiB) |
|---|---:|---:|---:|---:|
| 16 ms | 0.036 | 0.037 | 0.53 | 0.87 |
| 256 ms | 0.475 | 0.476 | 8.44 | 13.61 |
| 1 s | 1.838 | 1.839 | 32.96 | 53.12 |
| 4 s | 7.331 | 7.332 | 131.85 | 212.42 |

XLA estimates include arguments, outputs and temporary buffers, less aliases. Separate four-second runs measured peak process memory including compilation and runtime overhead. Peak usage was 323 versus 337 MiB for forward simulation and 548 versus 585 MiB for loss and gradient.

### Gradient accuracy

The benchmark differentiates a tracking loss with respect to log multipliers on damping, stiffness, nonlinear force and initial displacement. The fixed target is a DOP853 trajectory delayed by one sample and scaled by 0.9. Displacement and velocity errors are normalised separately. The independent float64 reference integrates the physical equations and their forward sensitivities with DOP853.

Relative gradient error is the Euclidean norm of the gradient difference divided by the reference gradient norm. Results cover 12 releases at three positions and four amplitudes.

| Window | Median 2nd | Median 4th | Worst 2nd | Worst 4th | Minimum cosine 2nd | Minimum cosine 4th |
|---|---:|---:|---:|---:|---:|---:|
| 16 ms | 0.130% | 0.00142% | 4.41% | 0.0847% | 0.999993 | >0.999999 |
| 256 ms | 1.15% | 0.0152% | 63.87% | 0.964% | 0.982794 | >0.999999 |
| 1 s | 2.86% | 0.0436% | 251.03% | 3.22% | −0.926149 | 0.999963 |
| 4 s | 4.18% | 0.0763% | 318.19% | 4.03% | −0.995446 | 0.999954 |

**Direction matters for optimisation.** At one and four seconds, second-order gradients pointed against the reference in two of the three 1 mm releases. An independent finite-difference check on release 7 confirmed that a small step along the negative second-order gradient increased the reference loss. Fourth-order gradients stayed aligned on all tested releases.

| Four-second median gradient error | Second order | Fourth order |
|---|---:|---:|
| 0.05 mm | 0.0331% | 0.0326% |
| 0.25 mm | 0.571% | 0.0452% |
| 0.5 mm | 9.49% | 0.110% |
| 1 mm | 160.64% | 2.19% |

| Four-second comparison across all releases | Second order | Fourth order |
|---|---:|---:|
| Float32 vs same solver in float64 | 0.0344% | 0.0351% |
| Float64 vs DOP853 | 4.216% | 0.0233% |
| Float32 vs DOP853 | 4.177% | 0.0763% |

The second-order error persisted in float64. For strong releases, increasing integration order helped more than increasing precision.

### Forward accuracy and stability

| Measurement | Second order | Fourth order |
|---|---:|---:|
| Median plate displacement error, 4 s | 0.748% | 0.0171% |
| Median plate velocity error, 4 s | 0.522% | 0.0142% |
| Median linear displacement error, 10 s | 0.0630% | 0.0630% |
| Median peak linear energy deviation, 10 s | 0.00298% | 0.00298% |
| Non-finite Duffing trajectories out of 64 | 29 | 15 |

The linear sweep covered 64 frequencies from 20 Hz to 20 kHz at 48 kHz. The plate modes were below the mirror threshold. The Duffing stress grid tested eight frequencies and eight nonlinear strengths for one second each. One finite fourth-order run reached about 3.35 times its initial energy. The failure counts apply only to this grid.

## Kirchhoff–Carrier dispersion correction

The [KC experiment](KC_DISPERSION.md) used the same four-second tracking loss, 16 kHz sample rate and ten modes. Both experimental variants carry displacement increments. The uncorrected control uses centred damping, which differs from the public string solver. The correction fits the damped linear frequencies and adjusts the nonlinear impulse, initialisation and velocity reconstruction.

### String

For one 1 mm Gaussian release at 31% of the string length, the correction reduced gradient error by **43×** and displacement error by **140×**. Second-order IIT gave the smallest float32 errors on this release. The displacement comparison uses the first 63,999 samples available from the delayed DOP853 target.

| Solver | Relative gradient error | Relative displacement error |
|---|---:|---:|
| KC control | 172.60% | 102.43% |
| KC corrected | 4.03% | 0.734% |
| IIT 2nd | 0.0065% | 0.0046% |
| IIT 4th | 0.0452% | 0.0110% |

### Plate

The plate generalisation combines the modal stress directions into a matrix and solves a symmetric positive definite system by Cholesky factorisation at each step. The comparison uses the same 12 plate releases and DOP853 sensitivities as the IIT results above.

| Solver | Median gradient error | Negative gradient cosines | Forward (ms) | Loss and gradient (ms) | Loss and gradient buffers (MiB) |
|---|---:|---:|---:|---:|---:|
| KC control | 97.16% | 5/12 | 57.07 | 381.37 | 24.43 |
| KC corrected | 73.71% | 4/12 | 58.64 | 388.47 | 24.43 |
| IIT 2nd | 4.18% | 2/12 | 14.88 | 148.61 | 131.85 |
| IIT 4th | 0.0763% | 0/12 | 45.13 | 397.11 | 212.42 |

**Fourth-order IIT remains the best choice for plate gradient accuracy in this comparison.** The corrected KC gradients opposed the reference on all three 0.5 mm releases and one 1 mm release. Both KC variants used native JAX autodiff with step rematerialisation, which contributes to their lower compiled buffer estimates.

In separate 4,096-sample float64 checks, the corrected plate's relative linear displacement error was 3.02 × 10⁻¹⁴ against the analytical solution. Its maximum relative discrete energy deviation in the undamped nonlinear case was 3.77 × 10⁻¹⁵. The four-second median gradient error remained 73.75% in float64. Accurate linear propagation and discrete energy conservation alone did not ensure accurate nonlinear gradients.

See the [experimental solver](kc_dispersion.py), [string results](kc_string.csv), [plate results](kc_plate.csv) and [reproduction instructions](KC_DISPERSION.md#reproduction).

## Störmer–Verlet

The [Verlet benchmark](verlet_tracking.py) uses the [same tracking loss and timing procedure](modal_tracking.py) as the KC experiment. Each solver runs one step per sample for four seconds at 16 kHz, with ten modes in float32. All three use native JAX reverse mode. The two-step implementation starts with RK4.

### String speed and accuracy

| Solver | Gradient error | Displacement error | Forward (ms) | Loss and gradient (ms) | Loss and gradient buffers (MiB) |
|---|---:|---:|---:|---:|---:|
| Velocity Verlet | 173.00% | 102.70% | 5.04 | 21.47 | 49.82 |
| Staggered Verlet | 172.92% | 102.70% | 3.79 | 16.18 | 29.54 |
| Two-step Verlet | 173.54% | 101.96% | 3.10 | 18.20 | 44.45 |
| Mirrored IIT 2nd | 0.0065% | 0.0046% | 8.26 | 52.16 | 54.21 |
| Mirrored IIT 4th | 0.0452% | 0.0110% | 23.18 | 262.14 | 59.34 |
| KC custom adjoint | 171.41% | 102.97% | 13.48 | 32.52 | 26.87 |
| KC corrected | 4.03% | 0.734% | 14.66 | 43.68 | 24.42 |

KC custom adjoint uses the public string solver without checkpointing. KC corrected uses the experimental dispersion correction and native autodiff with step rematerialisation.

On the single 1 mm string release, staggered Verlet computed the loss and gradient 3.2 times as fast as second-order IIT. Its gradient cosine exceeded 0.999999, but the magnitude was inaccurate. All three Verlet gradient errors remained between 172.70% and 172.73% in float64. Linear numerical dispersion accumulates over the window. For example, the undamped tenth mode at 2,506 Hz shifts upwards by about 114 Hz under Verlet at this sample rate.

### Plate speed and accuracy

| Solver | Median gradient error | Negative gradient cosines | Forward (ms) | Loss and gradient (ms) | Loss and gradient buffers (MiB) |
|---|---:|---:|---:|---:|---:|
| Velocity Verlet | 68.61% | 5/12 | 15.96 | 174.89 | 205.08 |
| Staggered Verlet | 68.82% | 5/12 | 13.48 | 93.31 | 80.58 |
| Two-step Verlet | 67.77% | 5/12 | 12.14 | 90.84 | 122.09 |
| Mirrored IIT 2nd | 4.18% | 2/12 | 14.88 | 148.61 | 131.85 |
| Mirrored IIT 4th | 0.0763% | 0/12 | 45.13 | 397.11 | 212.42 |
| KC corrected | 73.71% | 4/12 | 58.64 | 388.47 | 24.43 |

Two-step Verlet gave the shortest plate runtime. Each Verlet variant produced gradients opposing DOP853 on five releases. For gradient accuracy on these workloads, second-order IIT led on the string and fourth-order IIT led on the plate. These comparisons hold the timestep fixed. They do not measure runtime at matched accuracy.

See the [float32 string results](verlet_string.csv), [float64 string check](verlet_string64.csv) and [12 plate releases](verlet_plate.csv). Run the following with the plate reference cache generated by `benchmark.iit_training`. The string command generates a separate reference if needed.

```sh
source .venv/bin/activate
python -m benchmark.verlet_tracking --string /tmp/kc-string
python -m benchmark.verlet_tracking --string --double /tmp/kc-string
python -m benchmark.verlet_tracking /tmp/jdm-grad
```

## Ten-mode GPU benchmarks

The Apocrita runs used NVIDIA A100 PCIe 40 GB GPUs, JAX 0.12.0.1 and float32 with the highest JAX matrix multiplication precision. The [GPU tracking results](gpu_tracking.csv) cover one 1 mm string release and 12 plate releases. We verified all 15 system and DOP853 files against the CPU reference cache. The [matched CPU results](cpu_tracking_matched.csv) use the same JAX version and solver inputs on an Apple M5. Earlier sections report the original CPU runs with JAX 0.10.0.

Each four-second run contains 64,000 samples at 16 kHz. Forward returns modal displacement and velocity. Training includes the forward pass and the gradient of the tracking loss with respect to four log multipliers. Each timing is the median of seven synchronised calls after compilation and two warm-ups. The timings use one release per call, with plate release 3 for timing. The plate errors are medians over all 12 releases. The displacement and velocity errors use the first 63,999 samples recovered from the delayed target. Memory is the XLA estimate for training buffers. A negative cosine means the computed gradient points against the DOP853 gradient.

### String on A100

| Solver | Forward (ms) | Loss + gradient (ms) | Training MiB | Gradient error | Displacement error | Velocity error | Negative cosines |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-step Verlet | 131.0 | 336.7 | 34.7 | 173.5% | 102% | 127.8% | 0/1 |
| Staggered Verlet | 137.0 | 423.4 | 24.7 | 172.9% | 102.7% | 128% | 0/1 |
| Velocity Verlet | 191.4 | 513.7 | 44.9 | 173% | 102.7% | 128% | 0/1 |
| IIT 2nd | 191.8 | 540.3 | 49.3 | 0.02684% | 0.005686% | 0.008472% | 0/1 |
| KC custom | 438.1 | 980.3 | 19.5 | 171.5% | 103% | 128.1% | 0/1 |
| KC control | 680.4 | 1,434.6 | 19.5 | 172.6% | 102.4% | 127.8% | 0/1 |
| KC corrected | 541.5 | 1,446.0 | 19.5 | 4.029% | 0.7339% | 1.444% | 0/1 |
| Strang | 582.7 | 1,449.9 | 24.7 | 0.03927% | 0.09526% | 0.04657% | 0/1 |
| KC autodiff | 427.0 | 2,058.1 | 26.1 | 171.5% | 103% | 128.1% | 0/1 |
| IIT 4th | 718.6 | 3,852.9 | 54.5 | 0.01185% | 0.01074% | 0.007428% | 0/1 |

Fourth-order IIT gave the smallest gradient error on this release. Second-order IIT took about one-seventh of the training time and gave the smallest displacement error. The two public KC runs use the same string solver with and without the custom adjoint, both without checkpoints. KC control and KC corrected use the experimental centred-damping and dispersion-corrected variants.

### Plate on A100

| Solver | Forward (ms) | Loss + gradient (ms) | Training MiB | Gradient error | Displacement error | Velocity error | Negative cosines |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-step Verlet | 259.7 | 815.0 | 87.9 | 69.45% | 138.8% | 127.1% | 5/12 |
| Staggered Verlet | 358.0 | 916.3 | 51.3 | 68.78% | 139% | 127.1% | 5/12 |
| IIT 2nd | 364.9 | 1,083.8 | 102.6 | 4.162% | 0.7462% | 0.5196% | 2/12 |
| Velocity Verlet | 360.9 | 1,165.9 | 151.4 | 68.64% | 138.9% | 127.1% | 5/12 |
| Strang | 746.1 | 1,964.4 | 51.3 | 4.238% | 0.7829% | 0.529% | 2/12 |
| IIT 4th | 1,164.1 | 4,362.4 | 134.3 | 0.07488% | 0.01568% | 0.01174% | 0/12 |
| KC corrected | 4,645.8 | 13,070.6 | 19.5 | 73.69% | 26.37% | 26.47% | 4/12 |
| KC control | 4,446.2 | 13,873.9 | 19.5 | 97.16% | 139.5% | 123.1% | 5/12 |

Two-step Verlet gave the shortest training time, but five gradients pointed against the reference. Fourth-order IIT took about four times as long as second order and reduced median gradient error by a factor of 56. Both IIT variants use mirrored delta coordinates.

### Plate window length on A100

| Window | Loss and gradient 2nd (ms) | Loss and gradient 4th (ms) | Median gradient error 2nd | Median gradient error 4th | Negative cosines 2nd | Negative cosines 4th |
|---|---:|---:|---:|---:|---:|---:|
| 16 ms | 4.6 | 17.1 | 0.130% | 0.00174% | 0/12 | 0/12 |
| 256 ms | 64.8 | 256.1 | 1.146% | 0.0183% | 0/12 | 0/12 |
| 1 s | 253.4 | 1,002.0 | 2.849% | 0.0445% | 2/12 | 0/12 |
| 4 s | 1,083.8 | 4,362.4 | 4.162% | 0.0749% | 2/12 | 0/12 |

### Matched CPU and GPU timings

The M5 finished each single-release loss and gradient calculation faster than the A100. These ten-mode runs have 64,000 sequential samples and very little work per sample. See [batch scaling](#batch-scaling) for throughput with up to 128 independent releases.

| Solver | String M5 (ms) | String A100 (ms) | Plate M5 (ms) | Plate A100 (ms) |
|---|---:|---:|---:|---:|
| IIT 2nd | 19.0 | 540.3 | 76.6 | 1,083.8 |
| IIT 4th | 23.6 | 3,852.9 | 136.1 | 4,362.4 |
| Strang | 4.5 | 1,449.9 | 47.7 | 1,964.4 |
| Two-step Verlet | 8.4 | 336.7 | 54.5 | 815.0 |
| KC corrected | 5.0 | 1,446.0 | 397.1 | 13,070.6 |

The matched CPU run also gave fourth-order IIT a smaller string gradient error than second order (0.00542% versus 0.00779%). Strang reached 0.00252% gradient error on this single CPU release, alongside 0.154% displacement error. The small differences in gradient error between these solvers depend on the execution environment and the metric.

### Oscillator checks on A100

The [oscillator data](gpu_oscillators.csv) cover the same 2,616 probes as the CPU sweep, including float32 and float64. The table shows float32 medians across 64 frequencies from 20 Hz to 20 kHz over ten seconds at 48 kHz. The final column counts non-finite trajectories on the separate one-second Duffing grid.

| Solver | Displacement error | Peak energy deviation | Duffing failures |
|---|---:|---:|---:|
| IIT | 3.760% | 0.0393% | 29/64 |
| Strang | 0.651% | 1.613% | 29/64 |
| Delta IIT | 0.0630% | 0.00297% | 29/64 |
| Mirrored delta IIT | 0.0630% | 0.00294% | 29/64 |
| Fourth-order IIT | 1.174% | 3.622% | 15/64 |
| Fourth-order mirrored delta IIT | 0.0630% | 0.00294% | 15/64 |

Finite trajectories can still have substantial energy errors. One finite fourth-order mirrored run reached 3.35 times its initial energy.

### Reproducing the broader GPU runs

Use the [tracking runner](gpu_tracking.py) and [Apocrita submission script](tracking_apocrita.sh) with the same environment as the DMRN GPU experiment. The plate folder contains the system and 12 reference files generated by `benchmark.iit_training`. The string folder contains the dedicated KC string reference. Jobs 41597040 and 41597042 ran on sbg23. Jobs 41597041, 41597043 and 41597058 ran on sbg7.

```sh
source .venv/bin/activate
sbatch benchmark/tracking_apocrita.sh plate --methods IIT2 IIT4 Verlet Staggered Two-step Strang
sbatch benchmark/tracking_apocrita.sh string --string --methods IIT2 IIT4 Verlet Staggered Two-step Strang KC-control KC-corrected KC-custom KC-auto
sbatch benchmark/tracking_apocrita.sh plate --methods KC-control KC-corrected
sbatch benchmark/tracking_apocrita.sh plate --methods IIT2 IIT4 --frames 256 4096 16000
sbatch benchmark/tracking_apocrita.sh --oscillators-only
```

For the matched CPU comparison, replace `sbatch benchmark/tracking_apocrita.sh` in the first three commands with `JAX_PLATFORMS=cpu python -m benchmark.gpu_tracking --cpu`. Each tracking job writes one CSV. The combined GPU file includes the Slurm job number.

## IIT derivatives

[Raw measurements](iit_derivatives.csv) · [Benchmark](iit_derivatives.py) · [Slurm script](iit_derivatives_apocrita.sh) · [Solver](../jaxdiffmodal/time_integrators.py) · [Analytical steps](../jaxdiffmodal/_iit.py)

We evaluated the loss and its gradient with respect to four log multipliers for damping, stiffness, nonlinear strength and initial displacement. The experiment measures derivative cost and agreement with autodiff. It does not measure parameter recovery or error against the continuous equations.

**For batched A100 training, use the adjoint for second order and streaming forward sensitivities for fourth order when fitting these four parameters.** At batch 32 the second-order adjoint cut runtime by 12% on both models. For fourth order the two analytical methods finished within 1% of one another. Forward sensitivities reduced estimated fourth-order buffers from 1,669 MiB to 5.4 MiB on the string and from 3,990 MiB to 5.3 MiB on the plate.

**On the M5, the adjoint was fastest for the plate at both batch sizes.** Autodiff was fastest for the batch-32 string, effectively tied with the adjoint for second order. For precision-sensitive plate fits, check float64. The largest float32 gradient discrepancy was 0.70% for forward sensitivities on the fourth-order M5 plate.

### Choosing a method for parameter estimation

These starting points combine [accuracy against DOP853](#ten-mode-gpu-benchmarks) with the [batch 32 timings](#batch-32). The string accuracy comparison covers only one release. For the plate, fourth-order IIT gave gradients aligned with the reference on all 12 releases, while second order gave opposing gradients on two.

| Device | Model | Integrator | Differentiation | Reason |
|---|---|---|---|---|
| M5 | String | IIT 2nd | Autodiff | Lowest string displacement error on the tested release. Autodiff and the adjoint took nearly the same time at this order. |
| M5 | Plate | IIT 4th | Adjoint | Fastest fourth-order option at both batch sizes. |
| A100 | String | IIT 2nd | Adjoint | Completed a batch in 572 ms versus 653 ms for autodiff. |
| A100 | Plate | IIT 4th | Forward sensitivities | Within 1% of the adjoint's runtime, with 5.3 MiB of estimated buffers versus 630.2 MiB. |

When memory limits the batch size, streaming forward sensitivities used the least memory in every four-parameter test. On the A100 at batch 32, the fourth-order plate used about **750× less estimated buffer memory** than autodiff. This saving depends on accumulating a sample-wise loss during the scan.

### Proposed parameter recovery benchmark

Compare Gauss–Newton and Levenberg–Marquardt using forward sensitivities with a first-order optimiser using the discrete adjoint. For residuals $r_n$ and their parameter Jacobians $J_n$, accumulate $\sum_n J_n^T r_n$ and $\sum_n J_n^T J_n$ during the scan. With four fitted parameters, the latter is a four-by-four matrix.

Generate observations with float64 DOP853 at known parameters. Use identical initial guesses, noise realisations and time budgets across optimisers. Report parameter error, time to reach a common tolerance, successful recovery rate and prediction error on unseen releases. These results will show whether the savings per gradient evaluation translate into faster or more reliable fits.

### Differentiation methods

All three paths in `solve_iit` use the same free-release, mirrored delta recurrence. The second-order scan unrolls eight steps and the fourth-order scan one. The sample interval and coupling are fixed. JAX differentiates the initialisation and modal coefficients outside the time loop.

- **Autodiff** uses ordinary reverse-mode JAX through the scan.
- **Adjoint** saves the incoming modal state at each step. A custom VJP recomputes local stages and uses `jax.linear_transpose` on the analytical tangent equations in a reverse scan. This includes the shifted midpoint and the velocity fallback near a zero of the modal sine coefficient.
- **Forward** uses a custom JVP and `jax.jacfwd` to propagate four sensitivities alongside the state. It sums the sample losses during the scan. Requesting the entire trajectory instead would use more memory.

For each symmetric plate matrix $H_r$, let $z_r=H_r q$. The force derivative applied to a displacement perturbation $u$ is

$$
D f(q)[u]=\alpha\sum_r\left[(q^T z_r)H_r u+2z_r(z_r^T u)\right].
$$

The string uses one diagonal matrix. Each step applies this expression without forming a dense force Jacobian. Changes in the scalar strength contribute separately.

### Measurement protocol

The Apple M5 CPU and Apocrita A100 PCIe 40 GB (job 41610666 on sbg5) used JAX 0.12.0.1, float32 and highest matrix multiplication precision. Each ten-mode release lasts four seconds at 16 kHz. We reused the batch scaling inputs, with string release 0 and plate release 3. Batch entry $i$ scales initial displacement by $1-i/256$. Each release has its own four gradients. The target is shared across the batch.

The loss sums squared displacement and velocity residuals after sample zero, each weighted by half the reciprocal of its target energy. The tables give median wall time for a whole batch over three synchronised calls after compilation and one warm-up. Bold marks the lowest measured time. Small differences may reflect timing noise. MiB are XLA estimates for arguments, outputs and temporaries less aliases. They include the target, and are not measured peak device use.

### Batch 1

| Device | Model | IIT order | Autodiff ms | Adjoint ms | Forward ms | Autodiff MiB | Adjoint MiB | Forward MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M5 | String | 2 | 21.4 | **21.0** | 68.9 | 59.1 | 34.2 | 9.8 |
| M5 | String | 4 | **19.2** | 22.9 | 30.1 | 59.3 | 24.4 | 4.9 |
| M5 | Plate | 2 | 78.7 | **72.7** | 388.7 | 112.3 | 34.2 | 9.8 |
| M5 | Plate | 4 | 125.9 | **116.4** | 947.3 | 205.1 | 24.4 | 4.9 |
| A100 | String | 2 | 527.6 | **502.4** | 639.6 | 54.2 | 29.3 | 9.8 |
| A100 | String | 4 | 3,299.5 | 2,330.6 | **1,921.3** | 59.4 | 24.4 | 4.9 |
| A100 | Plate | 2 | 1,031.4 | **896.2** | 1,107.9 | 102.5 | 29.3 | 9.8 |
| A100 | Plate | 4 | 3,790.7 | 4,121.8 | **3,645.4** | 131.9 | 24.4 | 4.9 |

### Batch 32

| Device | Model | IIT order | Autodiff ms | Adjoint ms | Forward ms | Autodiff MiB | Adjoint MiB | Forward MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M5 | String | 2 | **755.1** | 759.7 | 1,766.0 | 1,895.4 | 1,098.6 | 9.9 |
| M5 | String | 4 | **676.2** | 817.7 | 986.8 | 1,903.6 | 786.4 | 5.4 |
| M5 | Plate | 2 | 2,873.3 | **2,489.0** | 2,745.4 | 3,520.3 | 1,098.8 | 10.1 |
| M5 | Plate | 4 | 4,222.3 | **3,843.4** | 5,006.5 | 6,567.6 | 786.4 | 5.4 |
| A100 | String | 2 | 652.8 | **572.1** | 668.7 | 1,504.8 | 786.1 | 10.0 |
| A100 | String | 4 | 3,281.6 | 2,184.1 | **2,164.7** | 1,669.2 | 630.2 | 5.4 |
| A100 | Plate | 2 | 1,302.2 | **1,148.0** | 1,489.5 | 3,051.6 | 786.5 | 10.2 |
| A100 | Plate | 4 | 4,778.1 | 4,673.9 | **4,631.5** | 3,989.5 | 630.2 | 5.3 |

### Agreement with autodiff

| Device | Method | Worst relative loss difference | Worst relative gradient difference |
|---|---|---:|---:|
| M5 | Adjoint | 0% | 0.077904% |
| M5 | Forward | 0.076263% | 0.69971% |
| A100 | Adjoint | 0.049955% | 0.21543% |
| A100 | Forward | 0.045596% | 0.20614% |

Each entry takes the maximum over both orders, models, batches and individual releases on that device. The relative gradient difference divides the Euclidean norm of the difference by the autodiff gradient norm. Reduction order differs between streaming and vectorised losses. Round-off in the state and derivative recurrences can accumulate over 63,999 steps. The CSV includes the first release's four gradient components in each configuration.

We repeated all 32 plate amplitudes for both orders on the M5 in float64, processing four releases at a time. The largest relative gradient differences were 9.90 × 10⁻¹³ for the adjoint and 4.87 × 10⁻¹³ for forward sensitivities (rounded upwards). This is consistent with sensitivity to float32 rounding. The [per-release checks](iit_derivative_check.csv) use the same nominal amplitudes and a different batch shape. Use the [float64 checker](iit_derivative_check.py) to repeat them.

The [tests](../tests/test_iit_derivatives.py) compare gradients against the original `solve_tf_delta` and `solve_tf_fourth_order` implementations in float64. They also check batched directional derivatives against central finite differences and cover the single-sample case.

### Reproducing the derivative comparison

Use the same reference folders as [batch scaling](#batch-setup-and-reproduction). The runner expects `string/system.npz`, `string/ref0.npz`, `plate/system.npz` and `plate/ref3.npz` under the supplied directory. The Slurm script uses the submission directory as that root. For the reported run we used the short GPU queue.

```sh
source .venv/bin/activate
python -m pytest -q tests/test_iit_derivatives.py
JAX_PLATFORMS=cpu python -m benchmark.iit_derivatives . --backend cpu > derivatives-cpu.csv
JAX_PLATFORMS=cpu python -m benchmark.iit_derivative_check . --order 2 > check2.csv
JAX_PLATFORMS=cpu python -m benchmark.iit_derivative_check . --order 4 > check4.csv
sbatch -A pilot -p gpushort --time=00:12:00 benchmark/iit_derivatives_apocrita.sh
```

## Batch scaling

The sweep covers all 288 measurements across ten string and eight plate configurations, eight batch sizes from 1 to 128 and two devices. At batch 128, the A100 trained faster than the M5 for all eight plate configurations. Two-step Verlet had the highest plate throughput at 105 releases per second, followed by staggered Verlet at 102 and second-order IIT at 93.

[All timings by batch](BATCH_SCALING.md) · [Raw measurements](batch_scaling.csv) · [Benchmark runner](batch_scaling.py) · [Slurm script](batch_apocrita.sh)

**Second-order IIT training first favoured the A100 at 16 plate releases and 32 string releases.** At batch 128, it processed 93 plate releases per second versus 12 on the M5, and 212 string releases per second versus 43 on the M5. Fourth-order IIT crossed over at 64 for the plate and 128 for the string. The M5 stayed faster for string training with Strang and all four KC configurations through 128.

![CPU to GPU training time ratio by batch size for five solvers on the string and plate](batch_scaling.svg)

The **crossover** is the smallest tested batch where the A100 was faster at that size and every larger tested size. None means no sustained crossover through 128. Training throughput counts independent four-second releases per second, including the loss and four gradients per release. The speedup column divides M5 training time by A100 training time. Values above 1× favour the GPU. XLA estimates the training buffers at compilation. Actual peak memory can differ.

### GPU training speedup at batch 128

| Solver | String | Plate |
|---|---:|---:|
| IIT 2nd | 4.95× | 8.08× |
| IIT 4th | 1.49× | 10.36×† |
| Two-step Verlet | 2.83× | 6.40× |
| Staggered Verlet | 2.02× | 3.84× |
| Velocity Verlet | 1.56× | 4.55× |
| Strang | 0.47× | 1.80× |
| KC autodiff | 0.24× | N/A |
| KC custom | 0.44× | N/A |
| KC control | 0.41× | 1.05× |
| KC corrected | 0.53× | 1.05× |

† The M5 used swap during the fourth-order IIT plate run at batch 128, which may have inflated the measured GPU speedup.

### String batch scaling

| Solver | Forward crossover | Training crossover | M5 training/s at 128 | A100 training/s at 128 | A100 speedup at 128 | M5 / A100 training GiB at 128 |
|---|---:|---:|---:|---:|---:|---:|
| IIT 2nd | 128 | 32 | 42.86 | 212.07 | 4.95× | 6.78 / 5.56 |
| IIT 4th | None | 128 | 27.19 | 40.52 | 1.49× | 6.81 / 6.20 |
| Two-step Verlet | None | 64 | 94.28 | 267.03 | 2.83× | 4.34 / 3.73 |
| Staggered Verlet | 128 | 128 | 136.19 | 275.70 | 2.02× | 3.09 / 2.48 |
| Velocity Verlet | None | 128 | 137.92 | 214.65 | 1.56× | 5.62 / 5.01 |
| Strang | None | None | 146.26 | 69.45 | 0.47× | 3.09 / 2.48 |
| KC autodiff | None | None | 234.27 | 56.03 | 0.24× | 3.58 / 2.96 |
| KC custom | None | None | 242.79 | 107.30 | 0.44× | 3.06 / 1.84 |
| KC control | None | None | 162.94 | 67.53 | 0.41× | 2.45 / 1.84 |
| KC corrected | None | None | 133.69 | 71.22 | 0.53× | 2.45 / 1.84 |

### Plate batch scaling

| Solver | Forward crossover | Training crossover | M5 training/s at 128 | A100 training/s at 128 | A100 speedup at 128 | M5 / A100 training GiB at 128 |
|---|---:|---:|---:|---:|---:|---:|
| IIT 2nd | 128 | 16 | 11.53 | 93.20 | 8.08× | 13.74 / 12.21 |
| IIT 4th | 128 | 64 | 2.42 | 25.07 | 10.36× | 25.95 / 16.18 |
| Two-step Verlet | 128 | 16 | 16.46 | 105.27 | 6.40× | 11.91 / 10.38 |
| Staggered Verlet | 128 | 32 | 26.56 | 102.06 | 3.84× | 9.47 / 5.80 |
| Velocity Verlet | 128 | 32 | 18.84 | 85.76 | 4.55× | 19.84 / 18.31 |
| Strang | None | 128 | 30.92 | 55.75 | 1.80× | 9.47 / 5.80 |
| KC control | None | 128 | 7.70 | 8.07 | 1.05× | 2.45 / 1.84 |
| KC corrected | None | 128 | 7.81 | 8.18 | 1.05× | 2.45 / 1.84 |

### Interpreting the measurements

For the batch-128 fourth-order plate case, the M5 used swap during the measurement. Training took 52.9 s with 25.95 GiB of estimated buffers. The A100 took 5.11 s in a fresh process after the default JAX allocator could not allocate a 16.17 GiB buffer in the original sweep. Memory pressure makes this ratio a poor estimate of compute speed alone. At batch 64 the corresponding times were 7.83 s and 4.97 s.

This experiment measures scaling at a fixed timestep. Use the [accuracy comparison](#ten-mode-gpu-benchmarks) when choosing a solver. A fast training call can still return inaccurate gradients.

### Batch setup and reproduction

Both platforms ran JAX 0.12.0.1 with float32 and highest matrix multiplication precision. Each solver used one JIT-compiled `vmap` over independent parameter vectors, with no microbatching. The four-second trajectories have ten modes and 64,000 samples at 16 kHz. Each batch uses the first B releases of the same sequence. Release i, indexed from zero, scales the 1 mm initial displacement by 1 − i/256. The physical system and tracking target stay fixed. Plate runs use release 3 and string runs use release 0 from their respective DOP853 caches.

Forward calls return the full modal displacement and velocity histories. Training calls return one loss and four derivatives per release. Both use a separate warm-up after compilation and the median of three synchronised calls. The runner checks the final states, losses and gradients for finite values during warm-up. The CSV records the first release's loss and gradient norm to track numerical changes across batch sizes. The batch-one timing includes vectorisation and can differ from the single-release benchmark.

The A100 jobs used the same Apocrita setup as the ten-mode comparison. Job 41599889 ran the string suite. Job 41599890 completed second-order plate IIT and fourth order through 64 before the allocation failure. Jobs 41600256 and 41600257 used the platform allocator for the fourth-order retry and remaining Verlet and Strang runs. Job 41599891 ran the two experimental plate KC variants. All measurements used A100 PCIe 40 GB cards. The commands below split the GPU work to reproduce those settings. For the M5, use the same local `string` and `plate` caches as in the GPU setup.

```sh
source .venv/bin/activate
strings=(IIT2 IIT4 Verlet Staggered Two-step Strang KC-control KC-corrected KC-custom KC-auto)
plates=(IIT2 IIT4 Verlet Staggered Two-step Strang KC-control KC-corrected)
JAX_PLATFORMS=cpu python -m benchmark.batch_scaling string string --backend cpu --methods "${strings[@]}"
JAX_PLATFORMS=cpu python -m benchmark.batch_scaling plate plate --backend cpu --methods "${plates[@]}"

sbatch benchmark/batch_apocrita.sh string "${strings[@]}"
sbatch benchmark/batch_apocrita.sh plate IIT2
sbatch benchmark/batch_apocrita.sh plate IIT4 --batch 1 2 4 8 16 32 64
XLA_PYTHON_CLIENT_ALLOCATOR=platform sbatch benchmark/batch_apocrita.sh plate IIT4 --batch 128
XLA_PYTHON_CLIENT_ALLOCATOR=platform sbatch benchmark/batch_apocrita.sh plate Verlet Staggered Two-step Strang
sbatch benchmark/batch_apocrita.sh plate KC-control KC-corrected
```

## Original DMRN string implementation on CPU

This comparison uses the [original benchmark workload](https://github.com/ptablasdpaula/DMRN21-Kirchhoff_Carrier_String/blob/d29f894a1380d42f1d5771b6fe184ed53a996713/src/kc_string/workload.py). It differs from the ten-mode float32 tracking task above. Each steel string uses a fourth-order spatial stencil on 176 intervals (175 sine modes), a raised-cosine release and 88,200 update steps in float64. The forward call returns the raw pickup including two start-up samples. Training includes the same forward pass, anti-aliasing filter, decimation to 44.1 kHz, summed waveform MAE against the nominal string and derivatives with respect to all ten physical parameters.

The [comparison script](kc_original.py) calls the original JAX renderer directly. It maps the same initial conditions and pickup to `forward_STL` coordinates for `solve_kc`. Both run on an Apple M5 CPU with two warm-ups and seven synchronised timings per case. Tables show median milliseconds for the whole batch. Memory figures use XLA buffer estimates for loss and gradient. The original hand-written adjoint requires CUDA and is excluded.

All modal rows use 256-step checkpoints unless specified. The original paper benchmark unrolls 64 modal steps. Unroll 1 is a CPU sensitivity check using the same original renderer. Grid runs use the paper's unroll of 32.

| JAX | Strings | Method | Forward (ms) | Loss and gradient (ms) | Training buffers (MiB) |
|---|---:|---|---:|---:|---:|
| 0.10.0 | 1 | Original grid | 117.52 | 1261.00 | 3303.78 |
| 0.10.0 | 1 | Original grid, checkpointed | 117.42 | 1226.88 | 9.44 |
| 0.10.0 | 1 | Original modes, unroll 64 | 41.99 | 394.47 | 9.81 |
| 0.10.0 | 1 | Our autodiff | 41.28 | 189.59 | 8.10 |
| 0.10.0 | 1 | Our custom adjoint | 41.16 | 165.82 | 7.06 |
| 0.10.0 | 1 | Our custom adjoint without checkpoints | 49.56 | 139.58 | 707.93 |
| 0.10.0 | 1 | Original modes, unroll 1 | 50.61 | 358.74 | 7.75 |
| 0.10.0 | 4 | Our autodiff | 214.70 | 736.71 | 38.03 |
| 0.10.0 | 4 | Our custom adjoint | 215.16 | 786.31 | 35.24 |
| 0.10.0 | 4 | Original modes, unroll 1 | 141.11 | 839.19 | 36.37 |
| 0.10.0 | 4 | Original modes, unroll 64 | 123.05 | 2144.93 | 44.54 |
| 0.12.0.1 | 1 | Our autodiff | 23.11 | 105.03 | 8.33 |
| 0.12.0.1 | 1 | Our custom adjoint | 23.20 | 98.15 | 7.64 |
| 0.12.0.1 | 1 | Our custom adjoint without checkpoints | 25.71 | 80.94 | 592.43 |
| 0.12.0.1 | 1 | Original modes, unroll 1 | 24.80 | 147.78 | 7.75 |

For one string with JAX 0.10.0, our checkpointed custom adjoint was 2.38 times as fast as the published modal configuration for training and 2.16 times as fast as the unroll 1 variant. Forward times were nearly tied with the published configuration. For four strings our native autodiff had the fastest training time, 1.14 times as fast as the original with unroll 1. The original with unroll 64 was fastest for forward rendering. On the original repository's pinned JAX 0.12.0.1, the checkpointed custom adjoint was 1.51 times as fast as unroll 1 for one string. I stopped the unroll 64 run on that version after about two minutes without a result.

**Numerical check.** The [raw measurements](kc_original_cpu.csv) include relative L2 errors against the original PyTorch reference for the first string of each batch. Every scaled gradient passed the original 1e-7 threshold. Our maximum audio error across forward and training calls was 1.013e-9 or less, just above the 1e-9 threshold in each of our runs. All original JAX runs passed both checks. The timings therefore do not establish full numerical equivalence at the original tolerance.

### Reproducing the CPU comparison

From the repository root, set `ref` to a checkout of the original repository at `d29f894a1380d42f1d5771b6fe184ed53a996713`. The first run computes the nominal target and first test string's reference derivatives in PyTorch. Use a dedicated cache for this revision and workload.

```sh
source .venv/bin/activate
export PYTHONPATH="$ref/src:$PWD"
export JAX_PLATFORMS=cpu
uv run --no-project --python "$VIRTUAL_ENV/bin/python" --with torch==2.16.0 --with jax==0.12.0.1 \
    python -m benchmark.kc_original /tmp/dmrn-kc --batch 1 --methods \
    ours-auto-256 ours-custom-256 ours-custom original-modes-256-roll1
uv run --no-project --python "$VIRTUAL_ENV/bin/python" --with torch==2.16.0 --with jax==0.10.0 \
    python -m benchmark.kc_original /tmp/dmrn-kc --batch 1
uv run --no-project --python "$VIRTUAL_ENV/bin/python" --with torch==2.16.0 --with jax==0.10.0 \
    python -m benchmark.kc_original /tmp/dmrn-kc --batch 4 --methods \
    ours-auto-256 ours-custom-256 original-modes-256-roll1 original-modes-256
```

## Original DMRN string implementation on GPU

This repeats the [CPU workload](#original-dmrn-string-implementation-on-cpu) on Apocrita with the same DMRN revision, reference arrays and ten physical parameters. Slurm job 41595544 ran the original hand-written CUDA adjoint and all modal JAX methods on sbg21. Job 41595979 ran the grid baselines on sbg23. Both nodes used an NVIDIA A100 PCIe 40 GB with driver 610.43.02, JAX 0.12.0.1 and PyTorch 2.14.1. The extension was compiled with CUDA 13.1.1 for SM 80.

The [runner](kc_original.py) measures median synchronised wall time after compilation and two warm-ups. Each row uses seven timed calls. Inputs and outputs stay on device during timing for all methods. Forward returns 88,202 raw pickup samples per string. Loss and gradient include the forward pass, filtering, decimation and differentiation. The CUDA path uses the original PyTorch extension with its parameter tangents and hand-written reverse pass. All modal variants use 256-step checkpoints unless marked otherwise.

| Method | Forward, 1 (ms) | Loss + gradient, 1 (ms) | Forward, 4 (ms) | Loss + gradient, 4 (ms) |
|---|---:|---:|---:|
| Original CUDA | 124.7 | 373.2 | 125.6 | 376.9 |
| Original grid without checkpoints | 813.0 | 2,494.9 | N/A | N/A |
| Original grid, checkpointed | 814.1 | 3,042.8 | N/A | N/A |
| Original modes, unroll 64 | 485.5 | 2,049.0 | 626.2 | 2,386.8 |
| Original modes, unroll 1 | 1,084.3 | 5,898.4 | 1,242.4 | 5,956.6 |
| Our autodiff | 938.4 | 4,349.2 | 1,072.0 | 4,683.5 |
| Our custom adjoint | 964.2 | 3,274.7 | 1,093.9 | 3,222.5 |
| Our custom adjoint without checkpoints | 945.3 | 2,452.7 | 1,074.3 | 2,294.6 |

**The original CUDA adjoint was fastest at both batch sizes.** Our fastest training configuration, the custom adjoint without checkpoints, took 6.57 times as long for one string and 6.09 times as long for four. Timings are for the entire batch. The grid cases ran only for one string.

With 256-step checkpoints, the published modal JAX configuration (unroll 64) was faster than ours at both batch sizes. Disabling unrolling in the original code reversed that ranking. Removing our checkpoints reduced the four-string training time from 3,222.5 to 2,294.6 ms, slightly below the original modal JAX time of 2,386.8 ms. Our estimated buffers increased from 17.6 to 1,889.9 MiB. The published modal JAX configuration used 31.2 MiB.

**Validation.** All 14 first-string gradient checks passed the original scaled relative L2 limit of 1e-7. The original methods also passed the 1e-9 audio limit. Our audio errors ranged from 1.011 to 1.013 times that limit, so all six of our rows failed the combined check. Within each batch size, all implementations agreed on the summed loss to within 1e-8 relative error.

The [raw GPU measurements](kc_original_gpu.csv) report XLA buffer estimates for JAX. The CUDA extension has no corresponding XLA estimate, so its memory fields are blank. These estimates do not measure peak GPU usage.

### Reproducing the Apocrita run

Place the original checkout at `ref` under the submission directory, alongside `jaxdiffmodal` and `benchmark`. Use a Python 3.12 virtual environment with the packages below. The runner generates the PyTorch references if the dedicated `cache` directory is empty. The [Slurm script](kc_apocrita.sh) runs the grid cases sequentially after the modal comparison.

```sh
source .venv/bin/activate
uv pip install 'jax[cuda12]==0.12.0.1' torch==2.14.1 ninja setuptools einops jaxtyping opt_einsum tabulate
sbatch benchmark/kc_apocrita.sh
```

## Reproduction and data

Run from the repository root using dedicated cache directories. These commands regenerate the references and overwrite the benchmark CSV files.

```sh
source .venv/bin/activate
python -m benchmark.iit_training /tmp/jdm-grad
python -m benchmark.iit_training /tmp/jdm-grad --memory-only
python -c 'from pathlib import Path; from benchmark.strang_plate import generate; generate(Path("/tmp/plate-reference"))'
python -m benchmark.iit_strang_precision /tmp/plate-reference
```

- [Training methodology](IIT_TRAINING.md), [training script](iit_training.py), [timings and buffers](iit_cost.csv), [peak process memory](iit_process_memory.csv) and [gradient values](iit_gradients.csv)
- [Six-solver accuracy and stability comparison](IIT_STRANG.md), [precision script](iit_strang_precision.py) and [forward results](iit_strang_precision.csv)
