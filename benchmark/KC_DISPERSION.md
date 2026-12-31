# Dispersion correction on the string and plate

The [experiment](kc_dispersion.py) uses the four-second tracking loss and
DOP853 sensitivities from [IIT training](IIT_TRAINING.md). It covers one
1 mm string release and the same 12 plate releases as the IIT benchmark,
with ten modes, 16 kHz, float32 and one step per sample. The string uses
the default StringParameters and a Gaussian centred at 0.31 of its length
with a 2 cm standard deviation. Timings use seven synchronised calls after
two warm-ups on an Apple M5 CPU with JAX 0.10.0. Buffer sizes are XLA estimates.

## Plate results

| Method | Median relative gradient error | Negative gradient cosines |
|---|---:|---:|
| Uncorrected polarised | 97.16% | 5/12 |
| Corrected polarised | 73.71% | 4/12 |
| Mirrored IIT 2nd | 4.18% | 2/12 |
| Mirrored IIT 4th | 0.0763% | 0/12 |

The corrected plate gradient error remained 73.75% in float64. All three
0.5 mm releases and one 1 mm release had negative gradient cosines in float32.
The [plate data](kc_plate.csv) and [string data](kc_string.csv) include
relative trajectory errors over the first 63,999 samples, since the delayed
target in the training cache omits the last sample. The gradient metric
uses exactly the same samples as [IIT](BENCHMARKS.md).

## Method

The rows of Z are the modal stress directions H_i q. The plate replaces
the string's single outer product with ZᵀZ. The implicit force uses the
average of the previous and following displacements. Each plate step
solves a symmetric positive definite system by Cholesky factorisation
after diagonal rescaling. The string uses a rank-one solve.

The uncorrected control uses centred modal damping. The correction fits
the damped linear poles, scales the nonlinear impulse by the exact linear
velocity-to-displacement coefficient and adjusts initialisation and
velocity reconstruction. Both variants carry displacement increments and
use native JAX reverse mode with step rematerialisation. The public string
solver uses a different damping convention and has its own custom adjoint.

## Reproduction

Use an existing IIT training cache and a separate empty string cache.
The string command generates its own reference on first use. Add
`--double` for float64 or `--frames 4096` for a shorter window.

```sh
source .venv/bin/activate
python -m benchmark.kc_dispersion --string /tmp/kc-string
python -m benchmark.kc_dispersion /tmp/jdm-grad
```
