# jaxdiffmodal

[![arXiv](https://img.shields.io/badge/arXiv-2505.05940-b31b1b.svg)](https://arxiv.org/abs/2505.05940)

Fast, differentiable, and GPU-accelerated simulation framework for modelling the dynamics of strings, membranes, and plates using modal methods implemented in [JAX](https://github.com/google/jax).

## Features

- Differentiable implementation using JAX
- Simulates linear and nonlinear models:
  - Tension-modulated string (Kirchhoff–Carrier)
  - Tension-modulated membrane (Berger model)
  - von Kármán nonlinear plate
- Fast GPU-accelerated time integration
- Designed for real-time synthesis, inverse modelling, and dataset generation
- Includes example notebooks to reproduce results from the paper

## Installation

It is recommended to use the [`uv`](https://github.com/astral-sh/uv) package manager to install the environment and dependencies.

```bash
uv sync
```

Or if you want to install the development dependencies:

```bash
uv sync --extra dev --extra benchmark
```

Or using Python's native virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Differentiating mirrored IIT releases

`jaxdiffmodal.time_integrators.solve_iit` supports second and fourth order
for free, underdamped modes. Supply fixed diagonal string weights as a vector
or symmetric plate coupling matrices as a stack. Keep the sample interval
and coupling fixed. Fit modal damping, squared frequencies, nonlinear strength
and initial displacement or velocity.

```python
import jax
import jax.numpy as jnp
from jaxdiffmodal.time_integrators import solve_iit

def fit_loss(log_scales, method, damping, stiffness, coupling, q0, target):
    d, k, strength, amplitude = jnp.exp(log_scales)
    return solve_iit(
        d * damping, k * stiffness, 1 / 16000, len(target) + 1,
        coupling, amplitude * q0, order=4, strength=strength,
        differentiation=method, observations=target,
        sample_loss=lambda q, v, observed: jnp.sum((q - observed) ** 2),
    )

# target contains modal displacements after the initial sample.
reverse_gradient = jax.grad(fit_loss)  # pass "adjoint" or "autodiff"
forward_gradient = jax.jacfwd(fit_loss)  # pass "forward"
```

Omit both `sample_loss` and `observations` to return displacement and
velocity histories including the initial state. The streaming forward
method saves memory when the loss is a sum over samples. For driven systems
or arbitrary forces use `solve_tf_delta` or `solve_tf_fourth_order`.
See the [CPU and GPU comparison](benchmark/BENCHMARKS.md#iit-derivatives).

## Kirchhoff–Carrier string

`solve_kc` uses a rank-one implicit tension update in a JAX scan. Both
differentiation options use the same forward recurrence. This example starts
with a 2 mm first-mode displacement and reads the string at a quarter of its length.

```python
import jax.numpy as jnp
from jaxdiffmodal.ftm import StringParameters, string_eigenvalues
from jaxdiffmodal.time_integrators import solve_kc

p = StringParameters()
lam = string_eigenvalues(32, p.length)
q0 = jnp.zeros_like(lam).at[0].set(0.002 * p.length / 2)
pickup = (2 / p.length) * jnp.sin(jnp.pi * jnp.arange(1, 33) / 4)
state, displacement, velocity = solve_kc(
    p, lam, dt=1 / 48000, n_steps=4800, u0=q0,
    adjoint="custom", checkpoint=256, readout=pickup,
)
```

- The default `adjoint="autodiff"` supports forward and reverse differentiation.
  `"custom"` uses an analytical reverse scan. Set `checkpoint` to a block length
  to trade recomputation for less saved state in either mode.
- Omit `readout` for full modal histories in `forward_STL` coordinates.
  The final displacement and velocity in `state` always remain modal.
  Pass mass-normalised modal accelerations as `xs` with shape (samples, modes).
- For the [DMRN finite-difference scheme](https://github.com/ptablasdpaula/DMRN21-Kirchhoff_Carrier_String),
  use `jaxdiffmodal.kc.string_fd_eigenvalues(intervals, length, order=4)`
  with order 2 or 4. Supply `u1` to match a specific second displacement
  sample. The default Taylor start uses `u0`, `v0` and the first excitation.
- Choose a stable step satisfying
  `dt**2 * omega_squared + 2 * dt * d3 * lam / (rho * A) < 4` for every mode.
  The conservative update is second order. The reference's backward difference
  for frequency-dependent damping introduces a first-order term when `d3 != 0`.

## Testing

The project includes comprehensive tests to validate the Python implementation against MATLAB reference code.

### Running Tests

Prerequisites: The tests use `pytest` and require `scipy` for eigenvalue computations.

Run all tests from the project root directory:
```bash
python -m pytest tests/ -v
```

Run specific test modules:
```bash
# Test K and M matrix assembly with MATLAB comparison
python -m pytest tests/test_K_M_matlab_comparison.py -v

# Test integral functions (int1, int2, int4)
python -m pytest tests/test_intx_matlab_comparison.py -v

# Test matrix integration functions (i_mat)
python -m pytest tests/test_imat_matlab_comparison.py -v
```

### Generating MATLAB Reference Data

To regenerate MATLAB reference data (requires MATLAB installation and the `VKGong` submodule):
```bash
git submodule update --init
cd tests
matlab -batch test_K_M_matlab_reference
matlab -batch test_intx_matlab_reference
matlab -batch test_imat_matlab_reference
```

### Test Coverage

- **K, M matrix assembly**: Perfect match with MATLAB (1e-8 tolerance)
- **Airy stress coefficients**: Validated using MATLAB eigenvalues/eigenvectors as input (1e-6 tolerance)
- **Integral functions**: Comprehensive parameter space validation
- **Basic functionality**: Matrix properties, dimensions, and mathematical consistency

## Examples

The `docs/examples` directory includes:

- Synthetic and real-world inverse modelling experiments for strings and plates
- Optimisation of nonlinear parameters and coupling tensors
- Scripts to reproduce figures from the paper

The `benchmark` directory includes comparisons against:

- An optimised C++ implementation using Eigen and BLAS
- A JIT-compiled PyTorch implementation (GPU)
- A MATLAB baseline

> We plan to add more benchmarks, examples, and real-time synthesis demos in future updates.

## Acknowledgements

- Mode processing adapted from [VKPlate](https://github.com/Nemus-Project/VKPlate)
- Plate mode computation using [magpie-python](https://github.com/Nemus-Project/magpie-python)
- Coupling coefficient implementation based on [VKGong](https://github.com/rodrigodzf/VKGong)

