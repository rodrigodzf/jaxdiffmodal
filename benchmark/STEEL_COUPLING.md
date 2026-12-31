# Does the steel plate model recover the cubic coupling law?

The [32-form pilot](STEEL_PILOT.md) predicts the observed releases well, but it does not recover the full nonlinear force map of the 48-mode simulator. All comparisons use the existing fits without retraining. The target is the simulator with 128 Airy modes.

## Coefficients

For symmetric forms B, construct the unique fully symmetric coefficients of the force polynomial by averaging the three pairings of four indices.

```
T[i,j,k,l] = sum_r (B[r,i,j] B[r,k,l] + B[r,i,k] B[r,j,l] + B[r,i,l] B[r,j,k]) / 3
F[i] = sum_jkl T[i,j,k,l] q[j] q[k] q[l]
```

This removes ambiguity from rotations, permutations and sign changes of the learnt forms. The entries below are relative Frobenius errors (%) against the corresponding simulator block. Each learnt column gives the median of seeds 42–44 after 1,200 iterations.

| Inputs and outputs | Learnt 16 | Learnt 32 | Simulator SVD 32 |
|---|---:|---:|---:|
| Inputs 1–10, outputs 1–10 | 14.79 | 7.50 | 23.88 |
| Inputs 1–10, outputs 11–48 | 41.14 | 30.28 | 21.63 |
| Inputs 1–10, all outputs | 36.86 | 26.96 | 22.15 |
| All inputs and outputs | 99.36 | 99.54 | 38.84 |

The 32-form fit has only 5.79% of the simulator tensor norm and cosine similarity 0.109. The block with all three inputs in modes 1–10 contains only 0.0116% of the squared full tensor norm. By contrast, these modes contain 99.43% of squared displacement over the 1,024 training samples. Displacement power and coefficient norm measure different quantities.

## Force probes

Pooled relative L2 force errors (%) against the exact simulator force evaluated at the same displacement. These are instantaneous comparisons and exclude time integration error in predicted trajectories.

| Displacements | Learnt 16 | Learnt 32 | Simulator SVD 32 |
|---|---:|---:|---:|
| Training samples | 1.29 | 0.78 | 13.46 |
| Validation samples | 12.48 | 9.41 | 16.80 |
| 512 new Gaussian releases | 8.19 | 5.86 | 16.51 |
| Random directions in modes 1–10 | 29.62 | 21.58 | 23.37 |
| Random directions in all modes | 98.37 | 98.76 | 40.24 |
| Random directions scaled by inverse frequency | 71.44 | 68.49 | 27.81 |

Gaussian releases use fresh centres in the same central 60% of the plate, 0.5 mm peak and the original ten-mode projection. Each random test uses 2,048 directions drawn uniformly on a sphere of radius 0.1 mm in modal coordinates. The last row rescales the same full directions by the fundamental frequency divided by each mode frequency. This gives equal expected linear potential energy per mode. All probes use seed 20261230. They test the force law away from the training trajectories.

The SVD control flattens the simulator forms into rows, computes a singular value decomposition and retains the first 32 right singular vectors scaled by their singular values. It shows that 32 forms can represent more of the global law. It uses privileged simulator data and gives no optimality bound for the symmetric tensor. Retaining all 128 recovers the force and tensor to numerical precision.

A controlled follow-up would vary the excitation distribution while fixing sample count, model size and optimiser. Include independent modal mixtures scaled by inverse frequency and retain Gaussian validation to measure the trade-off.

Run `source .venv/bin/activate` and `python -m benchmark.steel_coupling outputs/steel-pilot`. See the [audit](steel_coupling.py), [per-seed results](steel_coupling.csv) and [invariance test](../tests/test_steel_pilot.py). The CSV stores errors as fractions.

[Matched excitation comparison](STEEL_EXCITATION.md)
