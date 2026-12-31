"""Check the batch-32 plate gradients in float64 using small chunks."""

import argparse
import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmark.iit_derivatives import evaluator
from benchmark.iit_training import arguments, FRAMES


def check(folder, order, chunk):
    _, *system = arguments(folder / "plate", FRAMES, 3, jnp.float64)
    theta = np.zeros((32, 4))
    theta[:, 3] = np.log(1 - np.arange(32) / 256)
    results = {}
    for method in ("autodiff", "adjoint", "forward"):
        print(order, method, file=sys.stderr, flush=True)
        fn = evaluator(order, method, FRAMES)
        parts = [fn(jnp.asarray(x), *system) for x in np.split(theta, 32 // chunk)]
        results[method] = tuple(np.concatenate(arrays) for arrays in zip(*parts))
        jax.clear_caches()
    values, gradients = results.pop("autodiff")
    for method, (value, gradient) in results.items():
        relative = np.linalg.norm(gradient - gradients, axis=1) / np.linalg.norm(
            gradients, axis=1
        )
        for i in range(len(theta)):
            yield dict(
                order=order,
                method=method,
                release=i,
                amplitude=np.exp(theta[i, 3]),
                relative_loss=abs(value[i] - values[i]) / abs(values[i]),
                relative_gradient=relative[i],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--chunk", type=int, choices=[1, 2, 4, 8, 16, 32], default=4)
    parser.add_argument("--order", type=int, choices=[2, 4], default=4)
    args = parser.parse_args()
    with jax.enable_x64(), jax.default_matmul_precision("highest"):
        rows = list(check(args.folder, args.order, args.chunk))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if not all(
            np.isfinite(row["relative_loss"]) and row["relative_gradient"] < 1e-7
            for row in rows
        ):
            raise ValueError("Check float64 derivative agreement")
