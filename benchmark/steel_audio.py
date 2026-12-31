"""Phase-insensitive evaluation at three virtual velocity pickups."""

import argparse
import base64
import io
import json
from pathlib import Path

import jax
import numpy as np
from scipy.io import wavfile
from scipy.signal import windows

from benchmark.plate_modes import simulate
from benchmark.steel_channels import SPLITS
from benchmark.steel_energy import write_table
from benchmark.steel_fit import trajectory
from benchmark.steel_observation import grid_basis
from benchmark.strang_plate import RATE


PICKUPS = ((5, 7), (9, 5), (3, 12))
METHODS = ("multiscale", "hybrid256", "hybrid512")


def generate(folder):
    t = np.load(folder / "training.npz")
    phi = grid_basis(t["i"], t["j"])
    indices = [(i - 1) * 16 + j - 1 for i, j in PICKUPS]
    for split, draw, seeds in SPLITS:
        reference = (
            trajectory(folder, 48, 128)
            if split == "validation"
            else np.load(folder / "weak-fresh.npy", mmap_mode="r")
        )
        signals = {"reference": reference[:, :, 1] @ phi[indices].T}
        for method in METHODS:
            path = folder / f"{method}-40-{draw}"
            basis = np.load(path / "blind-basis.npy")
            for seed in seeds:
                model = np.load(path / f"blind-{seed}.npz")
                shapes = basis @ model["rotation"]
                initial = reference[:, 0, 0] @ phi.T @ shapes
                pred = simulate(
                    model["d"], model["k"], model["b"], initial, 2, frames=4 * RATE
                )
                signals[f"{method}_{seed}"] = pred[:, :, 1] @ shapes[indices].T
                print(split, method, seed, flush=True)
        np.savez(folder / f"pickups-{split}.npz", **signals)


def magnitude(x, size, nfft=None):
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[:: size // 4]
    return np.abs(np.fft.rfft(frames * windows.hann(size, sym=False), n=nfft, axis=1))


def strongest(x):
    size = 4096
    nfft = size * 4
    mag = magnitude(x, size, nfft)
    index = mag[:, 5:-1].argmax(axis=1) + 5
    a, b, c = np.log(
        np.maximum(
            mag[np.arange(len(index))[:, None], index[:, None] + [-1, 0, 1]], 1e-20
        )
    ).T
    return (index + 0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-15)) * RATE / nfft


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-15))


def metrics(ref, pred):
    result = {}
    errors = []
    cosines = []
    for size in (256, 1024, 4096):
        a, b = magnitude(ref, size), magnitude(pred, size)
        errors.append(np.linalg.norm(a - b) / np.linalg.norm(a))
        cosines.append(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    result["spectral_error"] = np.mean(errors)
    result["cosine"] = np.mean(cosines)

    def envelope(x):
        return db(np.sqrt(np.mean(x.reshape(-1, RATE // 10) ** 2, axis=1)))

    levels = envelope(ref)
    diff = envelope(pred) - levels
    result["level_mae_db"] = np.mean(abs(diff))
    result["tail_db"] = np.mean(diff[-10:])
    cents = abs(1200 * np.log2(strongest(pred) / strongest(ref)))
    result["peak_median_cents"] = np.median(cents)
    result["peak_within_10"] = np.mean(cents < 10)
    result["peak_within_50"] = np.mean(cents < 50)
    for label, seg in [("attack", slice(0, RATE // 4)), ("late", slice(RATE, None))]:
        a, b = magnitude(ref[seg], 1024), magnitude(pred[seg], 1024)
        result[label + "_error"] = np.linalg.norm(a - b) / np.linalg.norm(a)
        if label == "attack":
            high = np.fft.rfftfreq(1024, 1 / RATE) >= 500
            result["high_db"] = db(np.linalg.norm(b[:, high])) - db(
                np.linalg.norm(a[:, high])
            )
            result["high_error"] = np.linalg.norm(
                a[:, high] - b[:, high]
            ) / np.linalg.norm(a[:, high])
            result["high_fraction"] = np.sum(a[:, high] ** 2) / np.sum(a**2)
            result["attack_cosine"] = np.sum(a * b) / (
                np.linalg.norm(a) * np.linalg.norm(b)
            )
    return result


def report(folder):
    rows = []
    summary = []
    for split, draw, seeds in SPLITS:
        signals = np.load(folder / f"pickups-{split}.npz")
        ref = signals["reference"]
        for method in METHODS:
            group = []
            for seed in seeds:
                pred = signals[f"{method}_{seed}"]
                for i in range(len(ref)):
                    for j, point in enumerate(PICKUPS):
                        values = metrics(ref[i, :, j], pred[i, :, j])
                        group.append(
                            dict(
                                split=split,
                                method=method,
                                seed=seed,
                                centre=i // 2,
                                peak_mm=(
                                    (0.25 if split == "validation" else 0.375),
                                    0.5,
                                )[i % 2],
                                x=point[0],
                                y=point[1],
                                **values,
                            )
                        )
            rows.extend(group)
            medians = {
                k: np.median(
                    [
                        np.median([r[k] for r in group if r["seed"] == seed])
                        for seed in seeds
                    ]
                )
                for k in values
            }
            summary.append(dict(split=split, method=method, **medians))
            print(split, method, np.round(list(medians.values()), 5))
    write_table("audio", rows)
    write_table("audio_summary", summary)


def encode(signal):
    stream = io.BytesIO()
    wavfile.write(stream, RATE, np.rint(signal * 32767).astype("<i2"))
    return base64.b64encode(stream.getvalue()).decode()


def listening_example(signals, label):
    signals_i = signals.copy()
    signals_i *= 0.75 / np.max(abs(signals_i))
    signals_i[:, -160:] *= np.linspace(1.0, 0.0, 160)
    spectra = []
    for segment in (slice(0, RATE // 4), slice(RATE, None)):
        mag = np.stack(
            [
                np.sqrt(np.mean(magnitude(x[segment], 2048, 8192) ** 2, axis=0))[:616]
                for x in signals_i
            ]
        )
        spectra.append(np.round(db(mag / mag.max()), 2).tolist())
    return dict(label=label, clips=[encode(a) for a in signals_i], spectra=spectra)


def listening(folder):
    examples = []
    for split, _, _ in SPLITS:
        signals = np.load(folder / f"pickups-{split}.npz")
        raw = np.stack(
            [
                signals[key][:, :, 0]
                for key in ["reference", *[f"{m}_42" for m in METHODS]]
            ]
        )
        for i in range(6):
            peak = ((0.25 if split == "validation" else 0.375), 0.5)[i % 2]
            group = "First" if split == "validation" else "Second"
            label = f"{group} set · position {i // 2 + 1} · {peak} mm"
            example = listening_example(raw[:, i], label)
            examples.append(example)
            if split == "validation" and i == 3:
                for idx, name in ((0, "reference"), (2, "prediction")):
                    (folder / f"plate-{name}.wav").write_bytes(
                        base64.b64decode(example["clips"][idx])
                    )
    template = Path(__file__).with_suffix(".html").read_text()
    (folder / "plate-listening.html").write_text(
        template.replace("__EXAMPLES__", json.dumps(examples))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        if not args.score_only:
            generate(args.folder)
        report(args.folder)
        listening(args.folder)
