"""Aggregate paired seeds and plot the steel pilot from its saved CSV files."""

import csv
from pathlib import Path

import numpy as np


DIRECTORY = Path(__file__).parent
FIELDS = (
    "train_force",
    "validation_force",
    "q_ms50",
    "v_ms50",
    "q_early",
    "v_early",
    "q_late",
    "v_late",
)


def summary(setting):
    with (DIRECTORY / f"steel_fit_{setting}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for rank in sorted({int(row["rank"]) for row in rows}):
        group = [row for row in rows if int(row["rank"]) == rank]
        seeds = sorted({int(row["seed"]) for row in group})
        expected_seeds = [42] if setting == "pair" or rank == 0 else [42, 43, 44]
        if seeds != expected_seeds:
            raise ValueError(f"Unexpected seeds for {setting} rank {rank}: {seeds}")
        stats = []
        for seed in seeds:
            cases = [row for row in group if int(row["seed"]) == seed]
            keys = {(int(row["centre"]), float(row["peak_mm"])) for row in cases}
            expected = {
                (i, a)
                for i in ([2] if setting == "pair" else range(3))
                for a in (0.25, 0.5)
            }
            if keys != expected or len(keys) != len(cases):
                raise ValueError(
                    f"Incomplete or duplicated cases for {setting} {rank} {seed}"
                )
            stats.append(
                [np.median([float(row[field]) for row in cases]) for field in FIELDS]
            )
        yield rank, 100 * np.asarray(stats)


def plot():
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "steel-pilot"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.75, wspace=0.12)
    ink = "#182941"
    fig.suptitle(
        "Steel plate   /   Free forecasts from three unseen positions",
        x=0.06,
        y=0.97,
        ha="left",
        color=ink,
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.06,
        0.855,
        "Relative error over seconds 1–4   ·   Median of six releases per seed   ·   "
        "Whiskers span three seeds",
        color="#50627a",
        fontsize=10,
    )
    ranks = [rank for rank, _ in summary("diverse") if rank]
    for ax, field, title in zip(
        axes, ("q_late", "v_late"), ("Displacement", "Velocity"), strict=True
    ):
        ax.set_yscale("log")
        ax.set_ylim(1.7, 180)
        ax.set_yticks(
            [2, 3, 5, 10, 20, 50, 100], ["2%", "3%", "5%", "10%", "20%", "50%", "100%"]
        )
        ax.set_xticks(range(len(ranks)), [str(rank) for rank in ranks])
        ax.set_xlim(-0.36, len(ranks) - 0.64)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=11)
        ax.set_xlabel("Quadratic forms", color=ink)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4ec")
        ax.tick_params(which="both", length=0, labelcolor=ink)
        for setting, offset, colour, marker, label in [
            ("diverse", -0.09, "#09756e", "o", "400 iterations"),
            ("extended", 0.09, "#c04d19", "D", "1,200 iterations"),
        ]:
            for rank, values in summary(setting):
                if rank == 0:
                    ax.axhline(
                        values[0, FIELDS.index(field)],
                        ls="--",
                        color="#7a8291",
                        lw=1,
                        label="Linear baseline",
                    )
                    continue
                x = ranks.index(rank) + offset
                y = values[:, FIELDS.index(field)]
                ax.vlines(x, y.min(), y.max(), color=colour, lw=2)
                ax.scatter(
                    x,
                    np.median(y),
                    color=colour,
                    marker=marker,
                    s=42,
                    zorder=3,
                    label=label if rank == 1 else None,
                )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False)
    fig.savefig(DIRECTORY / "steel_pilot.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    for name in ("diverse", "extended", "symmetric", "pair"):
        for rank, stats in summary(name):
            print(
                name,
                rank,
                dict(
                    zip(FIELDS, np.median(stats, axis=0).round(3).tolist(), strict=True)
                ),
            )
    plot()
