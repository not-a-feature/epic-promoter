"""Reproduce the EPIC ensemble performance figure from archived scores."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    figures = Path(__file__).resolve().parent / "figures"
    with (figures / "performance.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    species = [row["species"] for row in rows]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.6, 3.9))
    panels = [
        ("average_precision", "Average precision", "#225e90", 0.4, 0.1),
        ("dense_rank_correlation", "Dense-rank correlation", "#137867", 0.7, 0.2),
    ]
    for axis, (key, label, color, limit, interval) in zip(axes, panels, strict=True):
        scores = [float(row[key]) for row in rows]
        bars = axis.barh(species, scores, height=0.46, color=color)
        axis.bar_label(bars, fmt="%.3f", padding=5, fontsize=10)
        axis.set(xlim=(0, limit), xticks=[interval * i for i in range(4)])
        axis.set_title(label, loc="left", fontsize=12, weight="medium")
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
        axis.tick_params(axis="both", length=0, pad=6)
    axes[0].invert_yaxis()
    fig.text(0.13, 0.93, "EPIC ensemble performance", fontsize=17, weight="bold")
    fig.text(0.13, 0.06, "Public evaluation scores of submitted ensembles · 16 December 2026",
             fontsize=10, color="#475569")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.79, bottom=0.15, wspace=0.21)
    fig.savefig(figures / "performance.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
