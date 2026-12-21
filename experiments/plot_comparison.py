"""Plot validation loss and paired final-time pressure errors."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    folder = results / "kaggle-v3"
    scores = json.loads((folder / "paired.json").read_text())
    with (folder / "history.tsv").open() as stream:
        history = [r for r in csv.DictReader(stream, delimiter="\t") if r["phase"] == "adam"]
    steps = np.array([int(r["step"]) for r in history])
    mse = np.array([float(r["validation_mse"]) for r in history])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    blue, orange = "#134569", "#ce501a"
    a.semilogy(steps/1000, mse, color="#93bed8", lw=1, label="Validation")
    a.semilogy(steps/1000, np.minimum.accumulate(mse), color=blue, lw=2, label="Best so far")
    a.set(xlabel="Adam updates (thousands)", ylabel="Residual MSE", xlim=(0, 100))
    a.legend(frameon=False, loc="lower left")
    for i, key in enumerate(("v1", "modal", "constrained")):
        row = scores[f"{key}_p_final_mape_pct"]
        b.plot([i, i], [row["median"], row["p95"]], color="#93bed8", lw=3)
        for stat, color, name in [("median", blue, "Median"), ("p95", orange, "95th percentile")]:
            b.scatter(i, row[stat], color=color, s=50, zorder=3, label=name if not i else None)
    b.set(yscale="log", ylabel="Pressure MAPE (%)", xlim=(-0.45, 2.45))
    b.set_xticks(range(3), ["Original", "Modal", "Constrained"])
    b.legend(frameon=False, loc="upper right")
    for ax, title in zip((a, b), ("Physics validation", "Final pressure across 256 cases")):
        ax.set_title(title, loc="left", weight="bold", color=blue)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(results / "figures/pressure_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
