"""Plot the mode-11 routing ablation from paired final pressure profiles."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    scores = json.loads((root / "kaggle-v7/paired.json").read_text())["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharex=True, sharey=True, layout="constrained")
    labels = {"gaussian": "Gaussian", "multiscale": "Multiscale",
              "gs_integrated": "Gauss-Seidel", "routing_only": "Routing only", "hybrid": "Hybrid"}
    for ax, key, title in zip(axes, ["unseen_11", "pure_11"], ["Modes 1 + 11", "Mode 11 alone"]):
        for i, method in enumerate(labels):
            pressure = np.asarray(scores[key][method])[:, 1]
            med = np.median(pressure)
            color = "#007568" if method == "hybrid" else "#c35412" if method == "gs_integrated" else "#365574"
            ax.plot([min(pressure), max(pressure)], [i, i], color=color, lw=2, alpha=.5)
            ax.scatter(med, i, s=56, color=color, edgecolor="white", zorder=3)
            ax.annotate(f"{med:.3g}%", (med, i), xytext=(0, 8), textcoords="offset points",
                        ha="center", color=color, weight="bold", fontsize=9)
        ax.set(xscale="log", xlim=(.0005, 10000), ylim=(4.45, -.8),
               xlabel="Relative pressure error (%)")
        ax.set_yticks(range(len(labels)), list(labels.values()))
        ax.set_title(title, loc="left", color="#134569", weight="bold")
        ax.grid(axis="x", color="#ccd3db", linewidth=.7)
        ax.axhspan(3.53, 4.45, color="#e2f5ed", zorder=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    fig.savefig(root / "figures/hybrid_comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
