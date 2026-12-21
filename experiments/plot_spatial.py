"""Compare median pressure errors on paired stiff-material cases."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(multiscale=False):
    path = Path(__file__).resolve().parents[1] / "results"
    version = "kaggle-v6" if multiscale else "kaggle-v5"
    data = json.loads((path / version / "paired.json").read_text())["cases"]
    groups = {"higher_mode": "Modes 1 + 5", "broad_decay": "Five-mode decay",
              "smooth_grf": "Gaussian, s = 1", "rough_grf": "Gaussian, s = 5",
              "unseen_11": "Modes 1 + 11"}
    labels = {"previous": "Previous PI-MIONet", "gaussian": "Expanded PI-MIONet",
              "gs_integrated": "Integrated Gauss-Seidel"}
    if multiscale:
        groups["pure_11"] = "Mode 11 alone"
        labels = {"gaussian": "Gaussian PI-MIONet", "multiscale": "Multiscale PI-MIONet",
                  "gs_integrated": "Integrated Gauss-Seidel"}
    fig, ax = plt.subplots(figsize=(10.5, 4.7), layout="constrained")
    y = np.arange(len(groups))[::-1]
    for i, (method, label) in enumerate(labels.items()):
        values = [np.median(np.array(data[key][method])[:, 1]) for key in groups]
        ax.scatter(values, y+(1-i)*.19, color=["#818fa2", "#006c72", "#c35412"][i],
                   label=label, s=56, marker=["s", "o", "^"][i], zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(y, list(groups.values()))
    ax.grid(axis="x", color="#ccd3db", linewidth=.7)
    ax.set_ylim(-.55, len(groups)-.45)
    ax.axhspan(-.55, 1.49 if multiscale else .49, color="#fcf0e4", zorder=0)
    ax.set_xlabel("Median relative L2 error in pressure (%) · logarithmic scale")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, frameon=False)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12)
    filename = "multiscale_comparison.png" if multiscale else "spatial_comparison.png"
    fig.savefig(path / "figures" / filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    main('--multiscale' in sys.argv)
