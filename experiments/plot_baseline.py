"""Compare the physical cell centers with the exact final profiles."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from poroelasticity.analytical import BiotConfig, ManufacturedParameters, analytical_solution
from poroelasticity.numerical.gauss_seidel import solve_gauss_seidel


def main():
    config = BiotConfig()
    params = ManufacturedParameters()
    result = solve_gauss_seidel(config, params, spatial_cells=16, time_steps=32)
    if not result.converged:
        raise SystemExit("No final profile available")

    x = np.linspace(0, config.length, 300)
    exact = analytical_solution(config, x, config.final_time, params)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    for ax, title, curve, values in zip(
        axes, ("Displacement  u", "Pressure  p"), exact, (result.displacement, result.pressure)
    ):
        ax.plot(x, curve, color="#134569", lw=2.5, label="Analytical")
        ax.scatter(result.x[1:-1], values[1:-1], facecolor="white", edgecolor="#ce501a",
                   linewidth=1.7, zorder=3, label="Gauss–Seidel")
        ax.set_title(title, loc="left", weight="bold", color="#134569")
        ax.set(xlabel="Position x", xlim=(0, config.length), ylim=(0, 0.4))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, loc="lower left" if ax is axes[0] else "lower right")
    output = Path(__file__).resolve().parents[1] / "results/figures/baseline.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
