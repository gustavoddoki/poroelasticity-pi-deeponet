"""Grid/time-step sensitivity for the unit-amplitude stiff reference case."""
import json
from pathlib import Path

import numpy as np

from benchmark_realistic import Case, L, T, metrics, numerical


def study():
    case = Case((1,), np.ones((1, 2)), np.ones((1, 2)))
    data = []
    for cells, steps in [(16, 32), (32, 64), (32, 128), (32, 256)]:
        x = (np.arange(cells)+0.5)*L/cells
        truth = case.fields(x, T)
        row = {"cells": cells, "time_steps": steps}
        for integrated, name in [(False, "original"), (True, "integrated")]:
            fields = numerical(case, integrated, cells, steps)
            row[name] = metrics(fields, truth)
        print(row, flush=True)
        data.append(row)
    return data


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "results/kaggle-v4"
    output.mkdir(exist_ok=True)
    (output / "local_refinement.json").write_text(json.dumps(study(), indent=2))
