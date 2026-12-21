"""Replay both stiff-material checkpoints and pair them with the Kaggle solves."""
import json
import sys
from pathlib import Path

import numpy as np

from poroelasticity.gaussian import TEST, draw
from poroelasticity.neural.constrained import predictor
from poroelasticity.realistic import FAMILIES, L, T


def compare(old, new):
    report = json.loads((new / "realistic.json").read_text())
    previous = json.loads((old / "realistic.json").read_text())
    models = [predictor(folder, realistic=True) for folder in (old, new)]
    rng = np.random.default_rng(report["seed"])
    x = (np.arange(32)+.5)*L/32
    t = np.full_like(x, T)
    result = {}
    for family in (*FAMILIES, *TEST):
        cases = [draw(rng, family) for _ in range(report["cases_per_family"])]
        refs = np.stack([case.fields(x, T) for case in cases])
        rows = np.stack([case.sensors() for case in cases])
        scores = report["families"][family]
        summary = {}
        for method, predict in zip(("previous", "gaussian"), models):
            pred = np.stack([v.numpy() for v in predict(rows, x, t)[:2]], axis=1)
            errors = 100*np.linalg.norm(pred-refs, axis=2)/np.linalg.norm(refs, axis=2)
            if method == "gaussian" or family in FAMILIES:
                source = report if method == "gaussian" else previous
                saved = source["families"][family]["mionet"]["errors_pct"]
                np.testing.assert_allclose(errors, [[r["u"], r["p"]] for r in saved],
                                           rtol=1e-5, atol=1e-6)
            summary[method] = errors.tolist()
        summary["gs_integrated"] = [[r["u"], r["p"]] for r in scores["gs_integrated"]["errors_pct"]]
        result[family] = summary
        print(family, {k: np.median(v, axis=0).round(7).tolist() for k, v in summary.items()},
              "wins vs old", np.sum(np.array(summary["gaussian"]) < summary["previous"], axis=0))
    (new / "paired.json").write_text(json.dumps(
        {"columns": ["displacement_relative_l2_pct", "pressure_relative_l2_pct"],
         "seed": report["seed"], "cases": result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
