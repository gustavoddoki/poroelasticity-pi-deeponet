"""Paired checkpoint replay. Neither model sees mode indices at prediction time."""
import json
from pathlib import Path
import sys

import numpy as np

from poroelasticity.gaussian import TEST, draw
from poroelasticity.neural.constrained import predictor as previous
from poroelasticity.neural.multiscale import predictor
from poroelasticity.realistic import Case, FAMILIES, L, T


def evaluate(old, new, hybrid=None):
    runs = [json.loads((d / "realistic.json").read_text()) for d in (old, new)]
    assert runs[0]["seed"] == runs[1]["seed"]
    assert runs[0]["cases_per_family"] == runs[1]["cases_per_family"] == 16
    models = [previous(old, realistic=True), predictor(new)]
    names = ["gaussian", "multiscale"]
    if hybrid is not None:
        from poroelasticity.neural.hybrid import predictor as combine
        assert old.resolve() == (new.parent / "kaggle-v5").resolve()
        assert new.name == "kaggle-v6"
        names.extend(["routing_only", "hybrid"])
        models.extend([combine(hybrid, new.parent, corrected=False), combine(hybrid, new.parent)])
        runs.extend([None, json.loads((hybrid / "realistic.json").read_text())])
        assert runs[-1]["seed"] == runs[0]["seed"] and runs[-1]["cases_per_family"] == 16
    rng = np.random.default_rng(runs[1]["seed"])
    x = (np.arange(32)+.5)*L/32
    t = np.full_like(x, T)
    result = {}
    for family in (*FAMILIES, *TEST, "pure_11"):
        if family == "pure_11":
            extra = np.random.default_rng(291013)
            cases = [Case((11,), extra.uniform(.5, 1.5, (1, 2)), extra.uniform(.5, 2., (1, 2)))
                     for _ in range(16)]
        else:
            cases = [draw(rng, family) for _ in range(16)]
        rows = np.stack([c.sensors() for c in cases])
        truth = np.stack([c.fields(x, T) for c in cases])

        def errors(fields):
            return (100*np.linalg.norm(fields-truth, axis=-1)/np.linalg.norm(truth, axis=-1))

        scores = {}
        for name, model, report in zip(names, models, runs):
            measured = errors(np.stack(model(rows, x, t)[:2], axis=1))
            if family != "pure_11" and report is not None:
                saved = report["families"][family]["mionet"]["errors_pct"]
                np.testing.assert_allclose(measured, [[r["u"], r["p"]] for r in saved],
                                           rtol=1e-5, atol=1e-6)
            scores[name] = measured.tolist()
        if family == "pure_11":
            from benchmark_realistic import numerical
            scores["gs_integrated"] = errors(np.stack([numerical(c, True)[:2] for c in cases])).tolist()
        else:
            saved = runs[-1]["families"][family]["gs_integrated"]["errors_pct"]
            scores["gs_integrated"] = [[r["u"], r["p"]] for r in saved]
        result[family] = scores
        print(family, {name: np.median(v, axis=0).round(8).tolist() for name, v in scores.items()})
    ((hybrid or new) / "paired.json").write_text(json.dumps(dict(
        columns=["displacement_relative_l2_pct", "pressure_relative_l2_pct"],
        seed=runs[1]["seed"], pure_11_seed=291013, cases=result), indent=2, allow_nan=False))


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
