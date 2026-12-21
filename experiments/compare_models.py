"""Paired evaluation of saved models on unseen functions from the same family."""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from poroelasticity.analytical import ManufacturedParameters, analytical_solution, initial_conditions, source_terms
from poroelasticity.neural.modal import CFG, TIMES, predictor
from poroelasticity.neural.model import create_model
from poroelasticity.neural.sampling import random_manufactured_parameters


def evaluate(old, new, constrained=None):
    rng = np.random.default_rng(420001)
    original = create_model(CFG, 51, 101, 128, 5)
    original.load_weights(old / "best.weights.h5")
    improved = predictor(new)

    if constrained:
        from poroelasticity.neural.constrained import predictor as build, sensors as encode
        enhanced = build(constrained)

    @tf.function
    def v1(inputs):
        return original(inputs, training=False)[:2]

    sensors = np.linspace(0, CFG.length, 51)
    grid = np.meshgrid(sensors, TIMES)
    centers = (np.arange(32) + .5)*CFG.length/32
    x = np.r_[centers, rng.uniform(0, CFG.length, 64)]
    t = np.r_[np.full(32, CFG.final_time), rng.uniform(0, CFG.final_time, 64)]
    coords = np.column_stack((x, t)).astype(np.float32)
    output = {"seed": 420001, "cases": 256}
    errors = {}
    for i in range(257):
        params = random_manufactured_parameters(rng) if i else ManufacturedParameters()
        exact = analytical_solution(CFG, x, t, params)
        u0, p0 = initial_conditions(CFG, sensors, params)
        f, g = source_terms(CFG, *grid, params)
        inputs = [np.tile(y.ravel(), (len(x), 1)).astype(np.float32) for y in (u0, p0, f, g)]
        row = np.r_[u0[0], p0[-1], f[:, 0], g[:, -1]][None, :]
        predictions = {"v1": v1(inputs + [coords]),
                       "modal": improved(row, coords[:, 0], coords[:, 1])[:2]}
        if constrained:
            predictions['constrained'] = enhanced(encode(u0, p0, f, g)[None, :], x, t)[:2]
        for name, fields in predictions.items():
            for field, truth, predicted in zip(("u", "p"), exact, fields):
                diff = predicted.numpy().ravel() - truth
                mape = 100 * np.mean(np.abs(diff[:32] / truth[:32]))
                if i == 0:
                    output[f"default_{name}_{field}_mape_pct"] = float(mape)
                    continue
                l2 = 100 * np.linalg.norm(diff[32:]) / np.linalg.norm(truth[32:])
                errors.setdefault(f"{name}_{field}_final_mape_pct", []).append(mape)
                errors.setdefault(f"{name}_{field}_space_time_relative_l2_pct", []).append(l2)
    for key, values in errors.items():
        output[key] = dict(mean=float(np.mean(values)), median=float(np.median(values)),
                           p95=float(np.percentile(values, 95)))
    for field in ("u", "p"):
        output[f"cases_improved_{field}"] = int(np.sum(
            np.array(errors[f"modal_{field}_final_mape_pct"]) < errors[f"v1_{field}_final_mape_pct"]))
        if constrained:
            output[f"constrained_improved_vs_v1_{field}"] = int(np.sum(
                np.array(errors[f"constrained_{field}_final_mape_pct"]) < errors[f"v1_{field}_final_mape_pct"]))
    report = json.dumps(output, indent=2, allow_nan=False)
    print(report)
    ((constrained or new) / "paired.json").write_text(report)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
