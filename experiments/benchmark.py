"""Evaluate a trained run on the default manufactured case at final time."""
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from poroelasticity.analytical import BiotConfig, ManufacturedParameters, analytical_solution, source_terms, initial_conditions
from poroelasticity.neural.model import create_model
from poroelasticity.numerical.gauss_seidel import solve_gauss_seidel


def benchmark(folder, modal=False):
    args = json.loads((folder / "config.json").read_text())
    constrained = "lbfgs_limit" in args
    cfg = BiotConfig() if modal or constrained else BiotConfig(**{key: args[key] for key in vars(BiotConfig())})
    params = ManufacturedParameters()
    if constrained:
        from poroelasticity.neural.constrained import predictor, sensors as encode
        tf.keras.backend.set_floatx("float64")
        enhanced = predictor(folder)
        nx, nt = 51, 101
    elif modal:
        from poroelasticity.neural.modal import predictor
        modal_predict = predictor(folder)
        nx, nt = 51, 101
    else:
        tf.keras.backend.set_floatx(args["dtype"])
        nx, nt = args["size_x"], args["size_t"]
        model = create_model(cfg, nx, nt, args["neurons"], args["hidden_layers"])
        model.load_weights(folder / "best.weights.h5")
    x = (np.arange(32) + 0.5) * cfg.length / 32
    exact = analytical_solution(cfg, x, cfg.final_time, params)

    @tf.function
    def predict(inputs):
        return model(inputs, training=False)

    def neural():
        sensors = np.linspace(0, cfg.length, nx)
        times = np.linspace(0, cfg.final_time, nt)
        branches = (*initial_conditions(cfg, sensors, params),
                    *source_terms(cfg, *np.meshgrid(sensors, times), params))
        if constrained:
            values = enhanced(encode(*branches)[None, :], x, np.full_like(x, cfg.final_time))
            return tuple(v.numpy().ravel() for v in values[:2])
        if modal:
            u0, p0, f, g = branches
            row = np.r_[u0[0], p0[-1], f[:, 0], g[:, -1]][None, :]
            coords = x.astype(np.float32)
            values = modal_predict(row, coords, np.full_like(coords, cfg.final_time))
            return tuple(v.numpy().ravel() for v in values[:2])
        inputs = [np.tile(v.ravel(), (32, 1)).astype(args["dtype"]) for v in branches]
        inputs.append(np.column_stack((x, np.full_like(x, cfg.final_time))).astype(args["dtype"]))
        return tuple(v.numpy().ravel() for v in predict(inputs)[:2])

    def numerical():
        result = solve_gauss_seidel(cfg, params, 32, 64)
        if not result.converged:
            raise RuntimeError("Gauss-Seidel failed")
        np.testing.assert_allclose(x, result.x[1:-1])
        return result.displacement[1:-1], result.pressure[1:-1]

    report = {"cpu": platform.processor(), "tensorflow": tf.__version__,
              "gpu": [tf.config.experimental.get_device_details(d).get("device_name")
                      for d in tf.config.list_physical_devices("GPU")]}
    neural()
    label = "constrained" if constrained else "modal" if modal else "mionet"
    for name, fn, repeats in [(label, neural, 30), ("gauss_seidel", numerical, 3)]:
        durations = []
        for _ in range(repeats):
            start = perf_counter()
            fields = fn()
            durations.append(perf_counter() - start)
        stats = {"seconds": durations, "median_seconds": float(np.median(durations))}
        for key, truth, values in zip(("u", "p"), exact, fields):
            np.testing.assert_equal(np.isfinite(values).all(), True)
            stats[key + "_mape"] = float(100 * np.mean(abs((values - truth) / truth)))
            stats[key + "_relative_l2"] = float(np.linalg.norm(values - truth) / np.linalg.norm(truth))
        report[name] = stats
        print(name, stats, flush=True)
        (folder / "benchmark.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]), "--modal" in sys.argv[2:])
