"""Compare final fields for identical forcing on a 32 x 64 grid."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from poroelasticity.numerical.gauss_seidel import _sweep, _coefficients
from poroelasticity.realistic import CFG, Case, E, FAMILIES, K, L, T, sample

sweep = njit(_sweep)


@njit
def solve(u, p, f, g, h, coefficients, dt, dx, integrated):
    """Use both equations' relative update norms, avoiding a mechanics-only stop."""
    c1, c2, c3, c4 = coefficients
    r = E*K*dt/dx**2
    sweeps = 0
    for step in range(len(f)):
        up, pp = u.copy(), p.copy()
        for _ in range(30000):
            old_u, old_p = u.copy(), p.copy()
            if integrated:
                p[0] = -p[1]
                for i in range(1, len(p)-1):
                    p[i] = (pp[i] + E*dt*h[step, i] + r*(p[i-1]+p[i+1]))/(1+2*r)
                p[-1] = p[-2]
                u[0] = u[1]
                for i in range(1, len(u)-1):
                    u[i] = (c1*(u[i-1]+u[i+1])+c2*(p[i-1]-p[i+1])+f[step, i])/(2*c1)
                u[-1] = -u[-2]
            else:
                sweep(u, p, up, pp, f[step], g[step], c1, c2, c3, c4, dt)
            sweeps += 1
            du = dp = 0.
            su = sp = 1.
            for i in range(len(u)):
                du = max(du, abs(u[i]-old_u[i]))
                dp = max(dp, abs(p[i]-old_p[i]))
                su = max(su, abs(u[i]))
                sp = max(sp, abs(p[i]))
            if max(du/su, dp/sp) < 1.e-11:
                break
        else:
            raise RuntimeError("Gauss-Seidel iteration limit")
    return u[1:-1], p[1:-1], sweeps


def numerical(case, integrated, cells=32, steps=64):
    dx, dt = L/cells, T/steps
    x = (np.arange(cells+2)-0.5)*dx
    t = np.arange(1, steps+1)[:, None]*dt
    return solve(*case.fields(x, 0.), *case.sources(x, t),
                 _coefficients(CFG, dx, dt), dt, dx, integrated)


def metrics(fields, truth):
    return {key: float(100*np.linalg.norm(y-ref)/np.linalg.norm(ref))
            for key, y, ref in zip(("u", "p"), fields, truth)}


def benchmark(folder, count=16):
    from poroelasticity.gaussian import TEST, draw
    config = json.loads((folder / "config.json").read_text())
    expanded = "spatial_modes" in config
    import tensorflow as tf
    tf.keras.backend.set_floatx("float64")
    if config.get("model") == "hybrid":
        from poroelasticity.neural.hybrid import predictor
        predict = predictor(folder)
    elif config.get("model") == "multiscale":
        from poroelasticity.neural.multiscale import predictor
        predict = predictor(folder)
    else:
        from poroelasticity.neural.constrained import predictor
        predict = predictor(folder, realistic=True)
    x = (np.arange(32)+0.5)*L/32
    t = np.full_like(x, T)

    def neural(case):
        return tuple(y.numpy()[0] for y in predict(case.sensors()[None, :], x, t)[:2])

    methods = {"mionet": neural, "gs_integrated": lambda c: numerical(c, True),
               "gs_original": lambda c: numerical(c, False)}
    default = Case((1,), np.ones((1, 2)), np.ones((1, 2)))
    for fn in methods.values():
        fn(default)
    rng = np.random.default_rng(83537)
    result = {"seed": 83537, "cases_per_family": count,
              "gpu": [tf.config.experimental.get_device_details(d).get("device_name")
                      for d in tf.config.list_physical_devices("GPU")], "families": {}}
    families = ("default", *FAMILIES) + (TEST if expanded else ())
    for family in families:
        cases = [default] if family == "default" else [draw(rng, family) for _ in range(count)]
        scores = {}
        for name, fn in methods.items():
            errors, seconds, iterations = [], [], []
            for case in cases:
                repeats = (30 if name == "mionet" else 3) if family == "default" else 1
                for _ in range(repeats):
                    start = perf_counter()
                    fields = fn(case)
                    seconds.append(perf_counter()-start)
                if name != "mionet":
                    iterations.append(fields[2])
                truth = case.fields(x, T)
                errors.append(metrics(fields, truth))
            stats = {"errors_pct": errors, "seconds": seconds, "iterations": iterations,
                     "median_ms": float(np.median(seconds)*1000)}
            for key in ("u", "p"):
                values = [row[key] for row in errors]
                stats[key+"_median_pct"] = float(np.median(values))
                stats[key+"_max_pct"] = float(max(values))
            scores[name] = stats
            print(family, name, stats["u_median_pct"], stats["p_median_pct"], flush=True)
        result["families"][family] = scores
        (folder / "realistic.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv)>2 else 16)
