import numpy as np
import pytest

from poroelasticity.realistic import CFG, E, FAMILIES, K, L, T, Case, sample
from poroelasticity.analytical import ManufacturedParameters, source_terms


def test_reference_sources_preserve_original_case():
    case = Case((1,), np.ones((1, 2)), np.ones((1, 2)))
    x = np.linspace(0, L, 17)
    t = np.linspace(0, T, 10)[:, None]
    f, g, _ = case.sources(x, t)
    expected = source_terms(CFG, x, t, ManufacturedParameters())
    np.testing.assert_allclose(f, expected[0])
    np.testing.assert_allclose(g, expected[1])


@pytest.mark.parametrize("family", FAMILIES)
def test_sources_and_reformulation(family):
    case = sample(np.random.default_rng(44), family)
    x = np.linspace(0, L, 23)
    t = np.linspace(0, T, 14)[:, None]
    f, g, h = case.sources(x, t)
    # Independent quadrature and complex-step differentiation of the forcing.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    s = x[:, None]*(1+nodes)/2
    ft = case.sources(s, t[:, :, None]+1e-20j)[0].imag/1e-20
    integral = (ft @ weights)*x/2
    np.testing.assert_allclose(h, g + integral/E, atol=1e-12)
    # Check both original PDEs using independent centered differences.
    dx, dt = 1e-4, 1e-5
    u, p = case.fields(x, t)
    up, pp = case.fields(x+dx, t)
    um, pm = case.fields(x-dx, t)
    uxt = (case.fields(x+dx, t+dt)[0] - case.fields(x+dx, t-dt)[0]
           - case.fields(x-dx, t+dt)[0] + case.fields(x-dx, t-dt)[0])/(4*dx*dt)
    np.testing.assert_allclose(f/E, -(up-2*u+um)/dx**2 + (pp-pm)/(2*dx*E), atol=4e-5)
    np.testing.assert_allclose(g, uxt-K*(pp-2*p+pm)/dx**2, atol=8e-5)
    assert case.sensors().shape == (264,)


def test_integrated_gauss_seidel_refines():
    pytest.importorskip("numba")
    from experiments.benchmark_realistic import numerical, metrics
    case = Case((1,), np.ones((1, 2)), np.ones((1, 2)))
    errors = []
    for cells in (8, 16):
        x = (np.arange(cells) + .5)*L/cells
        result = numerical(case, True, cells, 2*cells)
        errors.append(metrics(result, case.fields(x, T)))
    for field in ("u", "p"):
        assert errors[1][field] < errors[0][field]/3


def test_realistic_checkpoint_replays_all_families():
    pytest.importorskip("tensorflow")
    import json
    from pathlib import Path
    from poroelasticity.neural.constrained import predictor

    folder = Path(__file__).resolve().parents[1] / "results/kaggle-v4"
    report = json.loads((folder / "realistic.json").read_text())
    rng = np.random.default_rng(report["seed"])
    predict = predictor(folder, realistic=True)
    x = (np.arange(32)+.5)*L/32
    for family in ("default", *FAMILIES):
        cases = ([Case((1,), np.ones((1, 2)), np.ones((1, 2)))] if family == "default"
                 else [sample(rng, family) for _ in range(report["cases_per_family"])])
        u, p, _ = predict(np.stack([c.sensors() for c in cases]), x, np.full_like(x, T))
        expected = report["families"][family]["mionet"]["errors_pct"]
        for i, (field, values) in enumerate((("u", u), ("p", p))):
            ref = np.stack([c.fields(x, T)[i] for c in cases])
            errors = 100*np.linalg.norm(values.numpy()-ref, axis=1)/np.linalg.norm(ref, axis=1)
            np.testing.assert_allclose(errors, [row[field] for row in expected], atol=1e-6, rtol=1e-5)
