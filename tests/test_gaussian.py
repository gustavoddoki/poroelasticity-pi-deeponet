import numpy as np
import pytest

from poroelasticity.gaussian import MODES, TRAIN, draw, gaussian
from poroelasticity.realistic import E, K, L, T


def test_gaussian_covariance():
    rng = np.random.default_rng(937)
    x = np.array([.08, .28, .42])
    fields = np.array([gaussian(rng, 2.).fields(x, .5)[1] for _ in range(2500)])
    modes = np.array(MODES)
    basis = np.sin(np.outer(x, modes*np.pi/(2*L)))/(1+(modes/2)**2)
    time_variance = np.sum((1+np.arange(0., 8., 2))**-3)
    expected = time_variance*basis@basis.T
    np.testing.assert_allclose(fields.mean(axis=0), 0., atol=.05)
    np.testing.assert_allclose(np.cov(fields.T), expected, atol=.06)


def test_gaussian_forcing_residual_and_split():
    rng = np.random.default_rng(17)
    for family in (*TRAIN, "rough_grf", "unseen_11"):
        case = draw(rng, family)
        assert (11 in case.frequencies) == (family == "unseen_11")
        x = np.linspace(0, L, 32)
        t = np.linspace(0, T, 32)
        _, _, h = case.sources(x, t)
        dt = 1e-6
        pt = (case.fields(x, t+dt)[1]-case.fields(x, t-dt)[1])/(2*dt)
        dx = 1e-5
        pxx = (case.fields(x+dx, t)[1] - 2*case.fields(x, t)[1] + case.fields(x-dx, t)[1])/dx**2
        np.testing.assert_allclose(h, pt/E-K*pxx, atol=1e-9)


def test_qr_projection_preserves_loss_differences():
    tf = pytest.importorskip("tensorflow")
    from poroelasticity.gaussian import dataset
    _, mat, rhs = dataset(7, 6, 512)
    design = np.vstack(mat)
    pre = np.linalg.inv(np.linalg.qr(design, mode="r")) * np.sqrt(mat.shape[1])
    a = design @ pre
    y = rhs.reshape(len(rhs), -1)
    proj = y @ a / mat.shape[1]
    rng = np.random.default_rng(25)
    offsets = []
    for _ in range(2):
        coefs = rng.normal(size=proj.shape)
        full = np.mean((coefs @ a.T-y)**2)
        reduced = np.mean(np.sum((coefs-proj)**2, axis=1))/5
        offsets.append(full-reduced)
    np.testing.assert_allclose(*offsets, atol=1e-6)


def test_stored_gaussian_checkpoint_replays_cases():
    pytest.importorskip("tensorflow")
    import json
    from pathlib import Path
    from poroelasticity.gaussian import TEST
    from poroelasticity.realistic import FAMILIES
    from poroelasticity.neural.constrained import predictor

    root = Path(__file__).resolve().parents[1] / "results/kaggle-v5"
    data = json.loads((root / "realistic.json").read_text())
    rng = np.random.default_rng(data["seed"])
    x = (np.arange(32)+.5)*L/32
    predict = predictor(root, realistic=True)
    for family in (*FAMILIES, *TEST):
        cases = [draw(rng, family) for _ in range(data["cases_per_family"])]
        u, p, _ = predict(np.stack([c.sensors() for c in cases]), x, np.full_like(x, T))
        truth = np.stack([c.fields(x, T) for c in cases])
        errors = 100*np.linalg.norm(np.stack([u, p], axis=1)-truth, axis=2)/np.linalg.norm(truth, axis=2)
        saved = data["families"][family]["mionet"]["errors_pct"]
        np.testing.assert_allclose(errors, [[r["u"], r["p"]] for r in saved], atol=1e-6, rtol=1e-5)
