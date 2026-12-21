import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from poroelasticity.neural.modal import (
    CFG, DEGREE, TIMES, W, basis, branch, physics_matrix, predictor, sample_inputs, transforms,
)


def test_modal_reconstruction_matches_residual_basis(tmp_path):
    rows = sample_inputs(64, 315)
    whitening, transform = transforms(rows)
    np.savez(tmp_path / "transforms.npz", whitening=whitening, transform=transform)
    net = branch(whitening.shape[1])
    net.save_weights(tmp_path / "best.weights.h5")
    predict = predictor(tmp_path)
    x = np.full_like(TIMES, CFG.length / 2, dtype=np.float32)
    u, p, q = [v.numpy() for v in predict(rows, x, TIMES.astype(np.float32))]
    # Recover temporal amplitudes from the predicted physical fields.
    a = u / np.cos(W*x)
    b = p / np.sin(W*x)
    np.testing.assert_allclose(a[:, 0], rows[:, 0], atol=1e-6)
    np.testing.assert_allclose(b[:, 0], rows[:, 1], atol=1e-6)
    np.testing.assert_allclose(q, -CFG.hydraulic_conductivity * W*b*np.cos(W*x), atol=2e-5)
    h, _ = basis(TIMES)
    coefficients = np.linalg.lstsq(h, np.vstack((a-rows[:, :1], b-rows[:, 1:2])).T, rcond=None)[0]
    reconstructed = np.hstack(np.split(coefficients.T, 2))
    assert reconstructed.shape == (len(rows), 2*DEGREE)
    actual = reconstructed @ physics_matrix().T
    expected = net(rows @ whitening).numpy() @ (physics_matrix() @ transform).T
    np.testing.assert_allclose(actual, expected, atol=5e-5)


def test_published_modal_checkpoint_pressure():
    from pathlib import Path
    from poroelasticity.analytical import ManufacturedParameters, analytical_solution, initial_conditions, source_terms

    params = ManufacturedParameters()
    u0, p0 = initial_conditions(CFG, np.array([0., CFG.length]), params)
    f, g = source_terms(CFG, np.array([[0.], [CFG.length]]), TIMES, params)
    row = np.r_[u0[0], p0[-1], f[0], g[-1]][None, :]
    predict = predictor(Path(__file__).resolve().parents[1] / "results/kaggle-v2")
    x = (np.arange(32, dtype=np.float32) + 0.5) * CFG.length / 32
    _, p, _ = predict(row, x, np.ones_like(x))
    _, expected = analytical_solution(CFG, x, CFG.final_time, params)
    np.testing.assert_allclose(p.numpy()[0], expected, rtol=1e-4)
