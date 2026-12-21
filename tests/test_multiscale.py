import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from poroelasticity.gaussian import MODES, TRAIN, draw
from poroelasticity.neural.multiscale import D, THRESHOLD, Multiscale, projections, unpack
from poroelasticity.realistic import Case


def test_train_and_validation_exclude_holdout():
    from experiments.train_multiscale import dataset

    assert tuple(MODES) == (1, 3, 5, 7, 9)
    for seed in (2026, 1002026):
        _, w, _ = dataset(seed, 24, np.linspace(0., 1., 25))
        np.testing.assert_allclose(np.unique(w.numpy())*2/np.pi, MODES)
        rng = np.random.default_rng(seed)
        for family in TRAIN:
            case = draw(rng, family)
            amp = unpack(case.sensors()[None, :], (11,))
            assert np.linalg.norm(amp) < THRESHOLD


def test_sensor_projection_and_holdout_detection():
    modes = np.arange(1, 20, 2)
    w, c, s = projections(modes)
    phase = np.outer(np.linspace(0, 1, 11), w)
    np.testing.assert_allclose(np.cos(phase).T @ c, np.eye(10), atol=1e-13)
    np.testing.assert_allclose(np.sin(phase).T @ s, np.eye(10), atol=1e-13)
    case = Case((1, 11), np.ones((2, 2)), np.ones((2, 2)))
    energy = np.linalg.norm(unpack(case.sensors()[None, :], modes)[0], axis=-1)
    assert modes[energy > THRESHOLD*energy.max()].tolist() == [1, 11]


def test_fourier_parameters_receive_physics_gradients():
    from experiments.train_multiscale import dataset, residuals

    t = tf.linspace(tf.constant(0., D), tf.constant(1., D), 25)
    batch = dataset(123, 6, t.numpy())
    model = Multiscale()
    model((batch[0], batch[1], t))
    model.project.kernel.assign(tf.random.stateless_normal(model.project.kernel.shape, [1, 2], dtype=D))
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(residuals(model, batch, t))
    for gradient in tape.gradient(loss, [model.gain, model.log_freq]):
        assert np.all(np.isfinite(gradient.numpy()))
        assert np.linalg.norm(gradient.numpy()) > 0


def test_multiscale_checkpoint_replays_holdout():
    import json
    from pathlib import Path
    from poroelasticity.neural.multiscale import predictor
    from poroelasticity.realistic import L, T

    folder = Path(__file__).resolve().parents[1] / "results/kaggle-v6"
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["spatial_modes"] == list(MODES)
    report = json.loads((folder / "paired.json").read_text())
    rng = np.random.default_rng(report["pure_11_seed"])
    cases = [Case((11,), rng.uniform(.5, 1.5, (1, 2)), rng.uniform(.5, 2., (1, 2))) for _ in range(16)]
    x = (np.arange(32)+.5)*L/32
    rows = np.stack([c.sensors() for c in cases])
    fields = predictor(folder)(rows, x, np.full_like(x, T))
    truth = np.stack([c.fields(x, T) for c in cases])
    errors = 100*np.linalg.norm(np.stack(fields[:2], axis=1)-truth, axis=2)/np.linalg.norm(truth, axis=2)
    np.testing.assert_allclose(errors, report["cases"]["pure_11"]["multiscale"], atol=1e-6)
