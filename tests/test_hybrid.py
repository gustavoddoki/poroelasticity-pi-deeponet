from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from poroelasticity.gaussian import TRAIN, draw
from poroelasticity.neural.constrained import predictor as gaussian
from poroelasticity.neural.hybrid import (
    D, adapter, parents, predictor, split_sensors,
)
from poroelasticity.realistic import Case, L, T


def test_known_bands_stay_intact():
    rng = np.random.default_rng(443)
    rows = np.stack([draw(rng, family).sensors() for family in TRAIN])
    low, _, high, _ = split_sensors(tf.constant(rows, D))
    np.testing.assert_array_equal(low.numpy(), rows)
    assert high.shape == (0, 24)


def test_split_is_additive_and_filters_roundoff():
    low = Case((1, 5), np.ones((2, 2)), np.ones((2, 2)))
    high = Case((11,), np.ones((1, 2)), np.ones((1, 2)))
    a, b = low.sensors(), high.sensors()
    coarse, ids, detail, w = split_sensors(tf.constant(np.stack([a, b, a+b]), D))
    np.testing.assert_allclose(coarse.numpy(), [a, np.zeros_like(b), a], atol=1e-8)
    np.testing.assert_array_equal(ids.numpy(), [1, 2])
    np.testing.assert_allclose(w.numpy(), 11*np.pi/2)
    np.testing.assert_allclose(detail[0], detail[1], atol=1e-10)


def test_zero_residual_no_change():
    net = adapter()
    for variable in net.trainable_variables:
        variable.assign(tf.ones_like(variable))
    np.testing.assert_equal(net(tf.zeros((1, 66), D)).numpy(), np.zeros((1, 24)))


def test_gaussian_and_neutral_fallback():
    net = predictor(Path("."), corrected=False)
    baseline = gaussian(parents()[0], realistic=True)
    cases = [draw(np.random.default_rng(17), f) for f in TRAIN]
    rows = np.stack([c.sensors() for c in cases])
    x = (np.arange(32)+.5)*L/32
    t = np.full_like(x, T)
    for hybrid, old in zip(net(rows, x, t), baseline(rows, x, t)):
        np.testing.assert_allclose(hybrid.numpy(), old.numpy(), atol=1e-10)
    for field in net(np.zeros_like(rows), x, t):
        np.testing.assert_array_equal(field.numpy(), np.zeros((len(rows), 32)))


def test_hybrid_checkpoint_replays_mixed_and_pure_holdout():
    import json
    from poroelasticity.gaussian import TEST
    from poroelasticity.realistic import FAMILIES

    folder = parents()[0].parent / "kaggle-v7"
    config = json.loads((folder / "config.json").read_text())
    assert config["spatial_modes"] == [1, 3, 5, 7, 9]
    report = json.loads((folder / "paired.json").read_text())
    predict = predictor(folder)
    rng = np.random.default_rng(report["seed"])
    x = (np.arange(32)+.5)*L/32
    for family in (*FAMILIES, *TEST, "pure_11"):
        if family == "pure_11":
            rng = np.random.default_rng(report["pure_11_seed"])
            cases = [Case((11,), rng.uniform(.5, 1.5, (1, 2)), rng.uniform(.5, 2., (1, 2)))
                     for _ in range(16)]
        else:
            cases = [draw(rng, family) for _ in range(16)]
        if family in ("unseen_11", "pure_11"):
            fields = predict(np.stack([c.sensors() for c in cases]), x, np.full_like(x, T))
            truth = np.stack([c.fields(x, T) for c in cases])
            err = 100*np.linalg.norm(np.stack(fields[:2], axis=1)-truth, axis=2)/np.linalg.norm(truth, axis=2)
            np.testing.assert_allclose(err, report["cases"][family]["hybrid"], atol=1e-6)
