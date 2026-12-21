"""Cross-check the cached physics rows against differentiation of full fields."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from poroelasticity.neural.constrained import (
    BETA, D, create_constrained, differential_rows, features,
)


def test_boundary_conditions_for_arbitrary_coefficients():
    x = tf.constant([0., 1.], D)
    t = tf.constant([0.37, 0.82], D)
    with tf.GradientTape() as tape:
        tape.watch(x)
        u, p, q = features(x, t)
    ux = tape.jacobian(u, x)
    np.testing.assert_allclose(ux[0, :, 0], 0, atol=1e-12)
    for values in (p[0], u[1], q[1]):
        np.testing.assert_allclose(values, 0, atol=1e-12)


def test_differential_rows_match_reverse_mode():
    rng = np.random.default_rng(123)
    x, t = [tf.constant(v, D) for v in rng.random((2, 20))]
    coeff = rng.standard_normal(204)
    with tf.GradientTape(persistent=True) as outer:
        outer.watch([x, t])
        with tf.GradientTape(persistent=True) as inner:
            inner.watch(x)
            u, p, q = [tf.linalg.matvec(v, w) for v, w in zip(features(x, t), np.split(coeff, 3))]
        ux, px, qx = [inner.gradient(v, x) for v in (u, p, q)]
    expected = [-outer.gradient(ux, x) + px, outer.gradient(ux, t) + BETA*qx, q+px]
    actual = differential_rows(x.numpy(), t.numpy()) @ coeff
    np.testing.assert_allclose(actual[:3], expected, atol=1e-10)
    ui, pi, _ = features(x, tf.zeros_like(t))
    np.testing.assert_allclose(actual[3:], [ui.numpy() @ coeff[:68], pi.numpy() @ coeff[68:136]])


def test_branch_product_contributes_to_operator():
    rng = np.random.default_rng(17)
    net = create_constrained(np.zeros((264, 10)))
    proj = net.get_layer("trunk_projection")
    proj.kernel.assign(tf.ones_like(proj.kernel))
    x = tf.constant(rng.normal(size=(3, 264)), D)
    with tf.GradientTape() as tape:
        value = tf.reduce_sum(net(x))
    grads = tape.gradient(value, [net.get_layer(key).kernel for key in ("u0", "p0", "U", "P")])
    assert all(np.linalg.norm(g.numpy()) > 0 for g in grads)


def test_constrained_checkpoint_final_profile():
    from pathlib import Path
    from poroelasticity.analytical import ManufacturedParameters, analytical_solution, initial_conditions, source_terms
    from poroelasticity.neural.constrained import CFG, predictor, sensors

    params = ManufacturedParameters()
    grid = np.linspace(0, CFG.length, 51)
    times = np.linspace(0, CFG.final_time, 101)
    row = sensors(*initial_conditions(CFG, grid, params),
                  *source_terms(CFG, *np.meshgrid(grid, times), params))
    predict = predictor(Path(__file__).resolve().parents[1] / "results/kaggle-v3")
    x = (np.arange(32)+0.5)*CFG.length/32
    t = np.full_like(x, CFG.final_time)
    u, p, _ = predict(row[None, :], x, t)
    for value, exact in zip((u, p), analytical_solution(CFG, x, t, params)):
        assert np.mean(np.abs(value.numpy()[0]/exact-1)) < 2e-5
