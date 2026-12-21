"""Fit the hybrid's fallback with leave-one-band-out physical residuals."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize

from train_multiscale import dataset
from poroelasticity.gaussian import MODES, TRAIN
from poroelasticity.neural.hybrid import (
    D, adapter, base_fields, cheb, defects, frozen_multiscale, parents, residual_inputs,
)
from poroelasticity.realistic import CFG


def prepare(net, seed, count, points):
    times = np.linspace(0., 1., points)
    rows, w, forcing = dataset(seed, count, times)
    np.testing.assert_allclose(np.unique(w.numpy())*2/np.pi, MODES)
    t = tf.constant(times, D)
    fields, pt = base_fields(net, rows, w, t)
    with tf.autodiff.ForwardAccumulator(t, tf.ones_like(t)) as tape:
        basis = cheb(t, 7)
    deriv = tape.jvp(basis)
    # Each active band is treated as omitted by the Gaussian operator in turn.
    # The integrated linear PDE separates by band, so the fixed complementary
    # prediction contributes no gradient to this projected objective.
    features = residual_inputs(net, rows, w)
    data = (features, w, rows[:, :2], forcing, fields, pt)
    return data, tf.transpose(basis), tf.transpose(deriv)


def loss(net, data, basis, deriv):
    features, w, initial, forcing, fields, pt = data
    coeff = tf.reshape(net(features), [-1, 3, 8])
    corrected = fields + coeff @ basis
    residual = defects(corrected, pt+coeff[:, 1]@deriv, w, forcing)
    ic = corrected[:, :2, 0]-initial
    return (3*tf.reduce_mean(residual**2)+2*tf.reduce_mean(ic**2))/5


def train(out, steps, refine, require_gpu):
    tf.keras.utils.set_random_seed(2026)
    tf.keras.backend.set_floatx("float64")
    out.mkdir(parents=True, exist_ok=False)
    base = frozen_multiscale(parents()[1])
    net = adapter()
    variables = net.trainable_variables
    info = dict(vars(CFG), model="hybrid", seed=2026, spatial_modes=MODES, families=TRAIN,
                parents=["kaggle-v5", "kaggle-v6"], train_functions=4096, validation_functions=128,
                steps=steps, batch_size=256, tensorflow=tf.__version__,
                device=variables[0].handle.device, trainable_parameters=net.count_params())
    if require_gpu and "GPU" not in info["device"]:
        raise RuntimeError(info)
    print(info, flush=True)
    training, basis, deriv = prepare(base, 2026, 4096, 25)
    valid = prepare(base, 1002026, 128, 37)
    info["active_pairs"] = int(training[0].shape[0])
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(
        .002, steps, alpha=.0001), epsilon=1e-10)
    opt.build(variables)

    @tf.function
    def update():
        for _ in tf.range(100):
            idx = tf.random.uniform([256], maxval=training[0].shape[0], dtype=tf.int32)
            with tf.GradientTape() as tape:
                value = 1e6*loss(net, tuple(tf.gather(v, idx) for v in training), basis, deriv)
            opt.apply_gradients(zip(tape.gradient(value, variables), variables))

    @tf.function
    def validate():
        return loss(net, *valid)

    sizes = [int(np.prod(v.shape)) for v in variables]

    def assign(flat):
        for var, piece in zip(variables, tf.split(flat, sizes)):
            var.assign(tf.reshape(piece, var.shape))

    @tf.function
    def objective(flat):
        assign(flat)
        with tf.GradientTape() as tape:
            value = 1e6*loss(net, training, basis, deriv)
        gradient = tape.gradient(value, variables)
        return value, tf.concat([tf.reshape(g, [-1]) for g in gradient], axis=0)

    def evaluate(flat):
        value, grad = objective(tf.constant(flat, D))
        return float(value), grad.numpy()

    best = np.inf
    with (out / "history.tsv").open("w", newline="") as log:
        writer = csv.writer(log, delimiter="\t", lineterminator="\n")
        writer.writerow(["phase", "step", "validation_physics_mse"])

        def record(phase, step):
            nonlocal best
            score = float(validate())
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation loss")
            writer.writerow([phase, step, score])
            if score < best:
                best = score
                info.update(best_mse=score, best_step=step, best_phase=phase)
                net.save_weights(out / "best.weights.h5")
            if step % 5000 == 0:
                print(phase, step, score, flush=True)

        record("frozen", 0)
        for step in range(100, steps+1, 100):
            update()
            record("adam", step)
        net.load_weights(out / "best.weights.h5")
        iteration = 0

        def callback(x):
            nonlocal iteration
            iteration += 1
            if iteration % 20 == 0:
                assign(tf.constant(x, D))
                record("lbfgs", iteration)

        start = np.concatenate([v.numpy().ravel() for v in variables])
        result = minimize(evaluate, start, jac=True, method="L-BFGS-B", callback=callback,
                          options=dict(maxiter=refine, ftol=1e-16, gtol=1e-13))
        assign(tf.constant(result.x, D))
        record("final_lbfgs", int(result.nit))
        info.update(lbfgs_iterations=int(result.nit), termination=str(result.message))
    print(info, flush=True)
    (out / "config.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--refine", type=int, default=1000)
    ap.add_argument("--require-gpu", action="store_true")
    args = ap.parse_args()
    if args.steps < 100 or args.steps % 100 or args.refine < 1:
        ap.error("steps must be a positive multiple of 100 and refine must be positive")
    train(args.output, args.steps, args.refine, args.require_gpu)
