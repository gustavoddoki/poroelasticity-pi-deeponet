"""Physics-only PI-MIONet: adaptive Adam followed by fixed-objective L-BFGS."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize

from poroelasticity.analytical import initial_conditions, source_terms
from poroelasticity.neural.constrained import (
    CFG, D, L, STRESS, T, create_constrained, differential_rows,
)
from poroelasticity.neural.sampling import random_manufactured_parameters


def dataset(seed, count, points):
    rng = np.random.default_rng(seed)
    x, t = rng.random((2, points))
    mat = differential_rows(x, t)
    sx = np.linspace(0, L, 11)
    st = np.linspace(0, T, 11)[:, None]
    rows, rhs = [], []
    for _ in range(count):
        params = random_manufactured_parameters(rng)
        a, b = initial_conditions(CFG, sx, params)
        f, g = source_terms(CFG, sx, st, params)
        rows.append(np.r_[a, b/STRESS, f.ravel()*L/STRESS, g.ravel()*L*T])
        u0, p0 = initial_conditions(CFG, x*L, params)
        fu, fp = source_terms(CFG, x*L, t*T, params)
        rhs.append([fu*L/STRESS, fp*L*T, np.zeros_like(x), u0, p0/STRESS])
    return np.array(rows), mat, np.array(rhs)


def train(out, steps, refine, gpu, realistic=False, gaussian=False):
    tf.keras.utils.set_random_seed(2026)
    tf.keras.backend.set_floatx("float64")
    out.mkdir(parents=True, exist_ok=False)
    generate = dataset
    width = 8
    if gaussian:
        from poroelasticity.gaussian import dataset as generate, WIDTH, TRAIN, MODES
        width = WIDTH
        realistic = True
    elif realistic:
        from poroelasticity.realistic import dataset as generate
    train_set = generate(2026, 4096, 1024)
    valid_set = generate(1002026, 128, 256)
    rows, mat, _ = train_set
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    keep = s > s[0]*1e-7
    whitening = vt[keep].T * (np.sqrt(len(rows))/s[keep])
    pre = np.linalg.inv(np.linalg.qr(np.vstack(mat), mode="r")) * np.sqrt(mat.shape[1])
    np.savez(out / "transforms.npz", whitening=whitening, pre=pre, width=width)
    model = create_constrained(whitening, width)
    variables = model.trainable_variables
    config = dict(seed=2026, steps=steps, lbfgs_limit=refine, input_rank=int(keep.sum()),
                  dtype="float64", tensorflow=tf.__version__, parameters=model.count_params(),
                  device=variables[0].handle.device, functions=len(rows), points=mat.shape[1])
    if realistic:
        from poroelasticity.realistic import CFG as material, FAMILIES
        config.update(vars(material), train_families=FAMILIES[:3], held_out=FAMILIES[3:],
                      formulation="integrated_mechanics", pressure_scale=1.)
    if gaussian:
        config.update(train_families=TRAIN, spatial_modes=MODES, spatial_width=width,
                      batch_size=64, lbfgs_functions=len(rows),
                      held_out=["oscillatory", "rough_grf", "unseen_11"])
    if gpu and "GPU" not in config["device"]:
        raise RuntimeError(config)
    print(config, flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    def pack(data):
        x, matrix, y = data
        return tf.constant(x), tf.constant(matrix @ pre), tf.constant(y)

    inputs, design, targets = pack(train_set)
    valid = pack(valid_set)
    weights = tf.Variable(tf.ones(5, D), trainable=False)
    hard = tf.Variable(tf.range(128), trainable=False)
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(
        0.001, steps, alpha=0.0001), global_clipnorm=2.)
    opt.build(variables)

    def errors(x, matrix, y):
        prediction = model(x) @ tf.transpose(tf.reshape(matrix, (-1, pre.shape[0])))
        return tf.reshape(prediction, tf.shape(y)) - y

    @tf.function
    def update():
        for _ in tf.range(100):
            idx = tf.random.uniform([64 if gaussian else 16], maxval=len(rows), dtype=tf.int32)
            uniform = tf.random.uniform([24], maxval=1024, dtype=tf.int32)
            adaptive = tf.gather(hard, tf.random.uniform([8], maxval=128, dtype=tf.int32))
            loc = tf.concat([uniform, adaptive], 0)
            with tf.GradientTape() as tape:
                residual = errors(tf.gather(inputs, idx), tf.gather(design, loc, axis=1),
                                  tf.gather(tf.gather(targets, idx), loc, axis=2))
                loss = tf.reduce_sum(weights * tf.reduce_mean(residual**2, axis=[0, 2]))
            opt.apply_gradients(zip(tape.gradient(loss, variables), variables))

    @tf.function
    def adapt():
        idx = tf.random.uniform([64], maxval=len(rows), dtype=tf.int32)
        with tf.GradientTape(persistent=True) as tape:
            residual = errors(tf.gather(inputs, idx), design, tf.gather(targets, idx))
            parts = tf.unstack(tf.reduce_mean(residual**2, axis=[0, 2]))
        norms = tf.stack([tf.linalg.global_norm(tape.gradient(part, variables)) for part in parts])
        inv = 1/(norms + 1e-12)
        weights.assign(0.9*weights + 0.1*tf.clip_by_value(inv/tf.reduce_mean(inv), 0.25, 4.))
        scores = tf.reduce_mean(residual**2, axis=0)
        hard.assign(tf.math.top_k(tf.reduce_sum(weights[:, None]*scores, axis=0), 128).indices)

    @tf.function
    def validate():
        return tf.reduce_mean(errors(*valid)**2)

    best = np.inf
    with (out / "history.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["phase", "step", "validation_mse", "mechanics", "mass", "darcy", "u0", "p0"])

        def record(phase, step):
            nonlocal best
            value = float(validate())
            if not np.isfinite(value):
                raise ValueError("Invalid validation loss")
            writer.writerow([phase, step, value, *weights.numpy()])
            if value < best:
                best = value
                model.save_weights(out / "best.weights.h5")
            if step % 5000 == 0 or step == steps:
                print(phase, step, value, flush=True)

        for step in range(100, steps+1, 100):
            update()
            if step % 500 == 0:
                adapt()
            record("adam", step)

        model.load_weights(out / "best.weights.h5")
        weights.assign(tf.ones(5, D))
        sizes = [int(np.prod(v.shape)) for v in variables]
        if gaussian:
            # QR gives A.T @ A = n_points * I. Project only the PDE and IC
            # right-hand sides. The omitted orthogonal loss is constant.
            flat_design = tf.reshape(design, (-1, pre.shape[0]))
            projected = tf.reshape(targets, (len(rows), -1)) @ flat_design / mat.shape[1]

        def assign(flat):
            for v, part in zip(variables, tf.split(flat, sizes)):
                v.assign(tf.reshape(part, v.shape))

        @tf.function
        def objective(flat):
            assign(flat)
            with tf.GradientTape() as tape:
                if gaussian:
                    loss = tf.reduce_mean(tf.reduce_sum((model(inputs)-projected)**2, axis=1))/5
                else:
                    loss = tf.reduce_mean(errors(inputs[:512], design, targets[:512])**2)
            grads = tape.gradient(loss, variables)
            return loss, tf.concat([tf.reshape(g, [-1]) for g in grads], 0)

        def evaluate(flat):
            loss, gradient = objective(tf.constant(flat, D))
            return float(loss), gradient.numpy()

        iteration = 0

        def callback(flat):
            nonlocal iteration
            iteration += 1
            if iteration % 20 == 0:
                assign(tf.constant(flat, D))
                record("lbfgs", iteration)

        start = np.concatenate([v.numpy().ravel() for v in variables])
        result = minimize(evaluate, start, jac=True, method="L-BFGS-B", callback=callback,
                          options=dict(maxiter=refine, ftol=1e-16, gtol=1e-12))
        assign(tf.constant(result.x, D))
        record("final_lbfgs", result.nit)
        print(result.message, result.nit, best, flush=True)
        config.update(lbfgs_iterations=int(result.nit), termination=str(result.message))
        (out / "config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--refine", type=int, default=1000)
    parser.add_argument("--gaussian", action="store_true")
    parser.add_argument("--realistic", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.steps < 100 or args.steps % 100 or args.refine < 1:
        parser.error("Use a positive multiple of 100 steps and a positive refinement limit")
    train(args.output, args.steps, args.refine, args.require_gpu, args.realistic, args.gaussian)
