"""Train one PI-MIONet across observed Fourier scales, with physical residuals only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize

from poroelasticity.gaussian import MODES, TRAIN, draw
from poroelasticity.neural.multiscale import D, THRESHOLD, Multiscale, projections, unpack
from poroelasticity.realistic import CFG, COUPLING, STORAGE, E, K, L, T


def dataset(seed, count, times):
    rng = np.random.default_rng(seed)
    w, c, s = projections(MODES)
    x = np.linspace(0, L, 11)
    rows, forces = [], []
    for i in range(count):
        case = draw(rng, TRAIN[i % len(TRAIN)])
        if not set(case.frequencies).issubset(MODES):
            raise ValueError("Unexpected scale in fitting data")
        rows.append(case.sensors())
        f, _, h = case.sources(x, T*times[:, None])
        forces.append(np.stack([(f@c).T*(L**2/E), (h@s).T*(L**2/K)], axis=1)/w[:, None, None]**2)
    inputs = unpack(np.stack(rows), MODES)
    energy = np.linalg.norm(inputs, axis=-1)
    active = energy > THRESHOLD*energy.max(axis=1, keepdims=True)
    return tuple(tf.constant(v, D) for v in (
        inputs[active], np.broadcast_to(w, active.shape)[active], np.stack(forces)[active]))


def residuals(model, batch, times):
    rows, w, forcing = batch
    with tf.autodiff.ForwardAccumulator(times, tf.ones_like(times)) as tape:
        fields = model((rows, w, times))
    u, p, z = tf.unstack(fields, axis=1)
    pt = tape.jvp(fields)[:, 1]
    k = w[:, None]
    # z = -q_hat/k in dimensionless coordinates. Spatial derivatives are exact.
    return tf.stack([tf.reduce_mean((u + COUPLING*p/k - forcing[:, 0])**2),
                     tf.reduce_mean((STORAGE*pt/k**2 + z - forcing[:, 1])**2),
                     tf.reduce_mean((p-z)**2),
                     tf.reduce_mean((u[:, 0]-rows[:, 0])**2),
                     tf.reduce_mean((p[:, 0]-rows[:, 1])**2)])


def train(out, steps, refine, require_gpu):
    tf.keras.utils.set_random_seed(2026)
    tf.keras.backend.set_floatx("float64")
    out.mkdir(parents=True, exist_ok=False)
    train_t = np.linspace(0., 1., 25)
    valid_t = np.linspace(0., 1., 37)
    training = dataset(2026, 4096, train_t)
    valid = dataset(1002026, 128, valid_t)
    times = tf.constant(train_t, D)
    model = Multiscale()
    model((training[0][:1], training[1][:1], times))
    variables = model.trainable_variables
    info = dict(vars(CFG), seed=2026, spatial_modes=MODES, families=TRAIN, model="multiscale",
                tensorflow=tf.__version__, device=variables[0].handle.device,
                train_functions=4096, validation_functions=128, train_scales=int(training[0].shape[0]),
                parameters=model.count_params(), steps=steps, batch_size=128, threshold=THRESHOLD)
    if require_gpu and "GPU" not in info["device"]:
        raise RuntimeError(info)
    print(info, flush=True)
    opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(.002, steps, alpha=1e-5))
    opt.build(variables)

    @tf.function
    def update():
        for _ in tf.range(100):
            index = tf.random.uniform([128], maxval=training[0].shape[0], dtype=tf.int32)
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean(residuals(model, tuple(tf.gather(v, index) for v in training), times))
            opt.apply_gradients(zip(tape.gradient(loss, variables), variables))

    @tf.function
    def validate():
        return residuals(model, valid, tf.constant(valid_t, D))

    best = np.inf
    with (out / "history.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["phase", "step", "mse", "mechanics", "mass", "darcy", "u0", "p0"])

        def record(phase, step):
            nonlocal best
            parts = validate().numpy()
            value = float(parts.mean())
            if not np.isfinite(value):
                raise ArithmeticError("Invalid physics loss")
            writer.writerow([phase, step, value, *parts])
            if value < best:
                best = value
                info.update(best_phase=phase, best_step=step, best_mse=value)
                model.save_weights(out / "best.weights.h5")
            if step % 5000 == 0 or step == steps:
                print(phase, step, value, flush=True)

        for i in range(100, steps+1, 100):
            update()
            record("adam", i)
        model.load_weights(out / "best.weights.h5")
        sizes = [int(np.prod(v.shape)) for v in variables]

        def assign(flat):
            for v, part in zip(variables, tf.split(flat, sizes)):
                v.assign(tf.reshape(part, v.shape))

        @tf.function
        def objective(flat):
            assign(flat)
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean(residuals(model, training, times))
            grad = tf.concat([tf.reshape(g, [-1]) for g in tape.gradient(loss, variables)], 0)
            return loss, grad

        def evaluate(flat):
            loss, grad = objective(tf.constant(flat, D))
            return float(loss), grad.numpy()

        iteration = 0

        def callback(flat):
            nonlocal iteration
            iteration += 1
            if iteration % 20 == 0:
                assign(tf.constant(flat, D))
                record("lbfgs", iteration)

        result = minimize(evaluate, np.concatenate([v.numpy().ravel() for v in variables]),
                          jac=True, method="L-BFGS-B", callback=callback,
                          options=dict(maxiter=refine, ftol=1e-18, gtol=1e-13))
        assign(tf.constant(result.x, D))
        record("final_lbfgs", int(result.nit))
    model.load_weights(out / "best.weights.h5")
    info.update(lbfgs_iterations=int(result.nit), termination=str(result.message),
                gain=model.gain.numpy().tolist(),
                temporal_frequencies=(np.array([1., 2.])*np.exp(model.log_freq.numpy())).tolist())
    print(info, flush=True)
    (out / "config.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--refine", type=int, default=1000)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.steps < 100 or args.steps % 100 or args.refine < 1:
        parser.error("steps must be a positive multiple of 100 and refine must be positive")
    train(args.output, args.steps, args.refine, args.require_gpu)
