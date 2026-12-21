"""Train on modal PDE residuals only. One epoch here is one mini-batch update."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from poroelasticity.neural.modal import (
    CFG, TIMES, W, branch, physics_matrix, sample_inputs, transforms,
)


def prepare(rows, whitening):
    f, g = np.split(rows[:, 2:], 2, axis=1)
    u0, p0 = rows[:, :1], rows[:, 1:2]
    rhs = np.hstack((f - CFG.elastic_modulus*W**2*u0 - W*p0,
                     g - CFG.hydraulic_conductivity*W**2*p0)) / W**2
    return tuple(tf.constant(x, tf.float32) for x in (rows @ whitening, rhs))


def train(folder, epochs, require_gpu):
    devices = tf.config.list_physical_devices("GPU")
    if require_gpu and not devices:
        raise RuntimeError("GPU required")
    tf.keras.utils.set_random_seed(2026)
    folder.mkdir(parents=True, exist_ok=False)
    rows = sample_inputs(8192, 2026)
    whitening, transform = transforms(rows)
    np.savez(folder / "transforms.npz", whitening=whitening, transform=transform)
    inputs, targets = prepare(rows, whitening)
    valid_x, valid_y = prepare(sample_inputs(512, 2027), whitening)
    net = branch(whitening.shape[1])
    matrix = tf.constant((physics_matrix() @ transform).T, tf.float32)
    opt = tf.keras.optimizers.SGD(tf.keras.optimizers.schedules.CosineDecay(
        0.02, epochs, alpha=0.001))
    config = dict(seed=2026, epochs=epochs, batch_size=16, functions=len(rows),
                  time_points=len(TIMES), rank=whitening.shape[1], tensorflow=tf.__version__,
                  devices=[tf.config.experimental.get_device_details(d).get("device_name")
                           for d in devices], variable_device=net.weights[0].handle.device)
    if require_gpu and "GPU" not in config["variable_device"]:
        raise RuntimeError(config)
    print(config, flush=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))

    @tf.function
    def update():
        for _ in tf.range(100):
            idx = tf.random.uniform([16], maxval=len(rows), dtype=tf.int32)
            with tf.GradientTape() as tape:
                residual = net(tf.gather(inputs, idx)) @ matrix - tf.gather(targets, idx)
                loss = tf.reduce_mean(tf.reduce_sum(tf.square(residual), axis=1))
            gradients = tape.gradient(loss, net.trainable_variables)
            opt.apply_gradients(zip(gradients, net.trainable_variables))
        return tf.reduce_mean(tf.square(net(valid_x) @ matrix - valid_y))

    best = np.inf
    with (folder / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "validation_residual_mse"])
        for step in range(100, epochs + 1, 100):
            value = float(update())
            if not np.isfinite(value):
                raise ValueError("Nonfinite validation loss")
            writer.writerow([step, value])
            if value < best:
                best = value
                net.save_weights(folder / "best.weights.h5")
            if step % 5000 == 0 or step == epochs:
                print(step, value, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=100000)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.epochs < 100 or args.epochs % 100:
        parser.error("epochs must be a positive multiple of 100")
    train(args.folder, args.epochs, args.require_gpu)
