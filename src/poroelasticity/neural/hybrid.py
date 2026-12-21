"""Spectral routing and a physics-residual adapter for two frozen PI-MIONets."""
from pathlib import Path

import numpy as np
import tensorflow as tf

from poroelasticity.gaussian import MODES
from poroelasticity.neural.constrained import cheb, predictor as gaussian_predictor
from poroelasticity.neural.multiscale import D, THRESHOLD, Multiscale, projections
from poroelasticity.realistic import COUPLING, K, L, STORAGE, T


def parents(root=None):
    if root is None:
        root = Path(__file__).resolve().parents[3] / "results"
    return root / "kaggle-v5", root / "kaggle-v6"


def frozen_multiscale(folder):
    net = Multiscale()
    net((tf.zeros((1, 24), D), tf.ones(1, D), tf.zeros(1, D)))
    net.load_weights(folder / "best.weights.h5")
    net.trainable = False
    return net


def adapter():
    # A bias-free residual map gives exactly zero correction for zero defect.
    return tf.keras.Sequential([
        tf.keras.Input((66,), dtype=D),
        tf.keras.layers.Dense(48, use_bias=False, dtype=D),
        tf.keras.layers.Dense(24, use_bias=False, kernel_initializer="zeros", dtype=D),
    ])


def base_fields(net, rows, w, t):
    with tf.autodiff.ForwardAccumulator(t, tf.ones_like(t)) as tape:
        fields = net((rows, w, t))
    return fields, tape.jvp(fields)[:, 1]


def defects(fields, pt, w, sources):
    a, b, z = tf.unstack(fields, axis=1)
    k = w[:, None]
    return tf.stack([a + COUPLING*b/k - sources[:, 0],
                     STORAGE*pt/k**2 + z - sources[:, 1], b-z], axis=1)


def residual_inputs(net, rows, w):
    times = tf.constant(np.linspace(0., 1., 11), D)
    fields, pt = base_fields(net, rows, w, times)
    residual = defects(fields, pt, w, tf.reshape(rows[:, 2:], [-1, 2, 11]))
    flat = tf.reshape(residual, [-1, 33])
    return tf.concat([flat, flat*(np.pi/(2*w[:, None]))**2], 1)


def split_sensors(rows):
    """Route each active input mode once. Avoid sending roundoff to either expert."""
    modes = np.arange(1, 20, 2)
    w, c, s = (tf.constant(v, D) for v in projections(modes))
    u, p, f, h = tf.split(rows, [11, 11, 121, 121], axis=1)

    def project(data, basis):
        return tf.transpose(tf.reshape(data, [-1, 11, 11]) @ basis / w**2, [0, 2, 1])

    features = tf.concat([(u@c)[:, :, None], (p@s)[:, :, None],
                          project(f, c), project(h, s)], axis=2)
    energy = tf.norm(features, axis=-1)
    active = energy > THRESHOLD*tf.reduce_max(energy, axis=1, keepdims=True)
    known = tf.constant(np.isin(modes, MODES))
    indices = tf.where(active & ~known)
    low = tf.where((active & known)[:, :, None], features, tf.zeros_like(features))
    phase = tf.constant(np.outer(modes*np.pi/2, np.linspace(0., 1., 11)), D)
    cos, sin = tf.cos(phase), tf.sin(phase)

    def restore(data, basis):
        return tf.reshape((tf.transpose(data, [0, 2, 1])*w**2) @ basis, [-1, 121])

    filtered = tf.concat([low[:, :, 0]@cos, low[:, :, 1]@sin,
                          restore(low[:, :, 2:13], cos), restore(low[:, :, 13:], sin)], 1)
    # Preserve the original input exactly on in-band cases.
    filtered = tf.where(tf.reduce_any(active & ~known, axis=1, keepdims=True), filtered, rows)
    return filtered, indices[:, 0], tf.gather_nd(features, indices), tf.gather(w, indices[:, 1])


def predictor(folder, root=None, *, corrected=True):
    gdir, mdir = parents(root)
    gaussian = gaussian_predictor(gdir, realistic=True)
    multi = frozen_multiscale(mdir)
    correction = adapter()
    if corrected:
        correction.load_weights(folder / "best.weights.h5")

    @tf.function
    def predict(rows, x, t):
        low, ids, high, w = split_sensors(rows)
        present = tf.reduce_any(low != 0., axis=1, keepdims=True)
        coarse = tuple(tf.where(present, field, tf.zeros_like(field))
                       for field in gaussian(low, x, t))

        def add_high():
            base = multi((high, w, t/T))
            amps = base
            if corrected:
                coeff = tf.reshape(correction(residual_inputs(multi, high, w)), [-1, 3, 8])
                amps = base + coeff @ tf.transpose(cheb(t/T, 7))
            phase = w[:, None]*(x[None, :]/L)
            spatial = (tf.cos(phase), tf.sin(phase), -K/L*w[:, None]*tf.cos(phase))
            return tuple(coarse[j] + tf.math.unsorted_segment_sum(
                amps[:, j]*v, ids, tf.shape(rows)[0]) for j, v in enumerate(spatial))

        return tf.cond(tf.size(ids)>0, add_high, lambda: coarse)
    return predict
