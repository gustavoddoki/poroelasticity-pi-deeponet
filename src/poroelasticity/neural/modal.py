"""Physics-informed branch network with a fixed, single-mode spectral trunk."""
import numpy as np
import tensorflow as tf
from numpy.polynomial.legendre import Legendre

from poroelasticity.analytical import BiotConfig, initial_conditions, source_terms
from poroelasticity.neural.sampling import random_manufactured_parameters

CFG = BiotConfig()
W = np.pi / (2 * CFG.length)
TIMES = np.linspace(0, CFG.final_time, 101)
DEGREE = 8


def basis(t):
    """Temporal trial functions vanish at zero so both initial values are exact."""
    polys = [Legendre.basis(i, domain=[0, CFG.final_time]) for i in range(1, DEGREE + 1)]
    return (np.stack([p(t) - p(0) for p in polys], axis=-1),
            np.stack([p.deriv()(t) for p in polys], axis=-1))


def physics_matrix():
    # u=a(t) cos(wx), p=b(t) sin(wx), q=-K w b(t) cos(wx).
    # Stack mechanics and mass balance, with a common scale for both.
    h, dh = basis(TIMES)
    return np.block([[CFG.elastic_modulus * W**2 * h, W * h],
                     [-W * dh, CFG.hydraulic_conductivity * W**2 * h]]) / W**2


def sample_inputs(count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        params = random_manufactured_parameters(rng)
        u0, p0 = initial_conditions(CFG, np.array([0., CFG.length]), params)
        f, g = source_terms(CFG, np.array([[0.], [CFG.length]]), TIMES, params)
        rows.append(np.r_[u0[0], p0[-1], f[0], g[-1]])
    return np.array(rows)


def transforms(rows):
    # Remove redundant sensor directions using only the training inputs.
    _, s, vt = np.linalg.svd(rows, full_matrices=False)
    keep = s > s[0] * 1e-6
    whitening = vt[keep].T * (np.sqrt(len(rows)) / s[keep])
    # Condition the temporal basis without fitting any solution coefficients.
    r = np.linalg.qr(physics_matrix(), mode="r")
    return whitening, np.linalg.inv(r)


def branch(rank):
    # Linear layers preserve superposition for the linear Biot system.
    return tf.keras.Sequential([
        tf.keras.Input((rank,)),
        tf.keras.layers.Dense(32, use_bias=False),
        tf.keras.layers.Dense(2 * DEGREE, use_bias=False),
    ])


def predictor(folder):
    with np.load(folder / "transforms.npz") as data:
        whitening, transform = data["whitening"], data["transform"]
    net = branch(whitening.shape[1])
    net.load_weights(folder / "best.weights.h5")

    @tf.function
    def predict(rows, x, t):
        features = tf.cast(tf.cast(rows, tf.float64) @ whitening, tf.float32)
        coefs = net(features) @ tf.constant(transform.T, tf.float32)
        z = 2 * t / CFG.final_time - 1
        prev, curr = tf.ones_like(z), z
        terms = []
        for i in range(1, DEGREE + 1):
            terms.append(curr - (-1.)**i)
            prev, curr = curr, ((2*i + 1)*z*curr - i*prev) / (i + 1)
        h = tf.stack(terms, axis=-1)
        a = tf.cast(rows[:, :1], tf.float32) + tf.reduce_sum(coefs[:, None, :DEGREE] * h, -1)
        b = tf.cast(rows[:, 1:2], tf.float32) + tf.reduce_sum(coefs[:, None, DEGREE:] * h, -1)
        return (a * tf.cos(W*x), b * tf.sin(W*x),
                -CFG.hydraulic_conductivity * W * b * tf.cos(W*x))

    return predict
