"""Boundary-constrained PI-MIONet for the default Biot benchmark."""
import numpy as np
import tensorflow as tf

from poroelasticity.analytical import BiotConfig

CFG = BiotConfig()
L, T = CFG.length, CFG.final_time
E, K = CFG.elastic_modulus, CFG.hydraulic_conductivity
# Reference displacement 1, stress E/L, Darcy flux K*stress/L.
STRESS = E / L
FLUX = K * STRESS / L
BETA = FLUX * T
D = tf.float64


def sensors(u0, p0, f, g):
    """Subsample the same 51 x 101 input grid on four branches."""
    return np.concatenate([u0[..., ::5], p0[..., ::5] / STRESS,
                           (f[..., ::10, ::5] * L / STRESS).reshape(*f.shape[:-2], 121),
                           (g[..., ::10, ::5] * L * T).reshape(*g.shape[:-2], 121)], axis=-1)


def cheb(x, degree):
    values = [tf.ones_like(x), 2*x-1]
    for _ in range(2, degree+1):
        values.append(2*(2*x-1)*values[-1]-values[-2])
    return tf.stack(values, axis=-1)


def features(x, t, width=8):
    # No prescribed solution mode. All frequencies are in normalized coordinates.
    time = cheb(t, 7)
    space = cheb(x, width-1)
    frequency = 2 if width == 8 else 8
    fourier = tf.stack([tf.cos(frequency*np.pi*x), tf.cos((frequency+2)*np.pi*x),
                        tf.sin(2*np.pi*t), tf.cos(2*np.pi*t)], axis=1)

    def expand(s, envelope):
        prod = tf.reshape(s[:, :, None]*time[:, None, :], (-1, width*8))
        return tf.concat([prod, fourier], axis=1)*envelope[:, None]

    # x squared makes the left displacement derivative vanish even for arbitrary weights.
    us = tf.concat([space[:, :1], x[:, None]**2 * space[:, :-1]], axis=1)
    return expand(us, 1-x*x), expand(space, x), expand(space, 1-x)


def differential_rows(x, t, realistic=False, width=8):
    """Differentiate the trunk once per collocation pool. Dense maps commute with AD."""
    x, t = tf.constant(x, D), tf.constant(t, D)
    with tf.autodiff.ForwardAccumulator(x, tf.ones_like(x)) as xx:
        with tf.autodiff.ForwardAccumulator(t, tf.ones_like(t)) as xt:
            with tf.autodiff.ForwardAccumulator(x, tf.ones_like(x)) as dx:
                u, p, q = features(x, t, width)
            ux, px, qx = dx.jvp((u, p, q))
        uxt, pt = xt.jvp((ux, p))
    uxx = xx.jvp(ux)
    zero = tf.zeros_like(u)
    ui, pi, _ = features(x, tf.zeros_like(t), width)
    mechanics, mass = (-uxx, px, zero), (uxt, zero, BETA*qx)
    if realistic:
        from poroelasticity.realistic import COUPLING, STORAGE
        mechanics = (-uxx, COUPLING*px, zero)
        mass = (zero, STORAGE*pt, qx)
    return np.stack([tf.concat(parts, 1).numpy() for parts in [
        mechanics, mass, (zero, px, q),
        (ui, zero, zero), (zero, pi, zero)]])


def create_constrained(whitening, width=8):
    """Four branch encoders and product fusion with a linear superposition skip."""
    inputs = tf.keras.Input((264,), dtype=D)
    branches = tf.keras.ops.split(inputs, [11, 22, 143], axis=1)
    encoded = [tf.keras.layers.Dense(32, activation="tanh", dtype=D, name=name)(v)
               for name, v in zip(("u0", "p0", "U", "P"), branches)]
    product = tf.keras.layers.Multiply(dtype=D)(encoded)
    linear = tf.keras.layers.Dense(whitening.shape[1], use_bias=False, trainable=False,
                                   kernel_initializer=tf.keras.initializers.Constant(whitening),
                                   dtype=D)(inputs)
    fused = tf.keras.layers.Concatenate(dtype=D)([linear, product])
    # Transposed final linear trunk map: (branch @ W) dot features = branch dot (W @ features).
    coeff = tf.keras.layers.Dense(3*(width*8+4), use_bias=False, dtype=D, kernel_initializer="zeros", name="trunk_projection")(fused)
    return tf.keras.Model(inputs, coeff)


def predictor(folder, realistic=False):
    scales = (1., STRESS, FLUX)
    if realistic:
        from poroelasticity.realistic import K as permeability
        scales = (1., 1., permeability/L)
    with np.load(folder / "transforms.npz") as data:
        width = int(data["width"]) if "width" in data else 8
        model = create_constrained(data["whitening"], width)
        pre = tf.constant(data["pre"], D)
    model.load_weights(folder / "best.weights.h5")

    @tf.function
    def predict(rows, x, t):
        coeff = tf.split(model(rows) @ tf.transpose(pre), 3, axis=1)
        basis = features(x/L, t/T, width)
        return tuple(scale * (a @ tf.transpose(b)) for a, b, scale in
                     zip(coeff, basis, scales))
    return predict
