"""Scale-shared PI-MIONet with input-selected boundary-compatible Fourier features."""
import numpy as np
import tensorflow as tf

from poroelasticity.realistic import K, L, T

D = tf.float64
THRESHOLD = 1.e-8


def projections(modes):
    """Weighted cosine and sine transforms on the existing 11 spatial sensors."""
    m = np.asarray(modes)
    if not np.all((m > 0) & (m < 20) & (m % 2 == 1)):
        raise ValueError("Expected odd indices resolvable by the sensor grid")
    w = m*np.pi/2
    phase = np.outer(np.linspace(0., 1., 11), w)
    weights = np.full((11, 1), .2)
    weights[[0, -1]] *= .5
    return w, weights*np.cos(phase), weights*np.sin(phase)


def unpack(rows, modes):
    """No function parameters or target fields enter the transform."""
    w, c, s = projections(modes)
    u, p, f, h = np.split(rows, [11, 22, 143], axis=1)
    def project(data, basis):
        return np.swapaxes(data.reshape(len(rows), -1, 11) @ basis / w**2, 1, 2)
    return np.concatenate([(u@c)[..., None], (p@s)[..., None],
                           project(f, c), project(h, s)], axis=2)


class Multiscale(tf.keras.Model):
    def __init__(self):
        super().__init__(dtype=D)
        self.encoders = [tf.keras.layers.Dense(24, activation="tanh", dtype=D, name=name)
                         for name in ("u0", "p0", "U", "H")]
        self.project = tf.keras.layers.Dense(36, use_bias=False, dtype=D,
                                             kernel_initializer="zeros")
        self.gain = self.add_weight(name="spectral_gain", shape=(3,), dtype=D, initializer="zeros")
        self.log_freq = self.add_weight(name="log_frequency", shape=(2,), dtype=D,
                                         initializer="zeros")

    def trunk(self, t):
        z = 2*t-1
        terms = [tf.ones_like(t), z]
        for _ in range(2, 8):
            terms.append(2*z*terms[-1]-terms[-2])
        freq = tf.constant([2*np.pi, 4*np.pi], D)*tf.exp(self.log_freq)
        phase = t[:, None]*freq
        return tf.concat([tf.stack(terms, axis=1), tf.sin(phase), tf.cos(phase)], axis=1)

    def call(self, inputs):
        rows, w, t = inputs
        branches = tf.split(rows, [1, 1, 11, 11], axis=-1)
        product = tf.ones_like(rows)
        for layer, branch in zip(self.encoders, branches):
            product = product*layer(branch)
        # Bounded inverse-scale coordinate facilitates extrapolation to finer scales.
        r = (np.pi/(2*w[:, None]))**2
        latent = tf.concat([rows, r*rows, product], axis=-1)
        coeff = tf.reshape(self.project(latent), [-1, 3, 12])
        gain = tf.exp(r*self.gain[None, :])
        return (coeff*gain[:, :, None]) @ tf.transpose(self.trunk(t))


def predictor(folder):
    model = Multiscale()
    model((tf.zeros((1, 24), D), tf.ones(1, D), tf.zeros(1, D)))
    model.load_weights(folder / "best.weights.h5")
    # Boundary-compatible grid, independent of the test family or supplied indices.
    modes = np.arange(1, 2*(11-1), 2)
    w, c, s = (tf.constant(v, D) for v in projections(modes))

    @tf.function
    def predict(rows, x, t):
        u, p, f, h = tf.split(rows, [11, 11, 121, 121], axis=1)
        def project(data, basis):
            return tf.transpose(tf.reshape(data, [-1, 11, 11]) @ basis / w**2, [0, 2, 1])
        features = tf.concat([(u@c)[:, :, None], (p@s)[:, :, None],
                              project(f, c), project(h, s)], axis=2)
        energy = tf.norm(features, axis=-1)
        active = energy > THRESHOLD*tf.reduce_max(energy, axis=1, keepdims=True)
        indices = tf.where(active)
        omega = tf.gather(w, indices[:, 1])
        amps = model((tf.gather_nd(features, indices), omega, t/T))
        phase = omega[:, None]*(x[None, :]/L)
        spatial = (tf.cos(phase), tf.sin(phase), -K/L*omega[:, None]*tf.cos(phase))
        return tuple(tf.math.unsorted_segment_sum(amps[:, j]*basis, indices[:, 0],
                                                  tf.shape(rows)[0])
                     for j, basis in enumerate(spatial))
    return predict
