"""Finite Gaussian fields with prescribed covariance in space and time."""
import numpy as np

from poroelasticity.realistic import Case, E, K, L, T, sample

MODES = (1, 3, 5, 7, 9)
WIDTH = 20
TRAIN = ("decay", "mixture", "polynomial", "broad_decay", "smooth_grf", "medium_grf")
TEST = ("smooth_grf", "rough_grf", "broad_decay", "unseen_11")


def gaussian(rng, scale):
    # Independent Gaussian coefficients for each field, spatial and time index.
    # At fixed time the covariance is the sum of weighted basis outer products.
    spatial = 1/(1+(np.asarray(MODES)/scale)**2)
    temporal = (1+np.arange(8))**-1.5
    coefficients = rng.standard_normal((len(MODES), 2, 8))
    coefficients *= spatial[:, None, None]*temporal
    coefficients[:, :, 0] -= 1  # cancel the unit offset in Case.components
    return Case(MODES, np.ones((len(MODES), 2)), coefficients, polynomial=True)


def draw(rng, family):
    scales = {"smooth_grf": 1., "medium_grf": 2., "rough_grf": 5.}
    if family in scales:
        return gaussian(rng, scales[family])
    if family in ("broad_decay", "unseen_11"):
        modes = MODES if family == "broad_decay" else (1, 11)
        amp = rng.uniform(.5, 1.5, (len(modes), 2))
        amp[1:] *= rng.uniform(-.35, .35, amp[1:].shape)
        return Case(modes, amp, rng.uniform(.5, 2., amp.shape))
    return sample(rng, family)


def dataset(seed, count, points):
    from poroelasticity.neural.constrained import differential_rows

    rng = np.random.default_rng(seed)
    # Include near-boundary points to resolve high spatial derivatives.
    x, t = rng.random((2, points))
    x[::2] = .5*(1-np.cos(np.pi*x[::2]))
    mat = differential_rows(x, t, realistic=True, width=WIDTH)
    rows, rhs = [], []
    for i in range(count):
        case = draw(rng, TRAIN[i % len(TRAIN)])
        rows.append(case.sensors())
        u0, p0 = case.fields(x*L, 0.)
        f, _, h = case.sources(x*L, t*T)
        rhs.append([f*L**2/E, h*L**2/K, np.zeros_like(x), u0, p0])
    return np.array(rows), mat, np.array(rhs)
