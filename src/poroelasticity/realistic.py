"""Smooth manufactured forcing families for the stiff Biot experiment."""
from dataclasses import dataclass

import numpy as np

from poroelasticity.analytical import BiotConfig

CFG = BiotConfig(elastic_modulus=1e8, hydraulic_conductivity=1e-5)
E, K, L, T = CFG.elastic_modulus, CFG.hydraulic_conductivity, CFG.length, CFG.final_time
COUPLING = L/E
STORAGE = L**2/(E*K*T)
FAMILIES = ("decay", "mixture", "polynomial", "oscillatory", "higher_mode")


@dataclass(frozen=True)
class Case:
    frequencies: tuple
    amplitudes: np.ndarray
    rates: np.ndarray
    oscillatory: bool = False
    polynomial: bool = False

    def components(self, x, t):
        for j, mode in enumerate(self.frequencies):
            w = mode*np.pi/(2*L)
            rates = None if self.polynomial else self.rates[j].reshape(2, *([1]*np.ndim(t)))
            amp = self.amplitudes[j].reshape(2, *([1]*np.ndim(t)))
            if self.polynomial:
                from numpy.polynomial.chebyshev import chebval, chebder
                coeff = self.rates[j].T
                values = amp*(1 + chebval(2*t/T-1, coeff))
                derivatives = (2/T)*amp*chebval(2*t/T-1, chebder(coeff))
            elif self.oscillatory:
                z = rates*t
                values = amp*(1 + 0.4*np.sin(z))
                derivatives = 0.4*amp*rates*np.cos(z)
            else:
                values = amp*np.exp(-rates*t)
                derivatives = -rates*values
            yield w, np.cos(w*x), np.sin(w*x), *values, *derivatives

    def fields(self, x, t):
        # Used at t=0 for the prescribed ICs and after training for scoring.
        u = p = 0.
        for _, c, s, a, b, _, _ in self.components(x, t):
            u = u + a*c
            p = p + b*s
        return u, p

    def sources(self, x, t):
        # H = P + integral_0^x U_t(s,t) ds / E. Integrate the supplied
        # cosine forcing analytically, retaining both terms in float64.
        f = g = integral = 0.
        for w, c, s, a, b, da, db in self.components(x, t):
            f = f + (E*w*w*a + w*b)*c
            g = g + (-w*da + K*w*w*b)*s
            integral = integral + (E*w*w*da + w*db)*s/w
        return f, g, g + integral/E

    def sensors(self):
        sx = np.linspace(0, L, 11)
        st = np.linspace(0, T, 11)[:, None]
        u0, p0 = self.fields(sx, 0.)
        f, _, h = self.sources(sx, st)
        return np.r_[u0, p0, f.ravel()*L**2/E, h.ravel()*L**2/K]


def sample(rng, family):
    modes = {"decay": (1,), "mixture": (1, 3), "polynomial": (1, 3), "oscillatory": (1, 3),
             "higher_mode": (1, 5)}[family]
    amp = rng.uniform(0.5, 1.5, (len(modes), 2))
    if len(modes) > 1:
        amp[1] *= rng.uniform(-0.35, 0.35, 2)
    osc = family == "oscillatory"
    if family == "polynomial":
        return Case(modes, amp, rng.uniform(-0.09, 0.09, (2, 2, 8)), polynomial=True)
    rates = rng.uniform(2., 5., amp.shape) if osc else rng.uniform(0.5, 2., amp.shape)
    return Case(modes, amp, rates, osc)


def dataset(seed, count, points):
    from poroelasticity.neural.constrained import differential_rows

    rng = np.random.default_rng(seed)
    x, t = rng.random((2, points))
    mat = differential_rows(x, t, realistic=True)
    rows, rhs = [], []
    for i in range(count):
        case = sample(rng, FAMILIES[i % 3])
        rows.append(case.sensors())
        u0, p0 = case.fields(x*L, 0.)
        f, _, h = case.sources(x*L, t*T)
        rhs.append([f*L**2/E, h*L**2/K, np.zeros_like(x), u0, p0])
    return np.array(rows), mat, np.array(rhs)
