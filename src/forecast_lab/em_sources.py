"""Vadim's Maxwell IVP, sphere scattering and coupled reader/tag circuits."""
from functools import partial

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .catalog import Law

BASE = "https://github.com/KasiukVadim/iad_fall_2026/blob/397cf7c6f67bd3d1f057b16c5487684f5bf31617/src/emlab/"
AUTHOR = "Вадим (KasiukVadim)"


def maxwell(which, rng, rows):
    # Local jets of divergence-free linear D,H fields in normalized units.
    fields = rng.normal(size=(rows, 2, 3))
    grad = rng.normal(size=(rows, 2, 3, 3))
    grad[:, :, 2, 2] = -grad[:, :, 0, 0] - grad[:, :, 1, 1]
    d, h = fields[:, 0], fields[:, 1]
    pos = rng.uniform(-.24, .24, (rows, 3))
    r2 = np.sum(pos**2, axis=1)
    contrast = rng.uniform(1.3, 2.5)
    arg = r2**4 / .14**8
    eps = 1 + (contrast - 1) * np.exp(-arg)
    grad_eps = (-8 * (eps - 1) * r2**3 / .14**8)[:, None] * pos
    grad_e = grad[:, 0] / eps[:, None, None] - d[:, :, None] * grad_eps[:, None, :] / eps[:, None, None]**2
    gradient = grad[:, 1] if which == "D" else grad_e
    sign = 1 if which == "D" else -1
    x = np.column_stack((gradient[:, 2, 1], gradient[:, 1, 2], gradient[:, 0, 1], d[:, 0], h[:, 0]))
    curl = np.cross(np.eye(3)[None, :, :], gradient.swapaxes(1, 2)).sum(axis=1)
    return x, np.array([sign, -sign, 0., 0., 0.]), sign * curl[:, 0]


def coils(port, rng, rows):
    # Sample instantaneous voltages and currents. Scale the rate to A/μs.
    l1, l2 = 1.e-6, .5e-6
    m = rng.uniform(6e-9, 75e-9)
    r1, r2 = 2., rng.uniform(1.5, 6.)
    i1, i2 = rng.uniform(-.6, .6, (2, rows))
    v1, v2 = rng.uniform(-1, 1, (2, rows))
    drive = np.cos(rng.uniform(0, 2 * np.pi, rows))
    inductance = np.array([[l1, m], [m, l2]])
    rates = np.linalg.solve(inductance, np.stack((drive - r1*i1 - v1, -r2*i2 - v2)))
    a, b = 1e-6 * np.linalg.inv(inductance)[port]
    x = np.column_stack((drive, v1, v2, i1, i2, i1*i2, drive**2))
    w = np.array([a, -a, -b, -a*r1, -b*r2, 0., 0.])
    return x, w, rates[port] * 1e-6


def capacitor(rng, rows):
    omega = 2 * np.pi * 13.56e6
    voltage, current = rng.uniform(-1, 1, (2, rows))
    capacitance = 1 / (omega**2 * rng.choice([1.e-6, .5e-6]))
    leakage = rng.normal(size=rows)
    x = np.column_stack((current, voltage, leakage, current * voltage))
    return x, np.array([1.e-6 / capacitance, 0., 0., 0.]), 1.e-6 * current / capacitance


def scattering(regime, rng, rows):
    # Same nonmagnetic, lossless sphere and truncation as the source.
    m = rng.uniform(1.18, 2.0, rows)
    radius = rng.uniform(.12, .48, rows) if regime == "rayleigh" else rng.uniform(.35, 2.8, rows)
    limit = np.ceil(radius + 4*np.cbrt(radius) + 2).astype(int)
    n = np.arange(1, limit.max() + 1)[None, :]
    z, rel = radius[:, None], m[:, None]
    def radial(argument):
        j = spherical_jn(n, argument)
        return argument * j, j + argument * spherical_jn(n, argument, derivative=True)
    pm, dpm = radial(rel*z)
    px, dpx = radial(z)
    yn = spherical_yn(n, z)
    xi = px + 1j * z * yn
    dxi = dpx + 1j * (yn + z*spherical_yn(n, z, derivative=True))
    an = (rel*pm*dpx - px*dpm) / (rel*pm*dxi - xi*dpm)
    bn = (pm*dpx - rel*px*dpm) / (pm*dxi - rel*xi*dpm)
    factor = 2 * (2*n+1) / z**2 * (n <= limit[:, None])
    rayleigh = 8/3 * radius**4 * ((m**2-1)/(m**2+2))**2
    electric = np.sum(factor * abs(an)**2, axis=1)
    magnetic = np.sum(factor * abs(bn)**2, axis=1)
    x = np.column_stack((electric, magnetic, rayleigh, radius**2, m-1))
    if regime == "rayleigh":
        return x, np.array([0., 0., 1., 0., 0.]), rayleigh
    exact = np.sum(factor * (abs(an)**2 + abs(bn)**2), axis=1)
    return x, np.array([1., 1., 0., 0., 0.]), exact


def law(title, formula, file, notes, terms, generate):
    return Law(3, AUTHOR, title, formula, BASE + file, notes, terms, generate)


COIL_TERMS = ("Vвх", "U₁", "U₂", "I₁", "I₂", "I₁I₂", "Vвх²")
SPHERE_TERMS = ("Q электр.", "Q магнит.", "Q Рэлея", "x²", "m−1")
LAWS = {
    "tag_d": law("Максвелл · индукция D", "Dₜ = rot H", "maxwell.py",
                 "Компонента x; D,H соленоидальны, ε(r) — гладкое включение из исходника.",
                 ("∂ᵧH_z", "∂zH_y", "∂ᵧH_x", "D_x", "H_x"), partial(maxwell, "D")),
    "tag_h": law("Максвелл · поле H", "Hₜ = −rot(D/ε)", "maxwell.py",
                 "Компонента x; производные D/ε включают градиент диэлектрической проницаемости.",
                 ("∂ᵧE_z", "∂zE_y", "∂ᵧE_x", "D_x", "H_x"), partial(maxwell, "H")),
    "tag_reader": law("Считыватель · ток", "L Ī′ = (Vвх−R₁I₁−U₁, −R₂I₂−U₂), y=I₁′", "coupling.py",
                      "Первая строка решения связанной системы с взаимной индуктивностью M, ток в A/мкс.",
                      COIL_TERMS, partial(coils, 0)),
    "tag_current": law("Метка · ток", "L Ī′ = (Vвх−R₁I₁−U₁, −R₂I₂−U₂), y=I₂′", "coupling.py",
                       "Вторая строка той же системы. Положительные L₁L₂−M² обеспечивают обратимость.",
                       COIL_TERMS, partial(coils, 1)),
    "tag_capacitor": law("Контуры · напряжение", "Uᵢ′ = Iᵢ/Cᵢ", "coupling.py",
                         "Оба конденсатора описываются одним законом, скорость в В/мкс.",
                         ("Iᵢ", "Uᵢ", "внешний ток", "IᵢUᵢ"), capacitor),
    "sphere_mie": law("Сфера · Ми", "Q = (2/x²) Σₙ(2n+1)(|aₙ|²+|bₙ|²)", "scattering.py",
                      "Две ветви — электрические и магнитные мультиполи однородной сферы.",
                      SPHERE_TERMS, partial(scattering, "mie")),
    "sphere_rayleigh": law("Сфера · Рэлей", "Q = (8/3)x⁴|(m²−1)/(m²+2)|²", "scattering.py",
                           "Малый размерный параметр; дипольная формула близка к полной модели Ми.",
                           SPHERE_TERMS, partial(scattering, "rayleigh")),
}
