"""Constitutive energies, membrane/heat balances and acoustic scattering from Lab 1."""
from functools import partial

import numpy as np

from .catalog import Law


ELASTIC_SOURCE = (
    "https://github.com/mikhmed-nabiev/stress-tensors-and-elasticity-equations-lab/"
    "blob/88064a33fd26da829c76861bcb2c76626d10c082/src/hyperfit/models.py"
)
MEMBRANE_SOURCE = (
    "https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/"
    "blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb"
)
ACOUSTIC_SOURCE = (
    "https://github.com/Chessmatus/navie-stocks-aero/"
    "blob/378f53ba643946c77a8ec62c28f0ce7b8c3bc0fe/lab03/vendor/lab1_sobolevsky.ipynb"
)
# The exponents in the dictionary are fixed for every energy variant. These are
# the published reference values listed in hyperfit/parameters.py, not estimates
# computed from the answers to our test cases.
OGDEN_POWERS = (1.3, 5.0)
ENERGY_TERMS = ("d", "d²", "d³", "S(1.3)", "S(5)", "I̅₂−3")
VOLUME_TERM = "(J−1)²"


def energy_columns(stretches, compressible):
    """Features of a physical diagonal F with positive principal stretches."""
    j = np.prod(stretches, axis=1)
    iso = stretches / np.cbrt(j)[:, None]
    d = np.sum(iso**2, axis=1) - 3
    # det(Fbar)=1. The second invariant of Cbar is the sum of inverse squares.
    second = np.sum(iso**-2, axis=1) - 3
    powers = [np.sum(iso**power, axis=1) - 3 for power in OGDEN_POWERS]
    columns = [d, d**2, d**3, *powers, second]
    if compressible:
        columns.append((j - 1)**2)
    return np.column_stack(columns)


def energy(kind, order, compressible, rng, rows):
    # All incompressible variants use exactly the same deformations and dictionary
    # distribution. The volumetric experiment varies J independently of the shape.
    logs = rng.uniform(-.7, .7, (rows, 3))
    iso = np.exp(logs - logs.mean(axis=1, keepdims=True))
    j = rng.uniform(.65, 1.35, rows) if compressible else np.ones(rows)
    stretches = iso * np.cbrt(j)[:, None]
    x = energy_columns(stretches, compressible)
    w = np.zeros(x.shape[1])
    if kind == "ogden":
        mu = rng.uniform(.2, 1., 2)
        clean = np.zeros(rows)
        for i, exponent in enumerate(OGDEN_POWERS):
            w[3 + i] = mu[i] / exponent
            clean += mu[i] * ((iso**exponent - 1).sum(axis=1)) / exponent
    else:
        coeff = rng.uniform(.15, .55, order)
        w[:order] = coeff
        invariant = np.sum(stretches**2, axis=1) / j**(2/3) - 3
        clean = np.polynomial.polynomial.polyval(invariant, np.r_[0., coeff])
    if compressible:
        w[-1] = rng.uniform(4., 12.)
        clean += w[-1] * (j - 1)**2
    return x, w, clean


def _plane_field(rng, rows):
    """Values and analytic derivatives of fields with homogeneous Dirichlet boundaries."""
    position = rng.uniform(.05, .95, (rows, 2))
    modes = np.pi * np.array([[1, 1], [1, 2], [2, 1], [2, 3]])
    angles = position[:, None, :] * modes
    sin, cos = np.sin(angles), np.cos(angles)
    amplitude = rng.normal(0., .45, (rows, len(modes)))
    mode_values = amplitude * sin[:, :, 0] * sin[:, :, 1]
    value = mode_values.sum(axis=1)
    grad_x = (amplitude * cos[:, :, 0] * sin[:, :, 1]) @ modes[:, 0]
    grad_y = (amplitude * sin[:, :, 0] * cos[:, :, 1]) @ modes[:, 1]
    laplacian = -mode_values @ np.sum(modes**2, axis=1)
    return value, grad_x, grad_y, laplacian


MEMBRANE_TERMS = ("Δu", "uₜ", "команда f", "u", "uₓ", "uᵧ")
HEAT_TERMS = ("Δθ", "θ", "команда s", "θ²", "θₓ", "θᵧ")


def membrane_balance(kind, loss, source, rng, rows):
    q, qx, qy, laplacian = _plane_field(rng, rows)
    # A probe source can be switched on or disconnected from the equation. It
    # remains a measured candidate in both regimes, like an unused actuator.
    drive = rng.normal(size=rows)
    if kind == "wave":
        velocity = _plane_field(rng, rows)[0]
        speed = rng.uniform(.16, .38)
        gamma = rng.uniform(.25, .75) if loss else 0.
        x = np.column_stack((laplacian, velocity, drive, q, qx, qy))
        clean = speed**2 * laplacian - 2*gamma * velocity
        w = np.array([speed**2, -2*gamma, float(source), 0., 0., 0.])
    else:
        alpha = rng.uniform(.014, .08)
        beta = rng.uniform(.3, 1.2) if loss else 0.
        x = np.column_stack((laplacian, q, drive, q**2, qx, qy))
        clean = alpha * laplacian - beta * q
        w = np.array([alpha, -beta, float(source), 0., 0., 0.])
    if source:
        clean += drive
    return x, w, clean


ACOUSTIC_PRESSURE_TERMS = ("K uₓ", "K vᵧ", "p", "Δp", "K(uᵧ+vₓ)")
ACOUSTIC_VELOCITY_TERMS = ("∂ⱼp/ρ", "∂⊥p/ρ", "vⱼ", "Δvⱼ", "∂ⱼp")


def acoustic(kind, rng, rows):
    # The material takes the two values in the original maze generator. Smooth
    # probes are evaluated inside cells, where the pointwise balance applies.
    p, px, py, lap_p = _plane_field(rng, rows)
    u, ux, uy, lap_u = _plane_field(rng, rows)
    v, vx, vy, lap_v = _plane_field(rng, rows)
    rho = np.where(rng.random(rows) < .5, 3., 1_000_003.)
    bulk = 4.
    if kind == "pressure":
        x = np.column_stack((bulk*ux, bulk*vy, p, lap_p, bulk*(uy + vx)))
        return x, np.array([-1., -1., 0., 0., 0.]), -bulk * (ux + vy)
    # Both Cartesian momentum balances share parameters. Axis j is part of the
    # recorded measurement, and not an answer supplied to the graph predictor.
    along_x = rng.random(rows) < .5
    gradient = np.where(along_x, px, py)
    transverse = np.where(along_x, py, px)
    x = np.column_stack((gradient / rho, transverse / rho, np.where(along_x, u, v),
                         np.where(along_x, lap_u, lap_v), gradient))
    clean = np.where(along_x, -px / rho, -py / rho)
    return x, np.array([-1., 0., 0., 0., 0.]), clean


def _elastic_catalog():
    laws = {}
    author = "Мухаммадшариф Набиев"
    notes = ("Из уравнения Div P=0, P=∂W/∂F изучаем материальную зависимость W(F). "
             "d=I̅₁−3, J=det F, S(a)=Σ λ̅ᵢᵃ−3. Показатели Огдена 1.3 и 5 фиксированы "
             "для всех графов по справочным значениям автора. ")
    for compressible in (False, True):
        for order in (1, 2, 3):
            title = f"Йео, N={order}" + (", объёмный член" if compressible else "")
            formula = "W=" + "+".join(("C₁d", "C₂d²", "C₃d³")[:order])
            terms = ENERGY_TERMS
            if compressible:
                formula += "+D₁(J−1)²"
                terms += (VOLUME_TERM,)
            key = f"yeoh{order}" + ("_volume" if compressible else "")
            laws[key] = Law(7, author, title, formula, ELASTIC_SOURCE,
                            notes + ("Объём изменяется." if compressible else "J=1 во всех пробах."),
                            terms, partial(energy, "yeoh", order, compressible))
    laws["ogden2"] = Law(7, author, "Огден, M=2", "W=(μ₁/α₁)S(α₁)+(μ₂/α₂)S(α₂)",
                         ELASTIC_SOURCE, notes + "J=1 во всех пробах.", ENERGY_TERMS,
                         partial(energy, "ogden", 2, False))
    return laws


def _membrane_catalog():
    laws = {}
    for kind in ("wave", "heat"):
        for loss in (False, True):
            for source in (False, True):
                if kind == "wave":
                    title = "Мембрана"
                    formula = "uₜₜ=c²Δu" + ("−2γuₜ" if loss else "") + ("+f" if source else "")
                    terms = MEMBRANE_TERMS
                else:
                    title = "Тепло"
                    formula = "θₜ=αΔθ" + ("−βθ" if loss else "") + ("+s" if source else "")
                    terms = HEAT_TERMS
                title += (", потери" if loss else ", без потерь") + (", источник" if source else ", свободная")
                key = f"{kind}_" + ("loss" if loss else "ideal") + ("_driven" if source else "_free")
                laws[key] = Law(
                    9, "Денис Рубцов", title, formula, MEMBRANE_SOURCE,
                    "Двумерный лапласиан. Базовые и диссипативные уравнения приведены в §1; "
                    "в опытах Б и В источник выключен. В пробах возбуждение задаётся "
                    "командой. В свободном режиме привод отключён и физический источник равен нулю. "
                    "Наблюдаем локальную производную при разных амплитудах синусных мод.",
                    terms, partial(membrane_balance, kind, loss, source),
                )
    return laws


ACOUSTIC_NOTE = (
    "Авторский ноутбук Фёдора сохранён в vendor/ работы Алтая. Поля двумерны; в исходном "
    "генераторе K=4 и ρ равна 3 или 1 000 003. Берём пробы внутри двух материалов. "
    "Граница лабиринта и численная траектория в этот опыт не входят."
)
LAWS = {
    **_elastic_catalog(), **_membrane_catalog(),
    "acoustic_pressure": Law(10, "Фёдор Соболевский", "Акустика, давление", "pₜ=−K(uₓ+vᵧ)",
                             ACOUSTIC_SOURCE, ACOUSTIC_NOTE, ACOUSTIC_PRESSURE_TERMS,
                             partial(acoustic, "pressure")),
    "acoustic_velocity": Law(10, "Фёдор Соболевский", "Акустика, скорость", "(vⱼ)ₜ=−∂ⱼp/ρ, j=x,y",
                             ACOUSTIC_SOURCE, ACOUSTIC_NOTE, ACOUSTIC_VELOCITY_TERMS,
                             partial(acoustic, "velocity")),
}
