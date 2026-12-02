"""Conservative Euler system of Lab 1, with the original physical flux as target."""
from functools import partial

import numpy as np

from euler_lab.solver import flux, primitive_to_conservative
from .catalog import Law

SOURCE = "https://github.com/Dimundel/euler-quadrants-lab/blob/d43463ac675954ae04ce90121a4490b292011445/src/euler_lab/solver.py#L65-L81"
MASS_TERMS = ("u·∇ρ", "ρ div u", "Δρ", "∂ₓp", "∂ₓρ", "div u", "ρ", "∂ₓuₓ")
MOMENTUM_TERMS = ("u·∇mᵢ", "mᵢ div u", "∂ᵢp", "∂ᵢρ", "uᵢ", "p div u", "ρ")
ENERGY_TERMS = ("u·∇E", "E div u", "u·∇p", "p div u", "∂ₓp", "div u", "ρ")


def mass_matrix(rho, velocity, grad_rho, grad_u, lap_rho, grad_p):
    """Last axes of grad_u are [velocity component, spatial derivative]."""
    div_u = np.trace(grad_u, axis1=-2, axis2=-1)
    return np.column_stack((np.sum(velocity * grad_rho, axis=-1), rho * div_u, lap_rho,
                            grad_p[:, 0], grad_rho[:, 0], div_u, rho, grad_u[:, 0, 0]))


def draw_balance(kind, rng, rows):
    # Positive local primitive states and spatial Taylor coefficients. Each row
    # is an independently prepared smooth state; the jets need not share a mesh.
    rho = rng.uniform(.7, 2.2, rows)
    u = rng.normal(0, .7, (rows, 3))
    p = rng.uniform(.6, 2.4, rows)
    derivatives = rng.normal(0, .5, (rows, 5, 3))
    gr, gu, gp = derivatives[:, 0], derivatives[:, 1:4], derivatives[:, 4]
    lap_rho = rng.normal(size=rows)
    primitive = np.column_stack((rho, u, p))
    gamma = 1.4
    div = np.trace(gu, axis1=1, axis2=2)
    state = primitive_to_conservative(primitive, gamma)
    if kind == "mass":
        x = mass_matrix(rho, u, gr, gu, lap_rho, gp)
        component = 0
        active = 2
    elif kind == "momentum":
        axis = int(rng.integers(3))
        m = rho * u[:, axis]
        grad_m = rho[:, None] * gu[:, axis] + u[:, axis, None] * gr
        x = np.column_stack(((u * grad_m).sum(axis=1), m * div, gp[:, axis],
                             gr[:, axis], u[:, axis], p * div, rho))
        component = axis + 1
        active = 3
    else:
        energy = state[:, 4]
        grad_e = gp / (gamma - 1) + .5 * gr * (u*u).sum(axis=1)[:, None]
        grad_e += rho[:, None] * np.einsum("ni,nij->nj", u, gu)
        x = np.column_stack(((u*grad_e).sum(axis=1), energy * div, (u*gp).sum(axis=1),
                             p * div, gp[:, 0], div, rho))
        component = 4
        active = 4

    # Along a straight primitive-state increment the physical flux is polynomial
    # of degree <= 4. This five-point derivative is exact up to round-off.
    h = .002
    rate = np.zeros(rows)
    for axis in range(3):
        for offset, factor in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
            side = primitive + offset * h * derivatives[:, :, axis]
            side_state = primitive_to_conservative(side, gamma)
            rate -= factor * flux(side_state, axis, gamma)[:, component] / (12 * h)
    w = np.zeros(x.shape[1])
    w[:active] = -1.
    return x, w, rate


META = dict(topic=11, author="Дмитрий Василенко", source=SOURCE)
LAWS = {
    "euler": Law(**META, title="Эйлер · масса", formula="ρₜ = −div(ρu)",
                 notes="Трёхмерная дивергенция раскрыта в u·∇ρ и ρ div u. Внешняя проверка использует плоскую траекторию ЛР № 1.",
                 terms=MASS_TERMS, generate=partial(draw_balance, "mass")),
    "euler_momentum": Law(**META, title="Эйлер · импульс", formula="(ρuᵢ)ₜ = −div(ρuᵢu) − ∂ᵢp",
                          notes="На реализацию выбирается одна из трёх координат. Структура у всех компонент одинакова.",
                          terms=MOMENTUM_TERMS, generate=partial(draw_balance, "momentum")),
    "euler_energy": Law(**META, title="Эйлер · энергия", formula="Eₜ = −div[(E+p)u]",
                        notes="Использован полный поток энергии идеального газа, γ=1.4. Производные энергии включают кинетическую часть.",
                        terms=ENERGY_TERMS, generate=partial(draw_balance, "energy")),
}
