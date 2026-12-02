"""Спектр RLC Минашкина и механические модели из модуля ЛР1, сохранённого Мешковым."""
from functools import partial

import numpy as np

from .catalog import Law


RLC_SOURCE = (
    "https://github.com/minashkinvladislav/RLC.lab/blob/"
    "662dc58f8c86b44a7101105006da92dee021d41c/README.md"
)
SPRING_SOURCE = (
    "https://github.com/VseMeshkov/func-dataanalysys_interventions_lab2/blob/"
    "eb3f8662da6c41dc1d99d3631adb71d03baae830/oscillators.py"
)
# Одинаковая априорная сетка показателей для двух задач. В этой проверке
# распознаём тип элемента при известных допустимых порядках.
ALPHA = 0.65
BETA = 0.75
OMEGA_REF = 1_000.0
G = 9.80665


def _impedance(rng, rows, fractional):
    # Ответ одной строки — синфазная составляющая напряжения для единичного
    # комплексного тока с известной фазой. Частота и фаза новой строки независимы.
    omega = OMEGA_REF * np.exp(rng.uniform(-2.6, 2.6, rows))
    current = np.exp(1j * rng.uniform(-np.pi, np.pi, rows))
    s = 1j * omega / OMEGA_REF
    basis = np.column_stack((np.ones(rows), s, 1 / s, s ** BETA, s ** -ALPHA))
    x = (current[:, None] * basis).real
    resistance, xl, xc = rng.uniform(0.7, 2.5, 3)
    alpha, beta = (ALPHA, BETA) if fractional else (1.0, 1.0)
    inductance = xl / OMEGA_REF ** beta
    capacitance = 1 / (xc * OMEGA_REF ** alpha)
    impedance = resistance + inductance * (1j * omega) ** beta + 1 / (capacitance * (1j * omega) ** alpha)
    weights = [resistance, 0, 0, xl, xc] if fractional else [resistance, xl, xc, 0, 0]
    return x, np.array(weights), (impedance * current).real


def _oscillator(rng, rows, nonlinear, damped):
    # Один и тот же словарь у пружины и плоского маятника. Размах до ±2.8 рад
    # позволяет отличать синус от его линеаризации.
    position = rng.uniform(-2.8, 2.8, rows)
    velocity = rng.normal(0.0, 1.2, rows)
    frequency = rng.uniform(0.9, 2.5)
    damping = 2 * frequency * rng.uniform(0.08, 0.3) if damped else 0.0
    x = np.column_stack((position, np.sin(position), velocity, velocity * abs(velocity), position ** 3))
    weights = np.array([0.0, 0.0, -damping, 0.0, 0.0])
    weights[int(nonlinear)] = -frequency ** 2
    restoring = np.sin(position) if nonlinear else position
    return x, weights, -frequency ** 2 * restoring - damping * velocity


def _directions(rng, rows):
    directions = rng.normal(size=(rows, 3))
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def _spherical(rng, rows):
    length = rng.uniform(0.7, 1.6)
    damping = rng.uniform(0.1, 0.7)
    n = _directions(rng, rows)
    r = length * n
    v = rng.normal(size=r.shape)
    v -= np.sum(v * n, axis=1)[:, None] * n
    speed2 = np.sum(v * v, axis=1)
    axis = rng.integers(3, size=rows)
    i = np.arange(rows)
    rj, vj = r[i, axis], v[i, axis]
    x = np.column_stack((axis == 2, rj * r[:, 2] / length ** 2,
                         rj * speed2 / length ** 2, vj, rj, vj * abs(vj)))
    gravity = np.array([0., 0., -G])
    acc = gravity - r * ((r @ gravity + speed2) / length ** 2)[:, None] - damping * v
    return x, np.array([-G, G, -1.0, -damping, 0., 0.]), acc[i, axis]


def _elastic(rng, rows, linear):
    omega = rng.uniform(2.2, 4.)
    length = rng.uniform(0.6, 1.5)
    damping = rng.uniform(0.12, 0.55)
    equilibrium = length + G / omega ** 2
    r = _directions(rng, rows) * rng.uniform(1., 3., rows)[:, None]
    v = rng.normal(size=r.shape)
    axis = rng.integers(3, size=rows)
    i = np.arange(rows)
    rj, vj = r[i, axis], v[i, axis]
    radius = np.linalg.norm(r, axis=1)
    x = np.column_stack((rj, rj / radius, vj, axis == 2, (axis != 2) * rj, vj * abs(vj)))
    if linear:
        acc = -G / equilibrium * r
        acc[:, 2] = -omega ** 2 * (r[:, 2] + equilibrium)
        weights = [-omega ** 2, 0., -damping, -omega ** 2 * equilibrium, omega ** 2 - G / equilibrium, 0.]
    else:
        acc = -omega ** 2 * (radius - length)[:, None] * r / radius[:, None]
        acc[:, 2] -= G
        weights = [-omega ** 2, omega ** 2 * length, -damping, -G, 0., 0.]
    acc -= damping * v
    return x, np.array(weights), acc[i, axis]


def _wilberforce(rng, rows, coupled):
    mass, inertia, stiffness, torsion = rng.uniform(0.6, 2.0, 4)
    epsilon = rng.uniform(0.3, 0.8) if coupled else 0.
    damping = rng.uniform(0.12, 0.55)
    z, angle, vz, va = rng.normal(size=(4, rows))
    vertical = rng.integers(0, 2, size=rows).astype(bool)
    velocity = np.where(vertical, vz, va)
    x = np.column_stack((vertical * z, ~vertical * angle, vertical * angle, ~vertical * z,
                         velocity, velocity * abs(velocity)))
    wz2, wt2 = stiffness / mass, torsion / inertia
    bz, bt = epsilon / (2 * mass), epsilon / (2 * inertia)
    linear_acc = (-stiffness * z - epsilon * angle / 2) / mass - damping * vz
    angular_acc = (-torsion * angle - epsilon * z / 2) / inertia - damping * va
    return x, np.array([-wz2, -wt2, -bz, -bt, -damping, 0.]), np.where(vertical, linear_acc, angular_acc)


RLC_TERMS = ("1", "s", "s⁻¹", "s⁰·⁷⁵", "s⁻⁰·⁶⁵")
OSC_TERMS = ("q", "sin(q)", "v", "v|v|", "q³")
ELASTIC_TERMS = ("rⱼ", "rⱼ/|r|", "vⱼ", "1ⱼ₌z", "1ⱼ≠z rⱼ", "vⱼ|vⱼ|")
WILBER_TERMS = ("1_z z", "1_θ θ", "1_z θ", "1_θ z", "vⱼ", "vⱼ|vⱼ|")


def _mechanics(title, formula, terms, generate, notes):
    return Law(topic=5, author="Илья Степанов", title=title, formula=formula, source=SPRING_SOURCE,
               notes=notes + " Модуль ЛР1 сохранён у В. Мешкова вместе с его ЛР2.",
               terms=terms, generate=generate)


def _rlc(fractional):
    name = "дробные элементы" if fractional else "обычные элементы"
    formula = "Z=R+L(iω)ᵝ+1/[Q(iω)ᵅ]" if fractional else "Z=R+iωL+1/(iωC)"
    return Law(topic=6, author="Владислав Минашкин", title="Последовательная RLC-цепь, " + name,
               formula=formula, source=RLC_SOURCE,
               notes="Измеряется Re(I·Z) при |I|=1 и известной фазе. s=iω/1000. "
                     "В обеих задачах словарь один; α=0.65, β=0.75 заданы заранее. "
                     "Сеть выбирает тип элемента при этих допустимых порядках. Коэффициенты ветвей оцениваются по данным.",
               terms=RLC_TERMS, generate=partial(_impedance, fractional=fractional))


LAWS = {
    "spring": _mechanics("Пружина с демпфером", "q̈=−ω²q−2ζωq̇", OSC_TERMS,
                         partial(_oscillator, nonlinear=False, damped=True), "Измеряется ускорение груза вдоль одной оси."),
    "spring_free": _mechanics("Пружина без трения", "q̈=−ω²q", OSC_TERMS,
                              partial(_oscillator, nonlinear=False, damped=False), "В rhs_spring положено ζ=0."),
    "pendulum": _mechanics("Плоский маятник", "θ̈=−ω₀² sin θ−γθ̇", OSC_TERMS,
                           partial(_oscillator, nonlinear=True, damped=True),
                           "Угол в радианах. При малых углах sin θ заменяется θ, и структура совпадает с затухающей пружиной."),
    "spherical_pendulum": _mechanics("Сферический маятник", "r̈=g−r(g·r+|v|²)/L²−γv",
                                    ("1ⱼ₌z", "rⱼr_z/L²", "rⱼ|v|²/L²", "vⱼ", "rⱼ", "vⱼ|vⱼ|"),
                                    _spherical, "В каждом состоянии |r|=L, r·v=0; строка задаёт одну из трёх декартовых компонент."),
    "elastic_pendulum": _mechanics("Упругий маятник", "r̈=−ω²(|r|−l₀)r/|r|−g e_z−γv", ELASTIC_TERMS,
                                   partial(_elastic, linear=False), "Строка задаёт одну случайно выбранную декартову компоненту."),
    "linear_elastic_pendulum": _mechanics("Упругий маятник, линеаризация",
                                          "ẍ,ÿ: −(g/l)rⱼ−γvⱼ; z̈=−ω²(z+l)−γv_z",
                                          ELASTIC_TERMS, partial(_elastic, linear=True),
                                          "l=l₀+g/ω². Одинаковый словарь в полной и линеаризованной системах."),
    "wilberforce": _mechanics("Связанный маятник Уилберфорса", "z̈=−(kz+εθ/2)/m−γż; θ̈=−(δθ+εz/2)/I−γθ̇",
                              WILBER_TERMS, partial(_wilberforce, coupled=True),
                              "В строке измеряется вертикальное или угловое ускорение, индекс j задаёт выход."),
    "uncoupled_wilberforce": _mechanics("Маятник Уилберфорса без связи", "z̈=−kz/m−γż; θ̈=−δθ/I−γθ̇",
                                        WILBER_TERMS, partial(_wilberforce, coupled=False),
                                        "При ε=0 отсутствуют оба перекрёстных канала."),
    "rlc": _rlc(False),
    "fractional_rlc": _rlc(True),
}
