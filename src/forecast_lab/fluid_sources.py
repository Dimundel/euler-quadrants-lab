"""Локальные операторы четырёх первых работ. Все производные аналитические."""
from functools import partial

import numpy as np

from .catalog import Law


IVAN = "https://github.com/papayiv/NavieStocks_project/blob/66eb7bc73cd802a3249c058ad69fc59a95fbd807/navier_stokes_tree.py"
ALTAY = "https://github.com/Chessmatus/navie-stocks-aero/blob/378f53ba643946c77a8ec62c28f0ce7b8c3bc0fe/README.md"
GLEB = "https://github.com/gkarpeev/maxwell/blob/b88901cc688be82a7de1716ef428026a33e4c7db/README.md"
WAVE_REPO = "https://github.com/VseMeshkov/WavePropagation/blob/b3a232ae339cb9d8ca98d08676c8a2de94e0b4d4/"
NS_TERMS = ("(u·∇)uᵢ", "∂ᵢp", "Δuᵢ", "uᵢ", "∂ⱼp (j≠i)", "gᵢ*")
MAXWELL_TERMS = ("(rot h)ᵢ", "(rot e)ᵢ", "eᵢ", "hᵢ", "Δeᵢ", "Δhᵢ")
WAVE_TERMS = ("Δu", "(G+G²/4) Δu", "uₜ", "u", "∂ₓu", "f*")


def _taylor_green(rng, rows, k):
    """Точное 2D соленоидальное поле Тейлора–Грина и ∂_j u_i."""
    x, y = rng.uniform(-np.pi, np.pi, (2, rows))
    amp = rng.uniform(.5, 1.5, rows)
    cx, cy, sx, sy = np.cos(x), np.cos(y), np.sin(x), np.sin(y)
    flow = amp[:, None] * np.column_stack((sx * cy, -cx * sy))
    gradient = np.empty((rows, 2, 2))
    gradient[:, 0, 0] = amp * k * cx * cy
    gradient[:, 0, 1] = -amp * k * sx * sy
    gradient[:, 1, 0] = -gradient[:, 0, 1]
    gradient[:, 1, 1] = -gradient[:, 0, 0]
    # Давление p/ρ = A²(cos 2x + cos 2y)/4, где x,y — фазы.
    pressure_per_density_gradient = -((amp ** 2) * k)[:, None] * np.column_stack((sx * cx, sy * cy))
    return flow, gradient, pressure_per_density_gradient, -2 * k ** 2


def _abc_flow(rng, rows, k):
    """Трёхмерное соленоидальное ABC-поле. rot u = k u и p/ρ = −|u|²/2."""
    x, y, z = rng.uniform(-np.pi, np.pi, (3, rows))
    a, b, c = rng.uniform(.5, 1.5, (3, rows))
    flow = np.column_stack((a*np.sin(z) + c*np.cos(y),
                            b*np.sin(x) + a*np.cos(z),
                            c*np.sin(y) + b*np.cos(x)))
    gradient = np.zeros((rows, 3, 3))
    gradient[:, 0, 1], gradient[:, 0, 2] = -c*k*np.sin(y), a*k*np.cos(z)
    gradient[:, 1, 0], gradient[:, 1, 2] = b*k*np.cos(x), -a*k*np.sin(z)
    gradient[:, 2, 0], gradient[:, 2, 1] = -b*k*np.sin(x), c*k*np.cos(y)
    pressure_per_density_gradient = -np.einsum("ni,nij->nj", flow, gradient)
    return flow, gradient, pressure_per_density_gradient, -k ** 2


def _navier_stokes(rng, rows, *, dimension):
    """Производная точной затухающей моды в системе с равномерным переносом."""
    k = rng.integers(1, 4, rows)
    rho, nu = rng.uniform(.8, 1.6), rng.uniform(.08, .35)
    profile = _taylor_green if dimension == 2 else _abc_flow
    flow, gradient, grad_p_over_rho, eigenvalue = profile(rng, rows, k)
    drift = rng.normal(size=(rows, dimension))
    velocity = flow + drift
    i = rng.integers(dimension, size=rows)
    n = np.arange(rows)
    grad_ui = gradient[n, i]
    ui = flow[n, i]
    convective = np.sum(velocity * grad_ui, axis=1)
    laplacian = eigenvalue * ui
    columns = [convective, rho * grad_p_over_rho[n, i], laplacian, velocity[n, i],
               rho * grad_p_over_rho[n, (i + 1) % dimension]]
    weights = [-1., -1/rho, nu, 0., 0.]
    # Независимый отклик: сдвиг профиля со скоростью drift и экспоненциальное затухание.
    derivative = -np.sum(drift * grad_ui, axis=1) + nu * laplacian
    # g* is a recorded reference input; in Altay's unforced equation the
    # coupling is zero. Both candidate dictionaries therefore match.
    force_reference = rng.uniform(-1.5, 1.5, dimension)[i]
    columns.append(force_reference)
    weights.append(float(dimension == 2))
    if dimension == 2:
        derivative += force_reference
    return np.column_stack(columns), np.array(weights), derivative


def _transverse_field(rng, rows):
    """Поле из трёх поперечных гармоник, градиент, независимый rot и лапласиан."""
    wave_vectors = rng.normal(size=(rows, 3, 3))
    wave_vectors /= np.linalg.norm(wave_vectors, axis=2, keepdims=True)
    wave_vectors *= rng.uniform(.6, 2.5, (rows, 3, 1))
    amplitudes = np.cross(wave_vectors, rng.normal(size=wave_vectors.shape))
    phase = rng.uniform(-np.pi, np.pi, (rows, 3, 1))
    value = np.sum(np.cos(phase) * amplitudes, axis=1)
    gradient = np.einsum("nmi,nmj->nij", -np.sin(phase) * amplitudes, wave_vectors)
    curl = np.sum(-np.sin(phase) * np.cross(wave_vectors, amplitudes), axis=1)
    laplacian = np.sum(-np.sum(wave_vectors ** 2, axis=2, keepdims=True) * np.cos(phase) * amplitudes, axis=1)
    return value, gradient, curl, laplacian


def _maxwell(rng, rows, *, electric):
    e, de, curl_e, lap_e = _transverse_field(rng, rows)
    h, dh, curl_h, lap_h = _transverse_field(rng, rows)
    eps = rng.uniform(6, 14)
    n, i = np.arange(rows), rng.integers(3, size=rows)
    x = np.column_stack([field[n, i] for field in (curl_h, curl_e, e, h, lap_e, lap_h)])
    # Время измеряется в L/c. Обе стороны считаются независимо: rot через
    # векторное произведение и rot через антисимметричную часть градиента.
    w = np.array([1/eps if electric else 0., 0. if electric else -1., 0., 0., 0., 0.])
    gradient = dh if electric else de
    j, l = (i + 1) % 3, (i + 2) % 3
    d_field = gradient[n, l, j] - gradient[n, j, l]
    return x, w, d_field / eps if electric else -d_field


def _wave(rng, rows, *, heterogeneous=False, forced=False):
    """Снимки из суммы мод Дирихле в кубе с аналитическими вторыми производными."""
    pos = rng.uniform(0., 1., (rows, 3))
    modes = rng.integers(1, 4, (rows, 3, 3)) * np.pi
    sine = np.sin(modes * pos[:, None, :])
    phi = np.prod(sine, axis=2)
    amplitude = rng.normal(size=phi.shape)
    displacement = np.sum(amplitude * phi, axis=1)
    velocity = np.sum(rng.normal(size=phi.shape) * phi, axis=1)
    gradient_x = np.sum(amplitude * modes[:, :, 0] * np.cos(modes[:, :, 0] * pos[:, :1])
                        * sine[:, :, 1] * sine[:, :, 2], axis=1)
    curvature = -np.einsum("nm,nmd->nd", amplitude * phi, modes ** 2)
    laplacian = curvature.sum(axis=1)
    radius2 = np.sum((pos - .5) ** 2, axis=1)
    bump = np.exp(-radius2 / .1)
    c0 = rng.uniform(.8, 1.2)
    c = c0 * (1 + .5*bump) if heterogeneous else c0
    columns = [laplacian, (bump + .25*bump**2) * laplacian, velocity, displacement, gradient_x]
    weights = [c0**2, c0**2 if heterogeneous else 0., 0., 0., 0.]
    acceleration = (c**2) * curvature.sum(axis=1)
    # f* is a recorded reference signal, coupled only in the forced model.
    source_reference = 45 * np.sum(rng.normal(size=phi.shape) * phi, axis=1)
    columns.append(source_reference)
    weights.append(float(forced))
    if forced:
        acceleration += source_reference
    return np.column_stack(columns), np.array(weights), acceleration


LAWS = {
    "hydro": Law(1, "Иван Папай", "Навье–Стокс, 2D", "∂ₜu = −(u·∇)u − ∇p/ρ + νΔu + g, div u=0",
                 IVAN, "Обе компоненты уравнения Ивана с объёмной силой g=g*. Плоские вихри с равномерным переносом точно удовлетворяют ∇·u=0.",
                 NS_TERMS, partial(_navier_stokes, dimension=2)),
    "aero": Law(2, "Алтай Эйнуллаев", "Навье–Стокс, 3D", "∂ₜu = −(u·∇)u − ∇p/ρ + νΔu, div u=0",
                ALTAY, "Три компоненты баланса в следе ветротурбины. Синтетические 3D-вихри в безразмерных единицах. Опорный сигнал силы g* регистрируется при отключённом воздействии; объёмная сила в уравнении равна нулю.",
                NS_TERMS, partial(_navier_stokes, dimension=3)),
    "maxwell_e": Law(4, "Глеб Карпеев", "Максвелл, электрическое поле", "∂ₜe = (c/εᵣ) rot h",
                     GLEB, "Три компоненты уравнения Ампера–Максвелла в среде без потерь вне источников. Время в единицах L/c. εᵣ выбирается в диапазоне автора 6–14.",
                     MAXWELL_TERMS, partial(_maxwell, electric=True)),
    "maxwell_h": Law(4, "Глеб Карпеев", "Максвелл, магнитное поле", "∂ₜh = −c rot e",
                     GLEB, "Три компоненты уравнения Фарадея в той же нормировке. На вход подаются поперечные поля; утечка, демпфирование и диффузия отсутствуют.",
                     MAXWELL_TERMS, partial(_maxwell, electric=False)),
    "wave_forced": Law(8, "Владислав Мешков", "Волна с источником", "uₜₜ = c₀² Δu + f",
                       WAVE_REPO + "README.md", "Общая постановка с источником в 3D. К среде подключён привод, его опорный сигнал f* равен приложенной силе f.",
                       WAVE_TERMS, partial(_wave, forced=True)),
    "wave_homogeneous": Law(8, "Владислав Мешков", "Волна, однородная среда", "uₜₜ = c₀² Δu",
                            WAVE_REPO + "wave_data_loader.py", "Однородный случай первого набора. Варьируем начальные моды. Привод отключён; регистрируем его опорный сигнал f* при нулевой приложенной силе.",
                            WAVE_TERMS, _wave),
    "wave_heterogeneous": Law(8, "Владислав Мешков", "Волна, неоднородная среда", "uₜₜ = c₀²(1 + G/2)² Δu",
                              WAVE_REPO + "wave_data_loader.py", "G=exp(−|x−(½,½,½)|²/0.1) из второго набора автора. Базовый лапласиан и пространственная поправка имеют одинаковый коэффициент c₀². Привод f* отключён.",
                              WAVE_TERMS, partial(_wave, heterogeneous=True)),
}
