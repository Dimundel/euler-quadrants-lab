import numpy as np
import pytest

from forecast_lab.fluid_sources import LAWS, _abc_flow, _taylor_green


@pytest.mark.parametrize("key, expected", [
    ("hydro", ("(u·∇)uᵢ", "∂ᵢp", "Δuᵢ", "gᵢ*")),
    ("aero", ("(u·∇)uᵢ", "∂ᵢp", "Δuᵢ")),
    ("maxwell_e", ("(rot h)ᵢ",)), ("maxwell_h", ("(rot e)ᵢ",)),
    ("wave_forced", ("Δu", "f*")), ("wave_homogeneous", ("Δu",)),
    ("wave_heterogeneous", ("Δu", "(G+G²/4) Δu")),
])
def test_physical_response_and_published_support(key, expected):
    law = LAWS[key]
    x, w, y = law.generate(np.random.default_rng(16), 91)
    assert tuple(term for term, active in zip(law.terms, w != 0, strict=True) if active) == expected
    assert np.linalg.matrix_rank(x) == x.shape[1]
    np.testing.assert_allclose(x @ w, y, atol=1e-12)


@pytest.mark.parametrize("profile", [_taylor_green, _abc_flow])
def test_vortex_obeys_continuity_and_inviscid_momentum(profile):
    rng = np.random.default_rng(13)
    velocity, jacobian, grad_p_over_rho, _ = profile(rng, 60, rng.integers(1, 4, 60))
    np.testing.assert_allclose(jacobian.trace(axis1=1, axis2=2), 0., atol=1e-13)
    convection = np.einsum("ni,nji->nj", velocity, jacobian)
    np.testing.assert_allclose(convection + grad_p_over_rho, 0., atol=1e-13)


def test_gaussian_speed_in_squared_laplacian():
    # In the author's second medium the same c0² multiplies both pieces
    # after expanding c(x)²; the spatial correction is nonnegative.
    design, w, y = LAWS["wave_heterogeneous"].generate(np.random.default_rng(9), 128)
    np.testing.assert_equal(w[0], w[1])
    correction = design[:, 1] / design[:, 0]
    assert np.all((correction > 0) & (correction <= 1.25))
    np.testing.assert_allclose(y, w[0] * (1 + correction) * design[:, 0], atol=1e-12)


def test_alternative_structures_share_candidate_dictionaries():
    assert LAWS["hydro"].terms == LAWS["aero"].terms
    assert LAWS["wave_homogeneous"].terms == LAWS["wave_heterogeneous"].terms == LAWS["wave_forced"].terms
    assert LAWS["maxwell_e"].terms == LAWS["maxwell_h"].terms
