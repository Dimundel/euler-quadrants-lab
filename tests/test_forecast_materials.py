import numpy as np
import pytest

from forecast_lab.material_sources import LAWS, OGDEN_POWERS, energy_columns


@pytest.mark.parametrize("law", LAWS.values(), ids=LAWS.keys())
def test_material_operators_reproduce_clean_source_balance(law):
    x, weights, response = law.generate(np.random.default_rng(128), 180)
    assert x.shape == (180, len(law.terms))
    assert np.isfinite(x).all()
    assert np.linalg.matrix_rank(x) == len(law.terms)
    assert np.any(weights == 0) and np.any(weights != 0)
    np.testing.assert_allclose(x @ weights, response, rtol=2e-10, atol=1e-10)


def test_energy_invariants_for_uniform_dilation_and_uniaxial_loading():
    # Uniform dilation costs only volumetric energy. A volume-preserving
    # uniaxial extension (diagonal F) has analytical I1 and principal stretches.
    stretch = 1.6
    f = [[1.1, 1.1, 1.1], [stretch, stretch**-.5, stretch**-.5]]
    x = energy_columns(np.array(f), True)
    np.testing.assert_allclose(x[0], [0, 0, 0, 0, 0, 0, (1.1**3 - 1)**2], atol=1e-12)
    d = stretch**2 + 2/stretch - 3
    expected = [d, d**2, d**3, *[stretch**a + 2*stretch**(-a/2) - 3 for a in OGDEN_POWERS],
                stretch**-2 + 2*stretch - 3, 0]
    np.testing.assert_allclose(x[1], expected, atol=1e-12)


def test_original_energy_variants_share_candidate_graph():
    for suffix in ("", "_volume"):
        for n in (1, 2, 3):
            law = LAWS[f"yeoh{n}{suffix}"]
            _, w, _ = law.generate(np.random.default_rng(42), 32)
            expected = set(range(n)) | ({6} if suffix else set())
            assert set(np.flatnonzero(w)) == expected
            assert law.terms == LAWS[f"yeoh1{suffix}"].terms
    assert LAWS["ogden2"].terms == LAWS["yeoh1"].terms
    _, w, _ = LAWS["ogden2"].generate(np.random.default_rng(42), 32)
    assert set(np.flatnonzero(w)) == {3, 4}


def test_damping_and_source_are_separate_switches_in_both_balances():
    for kind in ("wave", "heat"):
        for loss in (False, True):
            for source in (False, True):
                key = f"{kind}_" + ("loss" if loss else "ideal") + ("_driven" if source else "_free")
                law = LAWS[key]
                _, w, _ = law.generate(np.random.default_rng(25), 32)
                assert w[0] > 0
                assert (w[1] < 0) == loss
                assert w[2] == float(source)
                assert np.all(w[3:] == 0)


def test_acoustic_pressure_and_two_material_velocity_laws():
    rng = np.random.default_rng(23)
    x, w, dp = LAWS["acoustic_pressure"].generate(rng, 200)
    np.testing.assert_array_equal(w, [-1, -1, 0, 0, 0])
    np.testing.assert_allclose(dp, -x[:, 0] - x[:, 1])
    x, w, du = LAWS["acoustic_velocity"].generate(rng, 200)
    np.testing.assert_array_equal(w, [-1, 0, 0, 0, 0])
    # The unweighted directional pressure gradient is the last candidate.
    density = np.round(-x[:, -1] / du).astype(int)
    np.testing.assert_array_equal(np.unique(density), [3, 1_000_003])
