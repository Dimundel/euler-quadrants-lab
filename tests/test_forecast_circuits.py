import numpy as np
import pytest

from forecast_lab.circuit_sources import ALPHA, BETA, G, LAWS, OMEGA_REF


@pytest.mark.parametrize("key", LAWS)
def test_candidate_library_recovers_source_rhs(key):
    law = LAWS[key]
    x, w, y = law.generate(np.random.default_rng(128), 257)
    assert x.shape == (257, len(law.terms))
    assert np.linalg.matrix_rank(x) == len(w)
    np.testing.assert_allclose(x @ w, y, atol=1e-12)


@pytest.mark.parametrize("key", ["rlc", "fractional_rlc"])
def test_rlc_complex_impedance_and_shared_probe(key):
    law = LAWS[key]
    x, w, y = law.generate(np.random.default_rng(17), 96)
    # Recover independently measured current phase and physical frequency from
    # the first three columns, then evaluate the original complex impedance.
    omega = OMEGA_REF * np.sqrt(-x[:, 1] / x[:, 2])
    current = x[:, 0] + 1j * x[:, 2] * omega / OMEGA_REF
    np.testing.assert_allclose(abs(current), 1.0)
    if key == "rlc":
        resistance, inductance, inverse_c = w[0], w[1] / OMEGA_REF, w[2] * OMEGA_REF
        z = resistance + 1j * omega * inductance + inverse_c / (1j * omega)
    else:
        inductance = w[3] / OMEGA_REF ** BETA
        inverse_q = w[4] * OMEGA_REF ** ALPHA
        z = w[0] + inductance * (1j * omega) ** BETA + inverse_q / (1j * omega) ** ALPHA
    np.testing.assert_allclose((current * z).real, y)
    other = "rlc" if key == "fractional_rlc" else "fractional_rlc"
    other_x, other_w, _ = LAWS[other].generate(np.random.default_rng(17), 96)
    np.testing.assert_array_equal(x, other_x)
    assert not np.array_equal(w != 0, other_w != 0)


def test_pendulum_and_damped_cart_differ_in_restoring_force():
    x, w, y_pendulum = LAWS["pendulum"].generate(np.random.default_rng(11), 200)
    _, w_cart, y_cart = LAWS["spring"].generate(np.random.default_rng(11), 200)
    stiffness = -w_cart[0]
    damping = -w_cart[2]
    np.testing.assert_allclose(y_pendulum, -stiffness * np.sin(x[:, 0]) - damping * x[:, 2])
    np.testing.assert_allclose(y_cart, -stiffness * x[:, 0] - damping * x[:, 2])
    assert w[0] == w_cart[1] == 0


def test_wilberforce_without_coupling_removes_both_cross_terms():
    for key, coupled in [("wilberforce", True), ("uncoupled_wilberforce", False)]:
        x, w, y = LAWS[key].generate(np.random.default_rng(22), 128)
        assert np.all(w[2:4] < 0) if coupled else np.all(w[2:4] == 0)
        # Selector-gated positions are disjoint between vertical/angular outputs.
        np.testing.assert_array_equal(x[:, 0] * x[:, 1], np.zeros(len(y)))
        single = np.where(x[:, 1] == 0, w[0] * x[:, 0] + w[2] * x[:, 2],
                         w[1] * x[:, 1] + w[3] * x[:, 3])
        np.testing.assert_allclose(y, single + w[4] * x[:, 4])


def test_elastic_pendulum_has_gravity_and_extension_in_the_full_balance():
    x, w, y = LAWS["elastic_pendulum"].generate(np.random.default_rng(15), 200)
    omega2 = -w[0]
    natural_length = w[1] / omega2
    radius = x[:, 0] / x[:, 1]
    expected = -omega2 * (1 - natural_length / radius) * x[:, 0] + w[2] * x[:, 2] - G * x[:, 3]
    np.testing.assert_allclose(y, expected)
