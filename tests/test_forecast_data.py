import re

import numpy as np
import pytest

from forecast_lab.data import LAWS, make_sample


@pytest.mark.parametrize("family", LAWS)
def test_graph_reproduces_source_response_and_paired_cut(family):
    sample = make_sample(family, seed=19, noise=0.)
    assert sample.x.shape == (128, len(LAWS[family].terms))
    assert np.isfinite(sample.x).all() and np.isfinite(sample.y).all()
    scale = max(np.sqrt(np.mean(sample.y**2)), 1e-14)
    np.testing.assert_allclose(sample.x @ sample.weights, sample.y, atol=1e-9*scale, rtol=1e-9)
    np.testing.assert_array_equal(sample.mask, sample.weights != 0)
    expected = sample.x.copy()
    expected[:, sample.intervention] = 0.
    np.testing.assert_array_equal(expected, sample.x_do)
    delta = -sample.weights[sample.intervention] * sample.x[:, sample.intervention]
    np.testing.assert_allclose(sample.y_do - sample.y, delta, atol=1e-12*scale, rtol=1e-10)


def test_all_eleven_topics_have_versioned_equations():
    assert {law.topic for law in LAWS.values()} == set(range(1, 12))
    for law in LAWS.values():
        assert re.search(r"github.com/[^/]+/[^/]+/blob/[0-9a-f]{40}/", law.source)
        assert law.formula and law.author
        assert len(law.terms) == len(set(law.terms))


def test_reproducibility_and_independent_realizations():
    sample = make_sample("euler", 42)
    repeat = make_sample("euler", 42)
    for field in ("x", "x_do", "y", "y_do", "mask", "weights"):
        np.testing.assert_array_equal(getattr(sample, field), getattr(repeat, field))
    assert not np.array_equal(sample.y, sample.x @ sample.weights)
    assert not np.array_equal(sample.x, make_sample("euler", 43).x)


def test_maxwell_of_vadim_uses_material_gradient_and_no_conductivity():
    for key, sign in (("tag_d", 1.), ("tag_h", -1.)):
        s = make_sample(key, 81, noise=0.)
        np.testing.assert_array_equal(s.weights, [sign, -sign, 0, 0, 0])
        np.testing.assert_allclose(s.y, sign*(s.x[:, 0]-s.x[:, 1]))
    mie = make_sample("sphere_mie", 81, noise=0.)
    dipole = make_sample("sphere_rayleigh", 81, noise=0.)
    np.testing.assert_array_equal(mie.mask, [True, True, False, False, False])
    np.testing.assert_array_equal(dipole.mask, [False, False, True, False, False])
