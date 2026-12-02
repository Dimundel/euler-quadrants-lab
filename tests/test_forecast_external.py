"""Проверка осей и знаков внешнего баланса при точном плоском переносе."""
import numpy as np

from forecast_lab import experiment
from forecast_lab.euler_sources import MASS_TERMS


def test_well_continuity_for_a_translated_plane(monkeypatch):
    x = np.linspace(0, 1, 9)
    y = np.linspace(-1, 1, 11)
    t = np.array([0, .015, .03, .06, .09, .12, .15])
    u, v = 1.5, -.8
    # Разные длины осей и ненулевой поперечный поток выявляют их перестановку.
    rho = 3 + .4 * (x[None, :, None] - u * t[:, None, None]) + .7 * (y - v * t[:, None, None])
    fields = np.stack((rho, rho * u, rho * v), axis=-1)
    monkeypatch.setattr(experiment, "load_well_sample",
                        lambda _: {"x": x, "y": y, "time": t, "conserved": fields, "pressure": np.ones_like(rho)})
    scores = np.array([term in {"u·∇ρ", "ρ div u"} for term in MASS_TERMS], dtype=float)
    monkeypatch.setattr(experiment, "predict_proba", lambda model, sample: scores)
    monkeypatch.setattr(experiment, "baseline_scores", lambda sample: scores)
    result = experiment.external_euler(None, {"gnn": .5, "ridge": .5}, None)
    assert result["reference_error"] < 1e-12
    assert result["flux_error"] < 1e-12
    assert result["gnn"]["error"] < 1e-12
