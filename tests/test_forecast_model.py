from types import SimpleNamespace

import numpy as np

from forecast_lab import model as gnn


def sample(seed, k):
    rng = np.random.default_rng(seed)
    weights = np.zeros(k)
    weights[seed % k] = rng.choice([-1.0, 1.0])
    x = rng.normal(size=(64, k))
    x_do = x.copy()
    x_do[:, (seed + 1) % k] = 0.0
    y = x @ weights + 0.02 * rng.normal(size=len(x))
    y_do = x_do @ weights + 0.02 * rng.normal(size=len(x))
    return SimpleNamespace(x=x, y=y, x_do=x_do, y_do=y_do, mask=weights != 0)


def test_predict_without_labels_and_under_relabeling(tmp_path):
    model = gnn.fit_model([sample(i, k) for k in (3, 5) for i in range(10)])
    example = sample(43, 4)
    expected = example.mask.copy()
    del example.mask
    p = gnn.predict_proba(model, example)
    np.testing.assert_array_equal(p >= 0.5, expected)
    assert np.argmax(gnn.baseline_scores(example)) == np.argmax(expected)

    perm = [3, 1, 0, 2]
    example.x = example.x[:, perm]
    example.x_do = example.x_do[:, perm]
    np.testing.assert_allclose(gnn.predict_proba(model, example), p[perm], atol=1e-10)
    path = tmp_path / "weights.npz"
    gnn.save_model(model, path)
    np.testing.assert_allclose(gnn.predict_proba(gnn.load_model(path), example), p[perm])


def test_message_and_intervention_gradients():
    example = sample(0, 4)
    example.x_do[:, 0] = 0.0
    example.y_do[:] = 0.0
    graph = gnn._graph(example)
    values = np.c_[graph.features, graph.adjacency @ graph.features]
    rng = np.random.default_rng(42)
    parameters = rng.normal(scale=0.1, size=(2 * len(gnn.FEATURES) + 3) * gnn.WIDTH + 1)
    batch = [np.asarray(a)[None] for a in (
        values, graph.adjacency, example.mask, graph.change_gram, graph.change_cross, graph.change_energy,
    )]
    _, gradient = gnn._objective(parameters, [batch], 1)
    direction = rng.normal(size=len(parameters))
    eps = 1e-6
    plus = gnn._objective(parameters + eps * direction, [batch], 1)[0]
    minus = gnn._objective(parameters - eps * direction, [batch], 1)[0]
    np.testing.assert_allclose(gradient @ direction, (plus - minus) / (2 * eps), atol=1e-8)
