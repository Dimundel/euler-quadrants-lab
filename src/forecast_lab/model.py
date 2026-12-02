"""Predict the terms of a physical balance from paired observational and intervention data."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


RIDGE = 1e-3
SPARSITY = 0.02
INTERVENTION = 0.5
WEIGHT_DECAY = 0.002
WIDTH = 8
FEATURES = (
    "marginal_alignment", "joint_ridge_effect", "observed_ridge_effect",
    "deletion_cost_do", "response_change_alignment",
)


def _rms(a, axis=0):
    return np.sqrt(np.mean(a * a, axis=axis))


def _design(sample):
    x, x_do = (np.asarray(a, dtype=float) for a in (sample.x, sample.x_do))
    y, y_do = (np.asarray(a, dtype=float) for a in (sample.y, sample.y_do))
    if (x.ndim != 2 or min(x.shape) < 1 or x.shape != x_do.shape
            or y.shape != (len(x),) or y.shape != y_do.shape):
        raise ValueError("Expected paired (n, k) designs and (n,) responses")
    if not all(np.isfinite(a).all() for a in (x, x_do, y, y_do)):
        raise ValueError("Non-finite entries in measurements")
    # Keep the physical zero of the equation. Scaling is shared by the two regimes.
    x_scale = _rms(np.vstack((x, x_do)))
    x_scale[x_scale == 0] = 1
    y_scale = float(_rms(np.r_[y, y_do])) or 1.0
    return x / x_scale, y / y_scale, x_do / x_scale, y_do / y_scale


def _ridge(x, y):
    gram = x.T @ x / len(x)
    return np.linalg.solve(gram + RIDGE * np.eye(len(gram)), x.T @ y / len(y))


def baseline_scores(sample):
    """Ridge on both regimes. Threshold a/(1+a), with a the absolute scaled weight."""
    x, y, x_do, y_do = _design(sample)
    size = abs(_ridge(np.vstack((x, x_do)), np.r_[y, y_do]))
    return size / (1 + size)


@dataclass
class _Graph:
    features: np.ndarray
    adjacency: np.ndarray
    change_gram: np.ndarray
    change_cross: np.ndarray
    change_energy: float


def _graph(sample):
    x, y, x_do, y_do = _design(sample)
    joint = np.vstack((x, x_do))
    target = np.r_[y, y_do]
    weights = _ridge(joint, target)

    # Each column j of deleted_weights is the observational refit with w_j = 0.
    # Constrained quadratic minimization gives all k refits from one inverse.
    k = x.shape[1]
    covariance = np.linalg.solve(x.T @ x / len(x) + RIDGE * np.eye(k), np.eye(k))
    observed_weights = covariance @ (x.T @ y / len(x))
    deleted_weights = observed_weights[:, None] - covariance * (observed_weights / covariance.diagonal())
    deleted_mse = np.mean((x_do @ deleted_weights - y_do[:, None]) ** 2, axis=0)
    deletion_cost = deleted_mse - np.mean((x_do @ observed_weights - y_do) ** 2)

    dx, dy = x_do - x, y_do - y
    # Compress large effects while still resolving small, statistically useful changes.
    align = joint.T @ target / len(joint)
    change_align = dx.T @ dy / len(dx)
    features = np.column_stack((
        abs(align), np.log1p(20 * abs(weights)), np.log1p(20 * abs(observed_weights)),
        np.sign(deletion_cost) * np.log1p(20 * np.sqrt(abs(deletion_cost))),
        np.log1p(20 * abs(change_align)),
    ))
    # Nodes are candidate terms. An edge represents the squared cosine between
    # two measured columns, and connects terms that may explain overlapping signal.
    adjacency = (joint.T @ joint / len(joint)) ** 2
    np.fill_diagonal(adjacency, 0)
    degree = adjacency.sum(axis=1, keepdims=True)
    adjacency = np.divide(adjacency, degree, out=np.zeros_like(adjacency), where=degree > 1e-12)
    change = dx * weights
    return _Graph(features, adjacency, change.T @ change / len(dx),
                  change.T @ dy / len(dx), float(np.mean(dy ** 2)))


@dataclass
class GraphModel:
    center: np.ndarray
    scale: np.ndarray
    parameters: np.ndarray


def _unpack(parameters):
    dim = 2 * len(FEATURES)
    hidden, bias, own, neighbors, output_bias = np.split(
        parameters, [dim * WIDTH, (dim + 1) * WIDTH, (dim + 2) * WIDTH, (dim + 3) * WIDTH]
    )
    return hidden.reshape(dim, WIDTH), bias, own, neighbors, output_bias


def _inputs(features, adjacency, model):
    z = np.clip((features - model.center) / model.scale, -8, 8)
    return np.concatenate((z, adjacency @ z), axis=-1)


def _forward(inputs, adjacency, parameters):
    transform, bias, own, neighbors, output_bias = _unpack(parameters)
    hidden = np.tanh(inputs @ transform + bias)
    messages = adjacency @ hidden
    logits = hidden @ own + messages @ neighbors + output_bias
    return logits, hidden, messages


def predict_proba(model, sample):
    """Return one term-to-response probability per column, using only observations."""
    graph = _graph(sample)
    inputs = _inputs(graph.features, graph.adjacency, model)
    logits, _, _ = _forward(inputs, graph.adjacency, model.parameters)
    return expit(logits)


def _objective(parameters, batches, n_graphs):
    loss = 0.0
    gradient = np.zeros_like(parameters)
    _, _, own, neighbors, _ = _unpack(parameters)
    for inputs, adjacency, masks, gram, cross, energy in batches:
        logits, hidden, messages = _forward(inputs, adjacency, parameters)
        p = expit(logits)
        k = masks.shape[1]
        # Every sample has the same weight, even for different dictionary sizes.
        loss += (np.logaddexp(0, logits) - masks * logits + SPARSITY * p).sum() / k
        # MSE of paired response changes: ||dy - dx @ (weights * p)||² / n.
        gram_p = (gram @ p[..., None])[..., 0]
        loss += INTERVENTION * ((gram_p * p - 2 * cross * p).sum() + energy.sum())
        dp = SPARSITY / k + 2 * INTERVENTION * (gram_p - cross)
        dlogit = (p - masks) / k + dp * p * (1 - p)
        dh = (dlogit[..., None] * own
              + (adjacency.swapaxes(1, 2) @ dlogit[..., None]) * neighbors)
        dh *= 1 - hidden ** 2
        gradient += np.concatenate((
            np.einsum("nkf,nkh->fh", inputs, dh).ravel(), dh.sum(axis=(0, 1)),
            np.einsum("nk,nkh->h", dlogit, hidden), np.einsum("nk,nkh->h", dlogit, messages),
            [dlogit.sum()],
        ))
    loss = loss / n_graphs + 0.5 * WEIGHT_DECAY * (parameters @ parameters)
    gradient = gradient / n_graphs + WEIGHT_DECAY * parameters
    return loss, gradient


def fit_model(samples, seed=7):
    """Fit shared message and readout weights with full-batch L-BFGS."""
    samples = list(samples)
    if not samples:
        raise ValueError("Need at least one labeled training sample")
    graphs = [_graph(sample) for sample in samples]
    values = np.vstack([graph.features for graph in graphs])
    n_params = (2 * len(FEATURES) + 3) * WIDTH + 1
    model = GraphModel(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6),
                       np.random.default_rng(seed).normal(scale=0.1, size=n_params))
    grouped = {}
    for sample, graph in zip(samples, graphs, strict=True):
        mask = np.asarray(sample.mask, dtype=float)
        if mask.shape != (len(graph.features),) or not np.isin(mask, [0, 1]).all():
            raise ValueError("Training labels must be binary masks, one entry per term")
        inputs = _inputs(graph.features, graph.adjacency, model)
        grouped.setdefault(len(mask), []).append((
            inputs, graph.adjacency, mask, graph.change_gram, graph.change_cross, graph.change_energy,
        ))
    batches = [tuple(np.stack(column) for column in zip(*rows, strict=True)) for rows in grouped.values()]
    result = minimize(_objective, model.parameters, args=(batches, len(samples)), method="L-BFGS-B",
                      jac=True, options={"maxiter": 600, "ftol": 1e-8, "gtol": 1e-5})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Training failed: {result.message}")
    model.parameters = result.x
    return model


def save_model(model, path):
    np.savez(path, center=model.center, scale=model.scale, parameters=model.parameters)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        return GraphModel(data["center"], data["scale"], data["parameters"])
