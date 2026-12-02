"""Labeled local experiments from the cited Lab 1 equations of the eleven topics."""
from dataclasses import dataclass

import numpy as np

from . import circuit_sources, em_sources, euler_sources, fluid_sources, material_sources


def _catalog():
    laws = {}
    for module in (fluid_sources, em_sources, circuit_sources, material_sources, euler_sources):
        if laws.keys() & module.LAWS.keys():
            raise ValueError(f"Duplicate equation IDs in {module.__name__}")
        laws.update(module.LAWS)
    return dict(sorted(laws.items(), key=lambda entry: entry[1].topic))


LAWS = _catalog()
FAMILIES = {key: law.title for key, law in LAWS.items()}


@dataclass(frozen=True)
class Sample:
    family: str
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    weights: np.ndarray
    x_do: np.ndarray
    y_do: np.ndarray
    intervention: int


def make_sample(family, seed, *, rows=128, noise=.06):
    """Prepare observation pairs, with one cut operator-to-output connection.

    The clean target is evaluated by the physical generator. Cutting column j
    subtracts that mechanism's contribution at the same state. The independent
    readout noises have the same scale in both conditions.
    """
    if rows < 1 or noise < 0:
        raise ValueError("Expected a positive row count and nonnegative noise")
    law = LAWS[family]
    rng = np.random.default_rng(seed)
    x, weights, response = law.generate(rng, rows)
    x, weights, response = map(np.asarray, (x, weights, response))
    if x.shape != (rows, len(law.terms)) or weights.shape != (len(law.terms),) or response.shape != (rows,):
        raise ValueError(f"Unexpected shapes from {family}")
    intervention = int(rng.integers(len(weights)))
    response_do = response - x[:, intervention] * weights[intervention]
    x_do = x.copy()
    x_do[:, intervention] = 0.
    scale = noise * np.sqrt(np.mean(response**2))
    y = response + rng.normal(0, scale, rows)
    y_do = response_do + rng.normal(0, scale, rows)
    return Sample(family, x, y, weights != 0, weights, x_do, y_do, intervention)
