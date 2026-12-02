"""One supervised structure-selection problem, linked to the equation in Lab 1."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Law:
    topic: int
    author: str
    title: str
    formula: str
    source: str
    notes: str
    terms: tuple[str, ...]
    generate: Callable[[np.random.Generator, int], tuple[np.ndarray, np.ndarray, np.ndarray]]
