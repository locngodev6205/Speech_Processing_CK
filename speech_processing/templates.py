"""Euclidean matching shared by the FFT and MFCC recognizers."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


VOWELS = ("a", "e", "i", "o", "u")


def nearest_template(
    vector: NDArray[np.float64], templates: NDArray[np.float64], labels: Sequence[str]
) -> tuple[str, NDArray[np.float64]]:
    """Return the first nearest template's label and all distances in label order."""
    if vector.ndim != 1 or len(labels) == 0 or templates.shape != (len(labels), vector.size):
        raise ValueError("Expected one non-empty set of labelled templates and a matching vector")
    distances = np.sqrt(np.sum((templates - vector) ** 2, axis=1))
    return labels[int(np.argmin(distances))], distances
