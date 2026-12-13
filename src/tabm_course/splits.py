"""Reproducible train, validation, and test split helpers."""

import numpy as np
from numpy.typing import NDArray


def make_split_indices(
    n_samples: int,
    *,
    seed: int,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> dict[str, NDArray[np.int64]]:
    """Create disjoint random indices covering every sample exactly once."""
    if n_samples < 3:
        raise ValueError("n_samples must contain at least 3 samples")
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("validation_fraction and test_fraction must be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be below 1")
    generator = np.random.default_rng(seed)
    indices = generator.permutation(n_samples).astype(np.int64)
    n_test = max(1, round(n_samples * test_fraction))
    n_validation = max(1, round(n_samples * validation_fraction))
    n_train = n_samples - n_test - n_validation
    if n_train < 1:
        raise ValueError("split fractions leave no training samples")
    return {
        "train": indices[:n_train],
        "validation": indices[n_train : n_train + n_validation],
        "test": indices[n_train + n_validation :],
    }
