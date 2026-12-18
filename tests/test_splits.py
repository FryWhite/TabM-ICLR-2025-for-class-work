import numpy as np

from tabm_course.splits import make_split_indices


def test_split_indices_are_reproducible_and_disjoint() -> None:
    first = make_split_indices(100, seed=42, validation_fraction=0.2)
    second = make_split_indices(100, seed=42, validation_fraction=0.2)
    assert all(np.array_equal(first[name], second[name]) for name in first)
    assert set(first["train"]).isdisjoint(first["validation"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["validation"]).isdisjoint(first["test"])
    assert sum(len(values) for values in first.values()) == 100


def test_split_indices_reject_too_few_samples() -> None:
    try:
        make_split_indices(2, seed=42, validation_fraction=0.2)
    except ValueError as exc:
        assert "at least 3" in str(exc)
    else:
        raise AssertionError("Expected ValueError for fewer than three samples")
