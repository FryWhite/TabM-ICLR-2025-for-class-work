import torch

from tabm_course.ensemble import average_classification_logits, average_regression


def test_classification_averages_member_probabilities() -> None:
    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    probabilities = average_classification_logits(logits)
    assert probabilities.shape == (1, 2)
    assert torch.allclose(probabilities, torch.tensor([[0.5, 0.5]]))


def test_regression_averages_member_predictions() -> None:
    predictions = torch.tensor([[[1.0], [3.0], [5.0]]])
    averaged = average_regression(predictions)
    assert averaged.shape == (1,)
    assert torch.allclose(averaged, torch.tensor([3.0]))


def test_ensemble_rejects_missing_member_dimension() -> None:
    logits = torch.zeros(4, 2)
    try:
        average_classification_logits(logits)
    except ValueError as exc:
        assert "(batch, members, outputs)" in str(exc)
    else:
        raise AssertionError("Expected ValueError for a two-dimensional tensor")
