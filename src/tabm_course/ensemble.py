"""TabM member aggregation rules."""

from torch import Tensor


def _validate_member_tensor(values: Tensor) -> None:
    if values.ndim != 3:
        raise ValueError("expected shape (batch, members, outputs)")


def average_classification_logits(logits: Tensor) -> Tensor:
    """Convert each member's logits to probabilities, then average members."""
    _validate_member_tensor(logits)
    return logits.softmax(dim=-1).mean(dim=1)


def average_regression(predictions: Tensor) -> Tensor:
    """Average member predictions for a single-output regression task."""
    _validate_member_tensor(predictions)
    if predictions.shape[-1] != 1:
        raise ValueError("regression expects one output per member")
    return predictions.mean(dim=1).squeeze(-1)
