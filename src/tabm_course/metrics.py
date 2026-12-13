"""Metric definitions shared by all experiments."""

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def classification_metrics(
    labels: NDArray[np.integer], probabilities: NDArray[np.floating]
) -> dict[str, float]:
    """Return ROC-AUC, macro-F1, and log loss from class probabilities."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or len(labels) != len(probabilities):
        raise ValueError("probabilities must have shape (samples, classes)")
    predictions = probabilities.argmax(axis=1)
    if probabilities.shape[1] == 2:
        auc = roc_auc_score(labels, probabilities[:, 1])
    else:
        auc = roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")
    return {
        "roc_auc": float(auc),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "log_loss": float(log_loss(labels, probabilities)),
    }


def regression_metrics(
    labels: NDArray[np.floating], predictions: NDArray[np.floating]
) -> dict[str, float]:
    """Return root mean squared error, mean absolute error, and R-squared."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    return {
        "rmse": float(np.sqrt(mean_squared_error(labels, predictions))),
        "mae": float(mean_absolute_error(labels, predictions)),
        "r2": float(r2_score(labels, predictions)),
    }
