import numpy as np
import pytest

from tabm_course.metrics import classification_metrics, regression_metrics


def test_binary_classification_metrics_match_hand_calculation() -> None:
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.1, 0.9]])
    result = classification_metrics(labels, probabilities)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["macro_f1"] == pytest.approx(1.0)
    assert result["log_loss"] == pytest.approx(0.23617255)


def test_regression_metrics_match_hand_calculation() -> None:
    labels = np.array([1.0, 2.0, 3.0])
    predictions = np.array([1.0, 2.0, 4.0])
    result = regression_metrics(labels, predictions)
    assert result["rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert result["mae"] == pytest.approx(1 / 3)
    assert result["r2"] == pytest.approx(0.5)
