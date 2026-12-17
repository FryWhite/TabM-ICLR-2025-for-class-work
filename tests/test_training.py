"""Minimal end-to-end checks for the frozen trainer using synthetic data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import tabm_course.training as training
from tabm_course.datasets import DatasetBundle
from tabm_course.training import ExperimentConfig, run_experiment


def _synthetic_bundle() -> DatasetBundle:
    generator = np.random.default_rng(0)
    features = pd.DataFrame(
        generator.normal(size=(48, 4)).astype(np.float32),
        columns=[f"f{index}" for index in range(4)],
    )
    labels = np.tile(np.array([0, 1], dtype=np.int64), 24)
    return DatasetBundle("synthetic", "classification", features, labels)


@pytest.mark.parametrize(("model", "k"), [("mlp", 1), ("tabm", 4)])
def test_tiny_end_to_end_member_shape(
    tmp_path, monkeypatch: pytest.MonkeyPatch, model: str, k: int
) -> None:
    monkeypatch.setattr(training, "load_dataset", lambda name: _synthetic_bundle())
    config = ExperimentConfig(
        dataset="synthetic",
        model=model,
        seed=42,
        k=k,
        batch_size=16,
        max_epochs=1,
        patience=1,
        device="cpu",
    )
    result_path = run_experiment(config, tmp_path)
    record = json.loads(result_path.read_text(encoding="utf-8"))
    assert record["status"] == "success"
    assert record["dataset"] == "synthetic"
    assert record["model"] == model
    assert record["k"] == k
    assert set(record["test_metrics"]) == {"roc_auc", "macro_f1", "log_loss"}
    assert record["n_test"] > 0
    with np.load(result_path.parent / "predictions.npz") as data:
        member_outputs = data["member_outputs"]
        assert member_outputs.shape == (record["n_test"], k, 2)
        logits = member_outputs.astype(float)
        shifted = logits - logits.max(axis=2, keepdims=True)
        probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=2, keepdims=True)
        np.testing.assert_allclose(
            data["ensemble_prediction"], probabilities.mean(axis=1), atol=1e-6
        )
