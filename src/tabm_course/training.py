"""Unified baseline and TabM experiment runner."""

import copy
import hashlib
import json
import random
import shutil
import subprocess
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import train_test_split
from tabm import TabM
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from tabm_course.datasets import DatasetBundle, load_dataset
from tabm_course.ensemble import average_classification_logits, average_regression
from tabm_course.metrics import classification_metrics, regression_metrics
from tabm_course.preprocessing import build_preprocessor

ModelName = Literal["dummy", "hist_gradient_boosting", "mlp", "tabm"]


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    model: ModelName
    seed: int = 42
    k: int = 1
    batch_size: int = 256
    max_epochs: int = 50
    patience: int = 8
    learning_rate: float = 0.002
    max_samples: int | None = None
    device: str = "auto"


class CourseMLP(nn.Module):
    """Small MLP with the same output contract as a one-member TabM."""

    def __init__(self, n_features: int, d_out: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, d_out),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features).unsqueeze(1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _git_commit() -> str:
    if shutil.which("git") is None:
        return "unavailable"
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def _choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def _split(bundle: DatasetBundle, seed: int) -> tuple[Any, ...]:
    stratify = bundle.labels if bundle.task == "classification" else None
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        bundle.features,
        bundle.labels,
        test_size=0.2,
        random_state=seed,
        stratify=stratify,
    )
    stratify_train = y_train_val if bundle.task == "classification" else None
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.25,
        random_state=seed,
        stratify=stratify_train,
    )
    return x_train, x_validation, x_test, y_train, y_validation, y_test


def _metric(
    bundle: DatasetBundle, labels: NDArray[Any], prediction: NDArray[Any]
) -> dict[str, float]:
    if bundle.task == "classification":
        return classification_metrics(labels, prediction)
    return regression_metrics(labels, prediction)


def _score_for_early_stopping(task: str, metrics: dict[str, float]) -> float:
    return metrics["log_loss"] if task == "classification" else metrics["rmse"]


def _predict_torch(
    model: nn.Module, features: NDArray[np.float32], task: str, device: torch.device
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    model.eval()
    member_outputs: list[Tensor] = []
    with torch.inference_mode():
        for (batch,) in DataLoader(
            TensorDataset(torch.from_numpy(features)), batch_size=1024
        ):
            member_outputs.append(model(batch.to(device)).cpu())
    members = torch.cat(member_outputs)
    if task == "classification":
        ensemble = average_classification_logits(members)
    else:
        ensemble = average_regression(members)
    return ensemble.numpy(), members.numpy()


def _train_torch(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    x_train: NDArray[np.float32],
    y_train: NDArray[Any],
    x_validation: NDArray[np.float32],
    y_validation: NDArray[Any],
) -> tuple[nn.Module, int, torch.device]:
    device = _choose_device(config.device)
    d_out = int(np.max(y_train)) + 1 if bundle.task == "classification" else 1
    if config.model == "mlp":
        model: nn.Module = CourseMLP(x_train.shape[1], d_out)
        members = 1
    else:
        model = TabM.make(
            n_num_features=x_train.shape[1],
            cat_cardinalities=None,
            d_out=d_out,
            k=config.k,
        )
        members = config.k
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    x_tensor = torch.from_numpy(x_train)
    y_dtype = torch.long if bundle.task == "classification" else torch.float32
    y_tensor = torch.as_tensor(y_train, dtype=y_dtype)
    loader = DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    best_score = float("inf")
    best_state: dict[str, Tensor] | None = None
    stale_epochs = 0
    epochs_run = 0
    for epoch in range(config.max_epochs):
        model.train()
        for batch_features, batch_labels in loader:
            outputs = model(batch_features.to(device))
            if bundle.task == "classification":
                expanded = (
                    batch_labels[:, None].expand(-1, members).reshape(-1).to(device)
                )
                loss = nn.functional.cross_entropy(outputs.flatten(0, 1), expanded)
            else:
                targets = batch_labels[:, None, None].expand(-1, members, 1).to(device)
                loss = nn.functional.mse_loss(outputs, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        epochs_run = epoch + 1
        validation_prediction, _ = _predict_torch(
            model, x_validation, bundle.task, device
        )
        score = _score_for_early_stopping(
            bundle.task, _metric(bundle, y_validation, validation_prediction)
        )
        if score < best_score - 1e-6:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    return model, epochs_run, device


def run_experiment(config: ExperimentConfig, output_root: Path) -> Path:
    """Run one traceable experiment and save metrics plus raw predictions."""
    seed_everything(config.seed)
    bundle = load_dataset(config.dataset)
    if config.max_samples is not None and config.max_samples < len(bundle.features):
        generator = np.random.default_rng(42)
        selected = generator.choice(
            len(bundle.features), config.max_samples, replace=False
        )
        bundle = DatasetBundle(
            bundle.name,
            bundle.task,
            bundle.features.iloc[selected].reset_index(drop=True),
            bundle.labels[selected],
        )
    x_train, x_validation, x_test, y_train, y_validation, y_test = _split(bundle, 42)
    preprocessor = build_preprocessor(x_train)
    x_train_array = preprocessor.fit_transform(x_train).astype(np.float32)
    x_validation_array = preprocessor.transform(x_validation).astype(np.float32)
    x_test_array = preprocessor.transform(x_test).astype(np.float32)
    run_name = f"{config.dataset}_{config.model}_k{config.k}_seed{config.seed}"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tracemalloc.start()
    epochs_run = 0
    members: NDArray[np.float32] | None = None
    device_name = "cpu"
    if config.model in {"dummy", "hist_gradient_boosting"}:
        if bundle.task == "classification":
            model = (
                DummyClassifier(strategy="prior")
                if config.model == "dummy"
                else HistGradientBoostingClassifier(random_state=config.seed)
            )
        else:
            model = (
                DummyRegressor(strategy="mean")
                if config.model == "dummy"
                else HistGradientBoostingRegressor(random_state=config.seed)
            )
        model.fit(x_train_array, y_train)
        training_seconds = time.perf_counter() - started
        validation_prediction = (
            model.predict_proba(x_validation_array)
            if bundle.task == "classification"
            else model.predict(x_validation_array)
        )
        inference_started = time.perf_counter()
        test_prediction = (
            model.predict_proba(x_test_array)
            if bundle.task == "classification"
            else model.predict(x_test_array)
        )
        inference_seconds = time.perf_counter() - inference_started
        parameter_count = 0
    else:
        model, epochs_run, device = _train_torch(
            bundle,
            config,
            x_train_array,
            y_train,
            x_validation_array,
            y_validation,
        )
        training_seconds = time.perf_counter() - started
        device_name = str(device)
        validation_prediction, _ = _predict_torch(
            model, x_validation_array, bundle.task, device
        )
        inference_started = time.perf_counter()
        test_prediction, members = _predict_torch(
            model, x_test_array, bundle.task, device
        )
        inference_seconds = time.perf_counter() - inference_started
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        torch.save(model.state_dict(), run_dir / "best_model.pt")
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result = {
        **asdict(config),
        "task": bundle.task,
        "split_identifier": hashlib.sha256(
            np.concatenate([x_train.index, x_validation.index, x_test.index])
            .astype("<i8")
            .tobytes()
        ).hexdigest(),
        "git_commit": _git_commit(),
        "device_used": device_name,
        "n_train": len(y_train),
        "n_validation": len(y_validation),
        "n_test": len(y_test),
        "n_features_after_preprocessing": x_train_array.shape[1],
        "epochs_run": epochs_run,
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "parameter_count": parameter_count,
        "peak_python_memory_bytes": peak_memory,
        "validation_metrics": _metric(bundle, y_validation, validation_prediction),
        "test_metrics": _metric(bundle, y_test, test_prediction),
        "status": "success",
        "error_message": None,
    }
    save_values: dict[str, Any] = {
        "labels": y_test,
        "test_index": x_test.index.to_numpy(),
        "ensemble_prediction": test_prediction,
    }
    if members is not None:
        save_values["member_outputs"] = members
    np.savez_compressed(run_dir / "predictions.npz", **save_values)
    pending = run_dir / "result.tmp"
    pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending.replace(run_dir / "result.json")
    return run_dir / "result.json"
