"""Tests for P2 analysis scripts using synthetic runs and predictions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

TARGET_CEILING = 5.00001


def _load_script(name: str) -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_record(
    results_root: Path,
    run_id: str,
    *,
    dataset: str,
    task: str,
    model: str,
    k: int,
    seed: int,
    parameters: int,
    metric_value: float,
) -> Path:
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True)
    if task == "classification":
        validation_metrics = {
            "roc_auc": metric_value,
            "macro_f1": 0.8,
            "log_loss": 0.3,
        }
        test_metrics = dict(validation_metrics)
    else:
        validation_metrics = {"rmse": metric_value, "mae": 0.3, "r2": 0.8}
        test_metrics = dict(validation_metrics)
    record = {
        "dataset": dataset,
        "task": task,
        "model": model,
        "seed": seed,
        "k": k,
        "status": "success",
        "training_seconds": 10.0 + k,
        "inference_seconds": 0.2 + 0.01 * k,
        "parameter_count": parameters,
        "peak_python_memory_bytes": 1000 + 100 * k,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    (run_dir / "result.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def _build_synthetic_runs(root: Path) -> None:
    for seed, offset in ((42, 0.0), (52, 0.01)):
        _write_record(
            root,
            f"adult_tabm_k1_seed{seed}",
            dataset="adult",
            task="classification",
            model="tabm",
            k=1,
            seed=seed,
            parameters=1000,
            metric_value=0.90 + offset,
        )
        _write_record(
            root,
            f"adult_tabm_k4_seed{seed}",
            dataset="adult",
            task="classification",
            model="tabm",
            k=4,
            seed=seed,
            parameters=1200,
            metric_value=0.91 + offset,
        )
    rng = np.random.default_rng(7)
    n_samples = 24
    labels = np.linspace(0.5, TARGET_CEILING, n_samples)
    labels[-1] = TARGET_CEILING
    for k in (4, 8, 16):
        run_id = f"california_housing_tabm_k{k}_seed42"
        run_dir = _write_record(
            root,
            run_id,
            dataset="california_housing",
            task="regression",
            model="tabm",
            k=k,
            seed=42,
            parameters=1000 + 100 * k,
            metric_value=0.5,
        )
        members = labels[:, None] + rng.normal(0.0, 0.4, size=(n_samples, k))
        ensemble = members.mean(axis=1)
        np.savez_compressed(
            run_dir / "predictions.npz",
            labels=labels,
            test_index=np.arange(n_samples, dtype=np.int64),
            ensemble_prediction=ensemble,
            member_outputs=members[:, :, None],
        )


def test_plot_analysis_outputs_all_curves_and_tables(tmp_path: Path) -> None:
    results_root = tmp_path / "runs"
    output_dir = tmp_path / "analysis"
    _build_synthetic_runs(results_root)
    module = _load_script("plot_analysis")
    outputs = module.generate_analysis(results_root, output_dir)
    assert not any("outputs" in Path(path).parts for path in outputs.values())
    expected = {
        "performance_by_k",
        "time_by_k",
        "resources_summary",
        "performance_vs_parameters",
        "classification_roc_auc_by_k",
        "regression_rmse_by_k",
        "training_time_by_k",
        "inference_time_by_k",
        "performance_vs_parameters_plot",
    }
    assert expected.issubset(outputs)
    assert all(Path(path).is_file() for path in outputs.values())

    performance = pd.read_csv(outputs["performance_by_k"])
    row = performance[
        (performance["dataset"] == "adult")
        & (performance["metric"] == "test_metrics_roc_auc")
        & (performance["k"] == 4)
    ].iloc[0]
    assert row["n_runs"] == 2
    assert row["value_mean"] == pytest.approx(0.915)
    assert set(str(row["run_ids"]).split(",")) == {
        "adult_tabm_k4_seed42",
        "adult_tabm_k4_seed52",
    }

    resources = pd.read_csv(outputs["resources_summary"])
    column_names = set(resources.columns)
    assert {
        "parameter_count_mean",
        "peak_python_memory_bytes_mean",
        "training_seconds_mean",
        "inference_seconds_mean",
        "run_ids",
    }.issubset(column_names)


def test_regression_error_analysis_handles_cap_and_high_price(tmp_path: Path) -> None:
    results_root = tmp_path / "runs"
    output_dir = tmp_path / "housing"
    _build_synthetic_runs(results_root)
    module = _load_script("regression_error_analysis")
    outputs = module.analyze_regression_errors(
        results_root,
        output_dir,
        seed=42,
        top_n=5,
        target_ceiling=TARGET_CEILING,
        high_price_threshold=3.0,
    )
    assert all(Path(path).is_file() for path in outputs.values())
    summary = pd.read_csv(outputs["summary"])
    primary = summary[summary["run_id"] == "california_housing_tabm_k16_seed42"].iloc[0]
    assert primary["target_ceiling"] == TARGET_CEILING
    assert primary["n_at_ceiling"] == 1
    assert primary["n_high_price"] > 0
    assert "heteroskedasticity_abs_residual_vs_prediction_spearman" in summary.columns
    assert "residual_std_ratio_high_low" in summary.columns

    high_errors = pd.read_csv(outputs["high_error_samples"])
    assert len(high_errors) == 5
    assert {
        "test_index",
        "actual",
        "predicted",
        "residual",
        "abs_residual",
        "at_target_ceiling",
        "high_price",
    }.issubset(high_errors.columns)
    assert high_errors["abs_residual"].is_monotonic_decreasing

    bins = pd.read_csv(outputs["residual_bins"])
    assert {"prediction_mean", "mean_residual", "std_residual", "rmse"}.issubset(
        bins.columns
    )


def test_member_diversity_pruning_and_metadata(tmp_path: Path) -> None:
    results_root = tmp_path / "runs"
    output_dir = tmp_path / "member-diversity"
    _build_synthetic_runs(results_root)
    module = _load_script("member_diversity_pruning")
    outputs = module.analyze_member_diversity(
        results_root,
        output_dir,
        prune_k=16,
        subset_draws=4,
        random_seed=42,
    )
    assert all(Path(path).is_file() for path in outputs.values())

    member_rmse = pd.read_csv(outputs["member_rmse"])
    k16_rows = member_rmse[
        member_rmse["run_id"] == "california_housing_tabm_k16_seed42"
    ]
    assert len(k16_rows) == 16
    assert int(k16_rows["is_best"].sum()) == 1

    ensemble = pd.read_csv(outputs["ensemble_vs_best_member"])
    row = ensemble[ensemble["run_id"] == "california_housing_tabm_k16_seed42"].iloc[0]
    assert row["split_used"] == "test"
    assert row["ensemble_gain_vs_best"] == pytest.approx(
        row["best_member_rmse"] - row["ensemble_rmse"]
    )

    pruning_summary = pd.read_csv(outputs["pruning_curve_summary"])
    assert set(pruning_summary["subset_size"]) == set(range(1, 17))
    key_points = pd.read_csv(outputs["pruning_key_points"])
    assert set(key_points["subset_size"]) == {4, 8, 16}

    metadata = json.loads(Path(outputs["metadata"]).read_text(encoding="utf-8"))
    assert metadata["validation_set_used"] is False
    assert metadata["split_used"] == "test"
    assert (output_dir / "correlations").is_dir()
