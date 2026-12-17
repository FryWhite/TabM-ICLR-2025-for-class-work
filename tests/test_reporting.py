"""Check that summary tables stay traceable to raw result.json runs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest


def _load_script(name: str) -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_run(
    results_root: Path,
    run_id: str,
    *,
    seed: int,
    roc_auc: float,
    training_seconds: float,
) -> None:
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True)
    record = {
        "dataset": "adult",
        "model": "tabm",
        "seed": seed,
        "k": 4,
        "status": "success",
        "task": "classification",
        "device_used": "cpu",
        "epochs_run": 10,
        "training_seconds": training_seconds,
        "inference_seconds": 0.25,
        "parameter_count": 1000,
        "peak_python_memory_bytes": 2048,
        "validation_metrics": {
            "roc_auc": roc_auc,
            "macro_f1": 0.8,
            "log_loss": 0.3,
        },
        "test_metrics": {
            "roc_auc": roc_auc,
            "macro_f1": 0.8,
            "log_loss": 0.3,
        },
    }
    (run_dir / "result.json").write_text(json.dumps(record), encoding="utf-8")


def _write_failed_run(results_root: Path) -> None:
    run_dir = results_root / "adult_tabm_k4_seed99"
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(
        json.dumps({"dataset": "adult", "status": "failed"}), encoding="utf-8"
    )


def test_aggregate_summary_traces_rows_to_raw_runs(tmp_path: Path) -> None:
    results_root = tmp_path / "runs"
    output_dir = tmp_path / "review"
    _write_run(
        results_root,
        "adult_tabm_k4_seed42",
        seed=42,
        roc_auc=0.8,
        training_seconds=10.0,
    )
    _write_run(
        results_root,
        "adult_tabm_k4_seed52",
        seed=52,
        roc_auc=1.0,
        training_seconds=14.0,
    )
    _write_failed_run(results_root)

    module = _load_script("aggregate_summary")
    outputs = module.aggregate_runs(results_root, output_dir)
    assert all(Path(path).is_file() for path in outputs.values())
    assert not any(str(path).startswith("outputs") for path in outputs.values())

    raw = pd.read_csv(outputs["all_runs"])
    assert set(raw["run_id"]) == {"adult_tabm_k4_seed42", "adult_tabm_k4_seed52"}
    assert set(raw["source_file"]) == {
        "adult_tabm_k4_seed42/result.json",
        "adult_tabm_k4_seed52/result.json",
    }
    row = raw[raw["run_id"] == "adult_tabm_k4_seed42"].iloc[0]
    assert row["test_metrics_roc_auc"] == 0.8
    assert row["training_seconds"] == 10.0

    main_table = pd.read_csv(outputs["main_table"])
    summary_row = main_table.iloc[0]
    assert summary_row["dataset"] == "adult"
    assert summary_row["model"] == "tabm"
    assert int(summary_row["k"]) == 4
    assert summary_row["test_metrics_roc_auc_mean"] == pytest.approx(0.9)
    assert summary_row["test_metrics_roc_auc_std"] == pytest.approx(
        np.std([0.8, 1.0], ddof=1)
    )
    assert int(summary_row["test_metrics_roc_auc_count"]) == 2
    assert set(str(summary_row["run_ids"]).split(",")) == {
        "adult_tabm_k4_seed42",
        "adult_tabm_k4_seed52",
    }


def test_efficiency_summary_traces_time_and_resources(tmp_path: Path) -> None:
    results_root = tmp_path / "runs"
    output_dir = tmp_path / "efficiency"
    _write_run(
        results_root,
        "adult_tabm_k4_seed42",
        seed=42,
        roc_auc=0.8,
        training_seconds=10.0,
    )
    _write_run(
        results_root,
        "adult_tabm_k4_seed52",
        seed=52,
        roc_auc=1.0,
        training_seconds=14.0,
    )
    module = _load_script("efficiency_summary")
    outputs = module.summarize_efficiency(results_root, output_dir)
    assert all(Path(path).is_file() for path in outputs.values())

    raw = pd.read_csv(outputs["efficiency_runs"])
    assert set(raw["source_file"]) == {
        "adult_tabm_k4_seed42/result.json",
        "adult_tabm_k4_seed52/result.json",
    }
    summary = pd.read_csv(outputs["efficiency_by_k"])
    summary_row = summary.iloc[0]
    assert summary_row["training_seconds_mean"] == pytest.approx(12.0)
    assert summary_row["parameter_count_mean"] == pytest.approx(1000.0)
    assert summary_row["peak_python_memory_bytes_mean"] == pytest.approx(2048.0)
    assert set(str(summary_row["run_ids"]).split(",")) == {
        "adult_tabm_k4_seed42",
        "adult_tabm_k4_seed52",
    }
    assert (output_dir / "time_by_k.png").is_file()
    assert (output_dir / "parameters_by_k.png").is_file()
    assert (output_dir / "peak_memory_by_k.png").is_file()
