"""Generate analysis plots and summary tables from raw result.json records.

Produces performance-k curves (classification ROC-AUC, regression RMSE),
training/inference time-k curves, performance-vs-parameter curves, and a
peak-memory/parameter summary table. Writes only to results/ or --output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PRIMARY_METRICS = {
    "classification": "test_metrics_roc_auc",
    "regression": "test_metrics_rmse",
}
TIME_METRICS = ("training_seconds", "inference_seconds")
RESOURCE_METRICS = (
    "training_seconds",
    "inference_seconds",
    "parameter_count",
    "peak_python_memory_bytes",
)


def _ensure_not_outputs(output_dir: Path) -> None:
    if "outputs" in output_dir.parts:
        raise ValueError("Analysis outputs must not be written under outputs/")


def load_analysis_records(results_root: Path) -> pd.DataFrame:
    """Load successful result.json records into a flat table with run IDs."""
    if not results_root.is_dir():
        raise ValueError(f"Results directory does not exist: {results_root}")
    rows: list[dict[str, Any]] = []
    for path in sorted(results_root.glob("*/result.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "success":
            continue
        row: dict[str, Any] = {
            key: value for key, value in record.items() if not isinstance(value, dict)
        }
        row["run_id"] = path.parent.name
        row["source_file"] = path.relative_to(results_root).as_posix()
        for split in ("validation_metrics", "test_metrics"):
            metrics = record.get(split, {})
            if not isinstance(metrics, dict):
                raise ValueError(f"Invalid {split} in {path}")
            for metric, value in metrics.items():
                row[f"{split}_{metric}"] = value
        rows.append(row)
    if not rows:
        raise ValueError(f"No successful result.json files found under {results_root}")
    frame = pd.DataFrame(rows)
    if "task" not in frame:
        frame["task"] = (
            frame["dataset"]
            .map({"adult": "classification", "covertype": "classification"})
            .fillna("regression")
        )
    return frame.sort_values(["dataset", "model", "k", "seed"]).reset_index(drop=True)


def _grouped_long_stats(
    frame: pd.DataFrame, columns: list[str], metric_name: str
) -> pd.DataFrame:
    group_columns = ["dataset", "task", "model", "k"]
    grouped = frame.groupby(group_columns, dropna=False)
    pieces: list[pd.DataFrame] = []
    for column in columns:
        if column not in frame.columns:
            continue
        stats = grouped[column].agg(["mean", "std", "count"]).reset_index()
        stats["metric"] = column
        stats["value_mean"] = stats.pop("mean")
        stats["value_std"] = stats.pop("std")
        stats["n_runs"] = stats.pop("count")
        run_ids = (
            grouped["run_id"]
            .agg(lambda values: ",".join(values))
            .reset_index(drop=True)
        )
        stats["run_ids"] = run_ids
        pieces.append(stats)
    if not pieces:
        raise ValueError(f"No columns available for {metric_name}")
    return pd.concat(pieces, ignore_index=True)


def _resources_summary(frame: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["dataset", "task", "model", "k"]
    grouped = frame.groupby(group_columns, dropna=False)
    available = [column for column in RESOURCE_METRICS if column in frame.columns]
    pieces: list[pd.DataFrame] = []
    for stat in ("mean", "std"):
        piece = grouped[available].agg(stat)
        piece.columns = [f"{column}_{stat}" for column in available]
        pieces.append(piece)
    result = pd.concat(pieces, axis=1).reset_index()
    result["n_runs"] = grouped.size().to_numpy()
    result["run_ids"] = (
        grouped["run_id"].agg(lambda values: ",".join(values)).to_numpy()
    )
    return result


def _plot_task_metric_by_k(frame: pd.DataFrame, task: str, output_path: Path) -> None:
    metric = PRIMARY_METRICS[task]
    if metric not in frame.columns:
        return
    subset = frame[(frame["task"] == task) & (frame["model"] == "tabm")]
    if subset.empty:
        return
    subset = subset.copy()
    subset["k"] = pd.to_numeric(subset["k"])
    figure, axis = plt.subplots(figsize=(6, 4))
    for dataset, group in subset.groupby("dataset"):
        stats = group.groupby("k")[metric].agg(["mean", "std"]).sort_index()
        axis.errorbar(
            stats.index,
            stats["mean"],
            yerr=stats["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=f"{dataset} TabM",
        )
    axis.set_xlabel("TabM member count k")
    axis.set_ylabel(metric.removeprefix("test_metrics_"))
    axis.set_title(f"{task}: performance by member count")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_time_by_k(frame: pd.DataFrame, column: str, output_path: Path) -> None:
    subset = frame[frame["model"] == "tabm"].copy()
    if subset.empty:
        return
    subset["k"] = pd.to_numeric(subset["k"])
    figure, axis = plt.subplots(figsize=(6, 4))
    for dataset, group in subset.groupby("dataset"):
        stats = group.groupby("k")[column].agg(["mean", "std"]).sort_index()
        axis.errorbar(
            stats.index,
            stats["mean"],
            yerr=stats["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=dataset,
        )
    axis.set_xlabel("TabM member count k")
    axis.set_ylabel(column)
    axis.set_title(f"{column} by member count")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_memory_by_k(frame: pd.DataFrame, output_path: Path) -> None:
    subset = frame[frame["model"] == "tabm"].copy()
    if subset.empty:
        return
    subset["k"] = pd.to_numeric(subset["k"])
    figure, axis = plt.subplots(figsize=(6, 4))
    for dataset, group in subset.groupby("dataset"):
        column = "peak_python_memory_bytes"
        stats = group.groupby("k")[column].agg(["mean", "std"]).sort_index()
        axis.errorbar(
            stats.index,
            stats["mean"],
            yerr=stats["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=dataset,
        )
    axis.set_xlabel("TabM member count k")
    axis.set_ylabel("peak_python_memory_bytes")
    axis.set_title("Peak Python memory by member count")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_performance_vs_parameters(frame: pd.DataFrame, output_path: Path) -> None:
    tasks = [
        task for task in ("classification", "regression") if task in set(frame["task"])
    ]
    if not tasks:
        return
    figure, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4))
    if len(tasks) == 1:
        axes = np.array([axes])
    for axis, task in zip(axes, tasks, strict=True):
        metric = PRIMARY_METRICS[task]
        if metric not in frame.columns:
            continue
        subset = frame[(frame["task"] == task) & (frame["model"] == "tabm")].copy()
        if subset.empty:
            continue
        subset["k"] = pd.to_numeric(subset["k"])
        grouped = (
            subset.groupby(["dataset", "k"], dropna=False)
            .agg(
                parameter_count=("parameter_count", "mean"),
                metric_mean=(metric, "mean"),
                metric_std=(metric, "std"),
            )
            .reset_index()
            .sort_values("parameter_count")
        )
        for dataset, group in grouped.groupby("dataset"):
            axis.errorbar(
                group["parameter_count"],
                group["metric_mean"],
                yerr=group["metric_std"].fillna(0.0),
                marker="o",
                capsize=3,
                label=str(dataset),
            )
            for row in group.itertuples():
                axis.annotate(
                    f"k={row.k}",
                    (row.parameter_count, row.metric_mean),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=8,
                )
        axis.set_xlabel("parameter_count (mean)")
        axis.set_ylabel(metric.removeprefix("test_metrics_"))
        axis.set_title(f"{task}: performance vs parameters")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def generate_analysis(results_root: Path, output_dir: Path) -> dict[str, Path]:
    """Generate analysis tables and figures; return output paths."""
    _ensure_not_outputs(output_dir)
    frame = load_analysis_records(results_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_metric_columns = [
        column for column in frame.columns if column.startswith("test_metrics_")
    ]
    performance = _grouped_long_stats(frame, test_metric_columns, "performance")
    performance_path = output_dir / "performance_by_k.csv"
    performance.to_csv(performance_path, index=False)

    time_long = _grouped_long_stats(frame, list(TIME_METRICS), "time")
    time_path = output_dir / "time_by_k.csv"
    time_long.to_csv(time_path, index=False)

    resources = _resources_summary(frame)
    resources_path = output_dir / "resources_summary.csv"
    resources.to_csv(resources_path, index=False)

    performance_parameter_rows: list[pd.DataFrame] = []
    for task in ("classification", "regression"):
        metric = PRIMARY_METRICS[task]
        if metric not in frame.columns:
            continue
        subset = frame[frame["task"] == task]
        stats = _grouped_long_stats(subset, [metric], "performance")
        stats = stats.rename(
            columns={
                "value_mean": "metric_mean",
                "value_std": "metric_std",
            }
        )
        joined = stats.merge(
            resources[
                [
                    "dataset",
                    "task",
                    "model",
                    "k",
                    "parameter_count_mean",
                    "parameter_count_std",
                    "training_seconds_mean",
                    "training_seconds_std",
                    "peak_python_memory_bytes_mean",
                    "peak_python_memory_bytes_std",
                ]
            ],
            on=["dataset", "task", "model", "k"],
            how="left",
        )
        performance_parameter_rows.append(joined)
    performance_parameters = pd.concat(performance_parameter_rows, ignore_index=True)
    performance_parameters_path = output_dir / "performance_vs_parameters.csv"
    performance_parameters.to_csv(performance_parameters_path, index=False)

    outputs = {
        "performance_by_k": performance_path,
        "time_by_k": time_path,
        "resources_summary": resources_path,
        "performance_vs_parameters": performance_parameters_path,
    }
    classification_plot = output_dir / "classification_roc_auc_by_k.png"
    regression_plot = output_dir / "regression_rmse_by_k.png"
    _plot_task_metric_by_k(frame, "classification", classification_plot)
    _plot_task_metric_by_k(frame, "regression", regression_plot)
    if classification_plot.exists():
        outputs["classification_roc_auc_by_k"] = classification_plot
    if regression_plot.exists():
        outputs["regression_rmse_by_k"] = regression_plot

    training_plot = output_dir / "training_time_by_k.png"
    inference_plot = output_dir / "inference_time_by_k.png"
    _plot_time_by_k(frame, "training_seconds", training_plot)
    _plot_time_by_k(frame, "inference_seconds", inference_plot)
    if training_plot.exists():
        outputs["training_time_by_k"] = training_plot
    if inference_plot.exists():
        outputs["inference_time_by_k"] = inference_plot

    parameter_plot = output_dir / "performance_vs_parameters.png"
    _plot_performance_vs_parameters(frame, parameter_plot)
    if parameter_plot.exists():
        outputs["performance_vs_parameters_plot"] = parameter_plot

    memory_plot = output_dir / "peak_memory_by_k.png"
    _plot_memory_by_k(frame, memory_plot)
    if memory_plot.exists():
        outputs["peak_memory_by_k"] = memory_plot
    return outputs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate performance-k, time-k, performance-parameter curves and "
            "resource summaries from results/runs/*/result.json."
        )
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/runs"),
        help="Directory containing per-run result.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/analysis"),
        help="Output directory under results/ (never outputs/).",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    outputs = generate_analysis(args.results, args.output)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
