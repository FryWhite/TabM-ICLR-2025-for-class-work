"""Aggregate raw result.json records into traceable tables and plots.

Reads only successful runs under a results/runs-style directory and writes
tables plus performance-by-k figures to a results directory (never outputs/).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUP_COLUMNS = ("dataset", "task", "model", "k")
RESOURCE_COLUMNS = (
    "training_seconds",
    "inference_seconds",
    "parameter_count",
    "peak_python_memory_bytes",
)


def load_result_records(results_root: Path) -> pd.DataFrame:
    """Load successful result.json files with run identifiers and flat metrics."""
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
    if "dataset" not in frame or "model" not in frame or "k" not in frame:
        raise ValueError("result.json records must include dataset, model, and k")
    if "task" not in frame:
        frame["task"] = (
            frame["dataset"]
            .map({"adult": "classification", "covertype": "classification"})
            .fillna("regression")
        )
    return frame.sort_values(["dataset", "model", "k", "seed"]).reset_index(drop=True)


def _columns_with_prefix(frame: pd.DataFrame, prefix: str) -> list[str]:
    return [column for column in frame.columns if column.startswith(prefix)]


def _agg_with_std(
    frame: pd.DataFrame, columns: list[str], group_columns: tuple[str, ...]
) -> pd.DataFrame:
    available = [column for column in columns if column in frame.columns]
    grouped = frame.groupby(list(group_columns), dropna=False)
    pieces: list[pd.DataFrame] = []
    for stat in ("mean", "std", "count"):
        piece = grouped[available].agg(stat)
        piece.columns = [f"{column}_{stat}" for column in available]
        pieces.append(piece)
    result = pd.concat(pieces, axis=1).reset_index()
    result["run_ids"] = (
        grouped["run_id"].agg(lambda values: ",".join(values)).to_numpy()
    )
    return result


def _plot_metric_by_k(
    frame: pd.DataFrame, metric: str, title: str, ylabel: str, output_path: Path
) -> None:
    tabm = frame[frame["model"] == "tabm"].copy()
    if tabm.empty:
        return
    tabm["k"] = pd.to_numeric(tabm["k"])
    figure, axis = plt.subplots(figsize=(6, 4))
    for dataset, group in tabm.groupby("dataset"):
        stats = group.groupby("k")[metric].agg(["mean", "std"]).sort_index()
        axis.errorbar(
            stats.index,
            stats["mean"],
            yerr=stats["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=dataset,
        )
    axis.set_xlabel("TabM member count k")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_dataset_metrics(
    frame: pd.DataFrame, dataset: str, metric: str, output_path: Path
) -> None:
    subset = frame[(frame["dataset"] == dataset) & (frame["model"] == "tabm")]
    if subset.empty:
        return
    subset = subset.copy()
    subset["k"] = pd.to_numeric(subset["k"])
    stats = subset.groupby("k")[metric].agg(["mean", "std"]).sort_index()
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.errorbar(
        stats.index,
        stats["mean"],
        yerr=stats["std"].fillna(0.0),
        marker="o",
        capsize=3,
    )
    axis.set_xlabel("TabM member count k")
    axis.set_ylabel(metric.removeprefix("test_metrics_"))
    axis.set_title(f"{dataset}: performance by k")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_time_by_k(frame: pd.DataFrame, output_path: Path) -> None:
    subset = frame[frame["model"] == "tabm"].copy()
    if subset.empty:
        return
    subset["k"] = pd.to_numeric(subset["k"])
    figure, axis = plt.subplots(figsize=(6, 4))
    for dataset, group in subset.groupby("dataset"):
        stats = group.groupby("k")["training_seconds"].agg(["mean", "std"]).sort_index()
        axis.errorbar(
            stats.index,
            stats["mean"],
            yerr=stats["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=dataset,
        )
    axis.set_xlabel("TabM member count k")
    axis.set_ylabel("training_seconds")
    axis.set_title("Training time by member count")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def aggregate_runs(results_root: Path, output_dir: Path) -> dict[str, Path]:
    """Aggregate raw runs and return paths of generated primary outputs."""
    frame = load_result_records(results_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_runs_path = output_dir / "all_runs.csv"
    frame.to_csv(all_runs_path, index=False)

    test_metrics = _columns_with_prefix(frame, "test_metrics_")
    validation_metrics = _columns_with_prefix(frame, "validation_metrics_")
    metric_columns = test_metrics + validation_metrics
    summary = _agg_with_std(
        frame,
        metric_columns + list(RESOURCE_COLUMNS),
        GROUP_COLUMNS,
    )
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    main_table = _agg_with_std(frame, test_metrics, GROUP_COLUMNS)
    main_table_path = output_dir / "main_table.csv"
    main_table.to_csv(main_table_path, index=False)

    performance = _agg_with_std(frame, test_metrics, GROUP_COLUMNS)
    performance_path = output_dir / "performance_by_k.csv"
    performance.to_csv(performance_path, index=False)

    time_by_k = _agg_with_std(frame, ["training_seconds"], GROUP_COLUMNS)
    time_path = output_dir / "time_by_k.csv"
    time_by_k.to_csv(time_path, index=False)

    resources = _agg_with_std(
        frame,
        list(RESOURCE_COLUMNS),
        GROUP_COLUMNS,
    )
    resources_path = output_dir / "resources_by_k.csv"
    resources.to_csv(resources_path, index=False)

    primary_by_task = {
        "classification": "test_metrics_roc_auc",
        "regression": "test_metrics_rmse",
    }
    for dataset, group in frame.groupby("dataset"):
        task = str(group["task"].iloc[0])
        metric = primary_by_task.get(task, test_metrics[0])
        if metric in frame.columns:
            _plot_dataset_metrics(
                frame,
                str(dataset),
                metric,
                output_dir / f"{dataset}_performance_by_k.png",
            )
    if "test_metrics_rmse" in frame.columns:
        _plot_metric_by_k(
            frame,
            "test_metrics_rmse",
            "Regression performance by member count",
            "rmse",
            output_dir / "regression_performance_by_k.png",
        )
    if "test_metrics_roc_auc" in frame.columns:
        _plot_metric_by_k(
            frame,
            "test_metrics_roc_auc",
            "Classification ROC-AUC by member count",
            "roc_auc",
            output_dir / "classification_roc_auc_by_k.png",
        )
    _plot_time_by_k(frame, output_dir / "training_time_by_k.png")
    return {
        "all_runs": all_runs_path,
        "summary": summary_path,
        "main_table": main_table_path,
        "performance_by_k": performance_path,
        "time_by_k": time_path,
        "resources_by_k": resources_path,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate raw result.json runs into main tables and k plots."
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
        default=Path("results/review"),
        help="Output directory under results/ or an explicit path.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    outputs = aggregate_runs(args.results, args.output)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
