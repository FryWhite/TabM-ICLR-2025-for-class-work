"""Summarize efficiency metrics from raw result.json records.

Produces per-run efficiency CSV, mean/std by dataset/model/k, and time,
parameter-count, and peak-memory plots. Writes only to results/ or --output.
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

EFFICIENCY_COLUMNS = (
    "training_seconds",
    "inference_seconds",
    "parameter_count",
    "peak_python_memory_bytes",
)
GROUP_COLUMNS = ("dataset", "task", "model", "k")


def load_efficiency_records(results_root: Path) -> pd.DataFrame:
    """Load successful runs and retain traceable efficiency fields."""
    if not results_root.is_dir():
        raise ValueError(f"Results directory does not exist: {results_root}")
    rows: list[dict[str, Any]] = []
    for path in sorted(results_root.glob("*/result.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "success":
            continue
        task = record.get("task")
        if task is None:
            task = (
                "regression"
                if record.get("dataset") == "california_housing"
                else "classification"
            )
        row = {
            "run_id": path.parent.name,
            "source_file": path.relative_to(results_root).as_posix(),
            "dataset": record.get("dataset"),
            "task": task,
            "model": record.get("model"),
            "k": record.get("k"),
            "seed": record.get("seed"),
            "device_used": record.get("device_used", record.get("device")),
            "epochs_run": record.get("epochs_run"),
            **{column: record.get(column) for column in EFFICIENCY_COLUMNS},
        }
        rows.append(row)
    if not rows:
        raise ValueError(f"No successful result.json files found under {results_root}")
    frame = pd.DataFrame(rows)
    return frame.sort_values(["dataset", "model", "k", "seed"]).reset_index(drop=True)


def _grouped_stats(
    frame: pd.DataFrame, columns: tuple[str, ...], group_columns: tuple[str, ...]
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


def _plot_by_k(
    frame: pd.DataFrame, column: str, label: str, title: str, output_path: Path
) -> None:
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
    axis.set_ylabel(label)
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_efficiency(frame: pd.DataFrame, dataset: str, output_path: Path) -> None:
    subset = frame[(frame["dataset"] == dataset) & (frame["model"] == "tabm")].copy()
    if subset.empty:
        return
    subset["k"] = pd.to_numeric(subset["k"])
    stats = (
        subset.groupby("k")[list(EFFICIENCY_COLUMNS)].agg(["mean", "std"]).sort_index()
    )
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [
        (axes[0, 0], "training_seconds", "Training seconds"),
        (axes[0, 1], "inference_seconds", "Inference seconds"),
        (axes[1, 0], "parameter_count", "Parameter count"),
        (axes[1, 1], "peak_python_memory_bytes", "Peak Python memory (bytes)"),
    ]
    for axis, column, title in panels:
        axis.errorbar(
            stats.index,
            stats[(column, "mean")],
            yerr=stats[(column, "std")].fillna(0.0),
            marker="o",
            capsize=3,
        )
        axis.set_xlabel("TabM member count k")
        axis.set_ylabel(title)
        axis.set_title(title)
    figure.suptitle(f"{dataset}: efficiency by member count")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def summarize_efficiency(results_root: Path, output_dir: Path) -> dict[str, Path]:
    """Write efficiency tables and plots, returning key output paths."""
    frame = load_efficiency_records(results_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / "efficiency_runs.csv"
    frame.to_csv(runs_path, index=False)

    summary = _grouped_stats(frame, EFFICIENCY_COLUMNS, GROUP_COLUMNS)
    summary_path = output_dir / "efficiency_by_k.csv"
    summary.to_csv(summary_path, index=False)

    tabm = frame[frame["model"] == "tabm"]
    tabm_summary = _grouped_stats(tabm, EFFICIENCY_COLUMNS, GROUP_COLUMNS)
    tabm_summary_path = output_dir / "efficiency_tabm_by_k.csv"
    tabm_summary.to_csv(tabm_summary_path, index=False)

    _plot_by_k(
        frame,
        "training_seconds",
        "training_seconds",
        "Training time by member count",
        output_dir / "time_by_k.png",
    )
    _plot_by_k(
        frame,
        "inference_seconds",
        "inference_seconds",
        "Inference time by member count",
        output_dir / "inference_time_by_k.png",
    )
    _plot_by_k(
        frame,
        "parameter_count",
        "parameter_count",
        "Parameter count by member count",
        output_dir / "parameters_by_k.png",
    )
    _plot_by_k(
        frame,
        "peak_python_memory_bytes",
        "peak_python_memory_bytes",
        "Peak Python memory by member count",
        output_dir / "peak_memory_by_k.png",
    )
    for dataset in frame["dataset"].dropna().unique():
        safe_name = str(dataset).replace("/", "_")
        _plot_efficiency(
            frame, safe_name, output_dir / f"{safe_name}_efficiency_by_k.png"
        )
    return {
        "efficiency_runs": runs_path,
        "efficiency_by_k": summary_path,
        "efficiency_tabm_by_k": tabm_summary_path,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize training/inference time, parameters, and memory."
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
        default=Path("results/efficiency"),
        help="Output directory under results/ or an explicit path.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    outputs = summarize_efficiency(args.results, args.output)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
