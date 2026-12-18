"""Aggregate raw JSON results and generate reproducible tables and plots."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def aggregate_results(results_root: Path, output_dir: Path) -> tuple[Path, Path]:
    rows: list[dict[str, object]] = []
    for path in results_root.glob("*/result.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "success":
            continue
        row = {
            key: value for key, value in record.items() if not isinstance(value, dict)
        }
        for split in ("validation_metrics", "test_metrics"):
            for metric, value in record[split].items():
                row[f"{split}_{metric}"] = value
        rows.append(row)
    if not rows:
        raise ValueError(f"No successful result.json files found under {results_root}")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw_path = output_dir / "all_runs.csv"
    raw.to_csv(raw_path, index=False)
    metric_columns = [column for column in raw if column.startswith("test_metrics_")]
    summary = (
        raw.groupby(["dataset", "model", "k"], dropna=False)[
            metric_columns
            + ["training_seconds", "inference_seconds", "parameter_count"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    tabm = raw[raw["model"] == "tabm"]
    for dataset, group in tabm.groupby("dataset"):
        metric = (
            "test_metrics_rmse"
            if group["task"].iloc[0] == "regression"
            else "test_metrics_macro_f1"
        )
        plot_data = group.groupby("k")[metric].agg(["mean", "std"])
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.errorbar(
            plot_data.index, plot_data["mean"], yerr=plot_data["std"], marker="o"
        )
        axis.set_xlabel("TabM member count k")
        axis.set_ylabel(metric.removeprefix("test_metrics_"))
        axis.set_title(f"{dataset}: performance by member count")
        figure.tight_layout()
        figure.savefig(output_dir / f"{dataset}_performance_by_k.pdf")
        plt.close(figure)
    return raw_path, summary_path
