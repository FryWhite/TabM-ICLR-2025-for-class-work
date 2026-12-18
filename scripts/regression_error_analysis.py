"""Regression error analysis for California Housing predictions.

Reads existing predictions.npz files (labels, ensemble_prediction, test_index)
from results/runs (or --predictions-root) without modifying raw records or
rerunning training. Writes residual-vs-predicted plots, high-error sample CSV,
residual-bin statistics, and an error summary to results/housing-summary/ by
default. Explicitly quantifies the 5.00001 target ceiling, heteroskedasticity,
and high-price samples.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _ensure_not_outputs(output_dir: Path) -> None:
    if "outputs" in output_dir.parts:
        raise ValueError("Analysis outputs must not be written under outputs/")


def _load_prediction_arrays(path: Path) -> tuple[np.ndarray, ...] | None:
    with np.load(path) as data:
        keys = set(data.files)
        if "labels" not in keys:
            return None
        labels = np.asarray(data["labels"], dtype=float).reshape(-1)
        if "ensemble_prediction" in keys:
            prediction = np.asarray(data["ensemble_prediction"], dtype=float).reshape(
                -1
            )
        elif "member_outputs" in keys:
            members = np.asarray(data["member_outputs"], dtype=float)
            if members.ndim == 3:
                members = members.squeeze(-1)
            if members.ndim != 2 or members.shape[1] == 0:
                return None
            prediction = members.mean(axis=1).reshape(-1)
        else:
            return None
        if "test_index" in keys:
            test_index = np.asarray(data["test_index"]).reshape(-1)
        else:
            test_index = np.arange(len(labels), dtype=np.int64)
    if len(labels) != len(prediction) or len(labels) != len(test_index):
        raise ValueError(f"Inconsistent prediction arrays in {path}")
    return labels, prediction, test_index


def _parse_run_metadata(path: Path, dataset: str) -> dict[str, Any]:
    result_path = path.parent / "result.json"
    if result_path.is_file():
        record = json.loads(result_path.read_text(encoding="utf-8"))
        return {
            "run_id": path.parent.name,
            "model": record.get("model"),
            "k": int(record.get("k", 1)),
            "seed": int(record.get("seed", 42)),
            "source_file": path.relative_to(path.parents[1]).as_posix()
            if len(path.parents) > 1
            else path.name,
        }
    match = re.match(rf"{re.escape(dataset)}_(.+)_k(\d+)_seed(\d+)$", path.parent.name)
    if match is None:
        return {
            "run_id": path.parent.name,
            "model": None,
            "k": 1,
            "seed": 42,
            "source_file": path.name,
        }
    return {
        "run_id": path.parent.name,
        "model": match.group(1),
        "k": int(match.group(2)),
        "seed": int(match.group(3)),
        "source_file": path.name,
    }


def discover_prediction_files(predictions_root: Path, dataset: str) -> list[Path]:
    """Find existing predictions.npz/member_outputs.npz files for a dataset."""
    files: list[Path] = []
    for run_dir in sorted(predictions_root.glob(f"{dataset}_*")):
        if not run_dir.is_dir():
            continue
        for name in ("predictions.npz", "member_outputs.npz"):
            candidate = run_dir / name
            if candidate.is_file():
                files.append(candidate)
                break
    return files


def _bin_residuals(
    prediction: np.ndarray, residual: np.ndarray, bins: int = 10
) -> pd.DataFrame:
    n_bins = min(bins, max(1, len(prediction)))
    ranks = pd.Series(prediction).rank(method="first")
    bin_ids = pd.qcut(ranks, q=n_bins, labels=False, duplicates="drop")
    frame = pd.DataFrame(
        {"prediction": prediction, "residual": residual, "bin": bin_ids}
    )
    stats = (
        frame.groupby("bin")
        .agg(
            count=("residual", "size"),
            prediction_min=("prediction", "min"),
            prediction_max=("prediction", "max"),
            prediction_mean=("prediction", "mean"),
            mean_residual=("residual", "mean"),
            std_residual=("residual", "std"),
            mean_abs_residual=(
                "residual",
                lambda values: float(np.mean(np.abs(values))),
            ),
            rmse=("residual", lambda values: float(np.sqrt(np.mean(values**2)))),
        )
        .reset_index()
    )
    return stats


def _analyze_run(
    labels: np.ndarray,
    prediction: np.ndarray,
    *,
    target_ceiling: float,
    high_price_threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    residual = prediction - labels
    abs_residual = np.abs(residual)
    at_ceiling = np.isclose(labels, target_ceiling, atol=1e-5)
    high_price = labels >= high_price_threshold
    below_ceiling = ~at_ceiling
    summary: dict[str, Any] = {
        "n_test": int(len(labels)),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(abs_residual)),
        "mean_residual": float(np.mean(residual)),
        "std_residual": float(np.std(residual, ddof=1)) if len(labels) > 1 else 0.0,
        "target_ceiling": target_ceiling,
        "target_max": float(np.max(labels)),
        "n_at_ceiling": int(np.sum(at_ceiling)),
        "fraction_at_ceiling": float(np.mean(at_ceiling)),
        "rmse_at_ceiling": float(np.sqrt(np.mean(residual[at_ceiling] ** 2)))
        if np.any(at_ceiling)
        else None,
        "mean_residual_at_ceiling": float(np.mean(residual[at_ceiling]))
        if np.any(at_ceiling)
        else None,
        "fraction_underpredicted_at_ceiling": float(
            np.mean(prediction[at_ceiling] < labels[at_ceiling])
        )
        if np.any(at_ceiling)
        else None,
        "rmse_below_ceiling": float(np.sqrt(np.mean(residual[below_ceiling] ** 2)))
        if np.any(below_ceiling)
        else None,
        "mean_residual_below_ceiling": float(np.mean(residual[below_ceiling]))
        if np.any(below_ceiling)
        else None,
        "high_price_threshold": high_price_threshold,
        "n_high_price": int(np.sum(high_price)),
        "fraction_high_price": float(np.mean(high_price)),
        "rmse_high_price": float(np.sqrt(np.mean(residual[high_price] ** 2)))
        if np.any(high_price)
        else None,
        "mean_residual_high_price": float(np.mean(residual[high_price]))
        if np.any(high_price)
        else None,
        "fraction_underpredicted_high_price": float(
            np.mean(prediction[high_price] < labels[high_price])
        )
        if np.any(high_price)
        else None,
        "heteroskedasticity_abs_residual_vs_prediction_spearman": float(
            pd.Series(abs_residual).corr(pd.Series(prediction), method="spearman")
        ),
    }
    bins = _bin_residuals(prediction, residual)
    if len(bins) >= 2:
        low_std = float(bins["std_residual"].iloc[0])
        high_std = float(bins["std_residual"].iloc[-1])
        summary["residual_std_lowest_prediction_bin"] = low_std
        summary["residual_std_highest_prediction_bin"] = high_std
        summary["residual_std_ratio_high_low"] = (
            high_std / low_std if low_std > 0 else None
        )
    else:
        summary["residual_std_lowest_prediction_bin"] = None
        summary["residual_std_highest_prediction_bin"] = None
        summary["residual_std_ratio_high_low"] = None
    return summary, bins


def _plot_residuals(
    labels: np.ndarray,
    prediction: np.ndarray,
    bins: pd.DataFrame,
    *,
    target_ceiling: float,
    output_path: Path,
    title: str,
) -> None:
    residual = prediction - labels
    at_ceiling = np.isclose(labels, target_ceiling, atol=1e-5)
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(
        prediction[~at_ceiling],
        residual[~at_ceiling],
        s=10,
        alpha=0.35,
        label="below ceiling",
    )
    if np.any(at_ceiling):
        axis.scatter(
            prediction[at_ceiling],
            residual[at_ceiling],
            s=16,
            alpha=0.7,
            color="tab:orange",
            label="at 5.00001 ceiling",
        )
    axis.axhline(0.0, color="black", linewidth=1)
    if len(bins) > 0:
        axis.errorbar(
            bins["prediction_mean"],
            bins["mean_residual"],
            yerr=bins["std_residual"].fillna(0.0),
            marker="o",
            color="tab:red",
            capsize=3,
            label="binned mean +/- std",
        )
    axis.set_xlabel("Predicted house value (100,000 USD)")
    axis.set_ylabel("Residual = prediction - actual")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def analyze_regression_errors(
    predictions_root: Path,
    output_dir: Path,
    *,
    dataset: str = "california_housing",
    model: str = "tabm",
    seed: int = 42,
    k: int | None = None,
    top_n: int = 50,
    target_ceiling: float = 5.00001,
    high_price_threshold: float = 3.0,
) -> dict[str, Path]:
    """Analyze saved regression predictions and write tables/plots."""
    _ensure_not_outputs(output_dir)
    if not predictions_root.is_dir():
        raise FileNotFoundError(
            f"Predictions directory does not exist: {predictions_root}"
        )
    prediction_files = discover_prediction_files(predictions_root, dataset)
    if not prediction_files:
        raise FileNotFoundError(
            f"No prediction npz files found under {predictions_root} for "
            f"{dataset}_*/predictions.npz (or member_outputs.npz). "
            "Place existing prediction files there or pass --predictions-root."
        )
    entries: list[dict[str, Any]] = []
    for path in prediction_files:
        arrays = _load_prediction_arrays(path)
        if arrays is None:
            continue
        labels, prediction, test_index = arrays
        metadata = _parse_run_metadata(path, dataset)
        summary, bins = _analyze_run(
            labels,
            prediction,
            target_ceiling=target_ceiling,
            high_price_threshold=high_price_threshold,
        )
        entries.append(
            {
                **metadata,
                "path": path,
                "labels": labels,
                "prediction": prediction,
                "test_index": test_index,
                "summary": summary,
                "bins": bins,
            }
        )
    if not entries:
        raise ValueError("Prediction files did not contain labels/ensemble predictions")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for entry in entries:
        summary_rows.append(
            {
                "run_id": entry["run_id"],
                "source_file": entry["source_file"],
                "dataset": dataset,
                "model": entry["model"],
                "k": entry["k"],
                "seed": entry["seed"],
                **entry["summary"],
            }
        )
    summary_frame = pd.DataFrame(summary_rows)
    summary_path = output_dir / "error_analysis_summary.csv"
    summary_frame.to_csv(summary_path, index=False)

    candidates = [entry for entry in entries if entry["seed"] == seed]
    if not candidates:
        candidates = entries
    model_candidates = [
        entry for entry in candidates if model is None or entry["model"] == model
    ]
    if model_candidates:
        candidates = model_candidates
    if k is not None:
        k_candidates = [entry for entry in candidates if entry["k"] == k]
        if not k_candidates:
            raise ValueError(f"No matching run for model={model!r}, seed={seed}, k={k}")
        candidates = k_candidates
    primary = max(candidates, key=lambda entry: entry["k"])

    bins = primary["bins"]
    bins_path = output_dir / "residual_bins.csv"
    bins.to_csv(bins_path, index=False)

    labels = primary["labels"]
    prediction = primary["prediction"]
    residual = prediction - labels
    test_index = primary["test_index"]
    order = np.argsort(-np.abs(residual), kind="stable")[:top_n]
    high_error = pd.DataFrame(
        {
            "run_id": primary["run_id"],
            "source_file": primary["source_file"],
            "test_index": test_index[order],
            "actual": labels[order],
            "predicted": prediction[order],
            "residual": residual[order],
            "abs_residual": np.abs(residual[order]),
            "at_target_ceiling": np.isclose(labels[order], target_ceiling, atol=1e-5),
            "high_price": labels[order] >= high_price_threshold,
            "underpredicted": prediction[order] < labels[order],
        }
    )
    high_error_path = output_dir / "high_error_samples.csv"
    high_error.to_csv(high_error_path, index=False)

    plot_path = output_dir / "residuals_vs_predicted.png"
    _plot_residuals(
        labels,
        prediction,
        bins,
        target_ceiling=target_ceiling,
        output_path=plot_path,
        title=(
            f"California Housing residuals | {primary['model']} "
            f"k={primary['k']} seed={primary['seed']}"
        ),
    )
    return {
        "summary": summary_path,
        "high_error_samples": high_error_path,
        "residual_bins": bins_path,
        "residuals_vs_predicted": plot_path,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze California Housing saved predictions: residual plot, "
            "high-error CSV, target-ceiling and heteroskedasticity summaries."
        )
    )
    parser.add_argument(
        "--predictions-root",
        type=Path,
        default=Path("results/runs"),
        help="Root containing california_housing_*/predictions.npz.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/housing-summary"),
        help="Output directory under results/ (never outputs/).",
    )
    parser.add_argument("--dataset", default="california_housing")
    parser.add_argument("--model", default="tabm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--target-ceiling", type=float, default=5.00001)
    parser.add_argument("--high-price-threshold", type=float, default=3.0)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        outputs = analyze_regression_errors(
            args.predictions_root,
            args.output,
            dataset=args.dataset,
            model=args.model,
            seed=args.seed,
            k=args.k,
            top_n=args.top_n,
            target_ceiling=args.target_ceiling,
            high_price_threshold=args.high_price_threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
