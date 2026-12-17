"""Member diversity and random pruning analysis from saved member outputs.

Reads existing predictions.npz (containing member_outputs) or
member_outputs.npz files; never reruns training or modifies raw results.
IMPORTANT: All metrics use the saved test-set predictions. No validation set is
loaded or used for member selection; random pruning subsets are descriptive and
evaluated on the test set only, not used to choose a model.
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


def _parse_run_metadata(path: Path, dataset: str) -> dict[str, Any]:
    result_path = path.parent / "result.json"
    if result_path.is_file():
        record = json.loads(result_path.read_text(encoding="utf-8"))
        return {
            "run_id": path.parent.name,
            "model": record.get("model"),
            "seed": int(record.get("seed", 42)),
            "recorded_k": int(record.get("k", 1)),
        }
    match = re.match(rf"{re.escape(dataset)}_(.+)_k(\d+)_seed(\d+)$", path.parent.name)
    if match is None:
        return {
            "run_id": path.parent.name,
            "model": None,
            "seed": 42,
            "recorded_k": 1,
        }
    return {
        "run_id": path.parent.name,
        "model": match.group(1),
        "seed": int(match.group(3)),
        "recorded_k": int(match.group(2)),
    }


def _load_member_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    with np.load(path) as data:
        keys = set(data.files)
        if "member_outputs" in keys:
            members = np.asarray(data["member_outputs"], dtype=float)
        elif "members" in keys:
            members = np.asarray(data["members"], dtype=float)
        elif len(keys) == 1:
            members = np.asarray(data[next(iter(keys))], dtype=float)
        else:
            return None
        labels: np.ndarray | None = None
        if "labels" in keys:
            labels = np.asarray(data["labels"], dtype=float).reshape(-1)
        ensemble: np.ndarray | None = None
        if "ensemble_prediction" in keys:
            ensemble = np.asarray(data["ensemble_prediction"], dtype=float).reshape(-1)
    if labels is None and path.name == "member_outputs.npz":
        sibling = path.parent / "predictions.npz"
        if sibling.is_file():
            with np.load(sibling) as sibling_data:
                if "labels" in sibling_data.files:
                    labels = np.asarray(sibling_data["labels"], dtype=float).reshape(-1)
    if labels is None:
        return None
    if members.ndim == 3 and members.shape[-1] == 1:
        members = members[:, :, 0]
    if members.ndim != 2 or members.shape[0] != len(labels):
        return None
    if ensemble is None:
        ensemble = members.mean(axis=1)
    if len(ensemble) != len(labels):
        return None
    return members, labels, ensemble


def discover_member_files(predictions_root: Path, dataset: str) -> list[Path]:
    files: list[Path] = []
    for run_dir in sorted(predictions_root.glob(f"{dataset}_*")):
        if not run_dir.is_dir():
            continue
        for name in ("member_outputs.npz", "predictions.npz"):
            candidate = run_dir / name
            if not candidate.is_file():
                continue
            with np.load(candidate) as data:
                has_members = any(
                    key in data.files for key in ("member_outputs", "members", "arr_0")
                )
            if has_members:
                files.append(candidate)
                break
    return files


def _correlation_matrix(errors: np.ndarray) -> np.ndarray:
    n_members = errors.shape[1]
    if n_members == 1:
        return np.ones((1, 1), dtype=float)
    corr = np.asarray(np.corrcoef(errors, rowvar=False), dtype=float)
    if corr.ndim == 0:
        return np.ones((1, 1), dtype=float)
    return corr


def _random_pruning(
    members: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    subset_draws: int,
) -> list[dict[str, Any]]:
    n_members = members.shape[1]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for subset_size in range(1, n_members + 1):
        draws = 1 if subset_size == n_members else subset_draws
        for draw in range(draws):
            if subset_size == n_members:
                indices = np.arange(n_members)
            else:
                indices = rng.choice(n_members, size=subset_size, replace=False)
            prediction = members[:, indices].mean(axis=1)
            rmse = float(np.sqrt(np.mean((prediction - labels) ** 2)))
            rows.append({"subset_size": subset_size, "draw": draw, "rmse": rmse})
    return rows


def _plot_correlation(corr: np.ndarray, title: str, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(corr, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axis.set_title(title)
    axis.set_xlabel("member index")
    axis.set_ylabel("member index")
    if corr.shape[0] <= 16:
        for row in range(corr.shape[0]):
            for column in range(corr.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{corr[row, column]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                )
    figure.colorbar(image, ax=axis, label="error correlation")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _plot_pruning(summary: pd.DataFrame, prune_k: int, output_path: Path) -> None:
    if summary.empty:
        return
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(summary["subset_size"], summary["rmse_mean"], marker="o")
    lower = summary["rmse_mean"] - summary["rmse_std"].fillna(0.0)
    upper = summary["rmse_mean"] + summary["rmse_std"].fillna(0.0)
    axis.fill_between(summary["subset_size"], lower, upper, alpha=0.2)
    for key in (4, 8):
        if key <= prune_k:
            axis.axvline(key, color="gray", linestyle="--", linewidth=1)
            axis.text(key, axis.get_ylim()[1], f"k={key}", va="top", ha="center")
    axis.set_xlabel("Randomly retained members")
    axis.set_ylabel("Test RMSE")
    axis.set_title(f"Random pruning from k={prune_k} (test predictions)")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def analyze_member_diversity(
    predictions_root: Path,
    output_dir: Path,
    *,
    dataset: str = "california_housing",
    prune_k: int = 16,
    subset_draws: int = 100,
    random_seed: int = 42,
) -> dict[str, Path]:
    """Compute member RMSE/correlations, ensemble gains, and pruning curves."""
    _ensure_not_outputs(output_dir)
    if not predictions_root.is_dir():
        raise FileNotFoundError(
            f"Predictions directory does not exist: {predictions_root}"
        )
    files = discover_member_files(predictions_root, dataset)
    if not files:
        raise FileNotFoundError(
            f"No member_outputs found under {predictions_root} for {dataset}_*/"
            "(predictions.npz containing member_outputs, or member_outputs.npz)."
        )
    entries: list[dict[str, Any]] = []
    for path in files:
        loaded = _load_member_file(path)
        if loaded is None:
            continue
        members, labels, ensemble = loaded
        metadata = _parse_run_metadata(path, dataset)
        n_members = members.shape[1]
        errors = members - labels[:, None]
        member_rmse = np.sqrt(np.mean(errors**2, axis=0))
        ensemble_rmse = float(np.sqrt(np.mean((ensemble - labels) ** 2)))
        best_index = int(np.argmin(member_rmse))
        worst_index = int(np.argmax(member_rmse))
        corr = _correlation_matrix(errors)
        off_diagonal = (
            corr[np.triu_indices(n_members, k=1)] if n_members > 1 else np.array([])
        )
        entries.append(
            {
                **metadata,
                "path": path,
                "source_file": path.relative_to(predictions_root).as_posix(),
                "members": members,
                "labels": labels,
                "ensemble_rmse": ensemble_rmse,
                "member_rmse": member_rmse,
                "best_index": best_index,
                "worst_index": worst_index,
                "corr": corr,
                "mean_offdiag_corr": float(np.mean(off_diagonal))
                if len(off_diagonal)
                else None,
                "k": n_members,
            }
        )
    if not entries:
        raise ValueError("Member files did not contain regression member outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    correlation_dir = output_dir / "correlations"
    correlation_dir.mkdir(exist_ok=True)

    member_rows: list[dict[str, Any]] = []
    ensemble_rows: list[dict[str, Any]] = []
    for entry in entries:
        for member_index, rmse in enumerate(entry["member_rmse"]):
            member_rows.append(
                {
                    "run_id": entry["run_id"],
                    "source_file": entry["source_file"],
                    "dataset": dataset,
                    "model": entry["model"],
                    "seed": entry["seed"],
                    "k": entry["k"],
                    "member_index": member_index,
                    "rmse": float(rmse),
                    "is_best": member_index == entry["best_index"],
                    "is_worst": member_index == entry["worst_index"],
                }
            )
        best_rmse = float(entry["member_rmse"][entry["best_index"]])
        worst_rmse = float(entry["member_rmse"][entry["worst_index"]])
        ensemble_rows.append(
            {
                "run_id": entry["run_id"],
                "source_file": entry["source_file"],
                "dataset": dataset,
                "model": entry["model"],
                "seed": entry["seed"],
                "k": entry["k"],
                "ensemble_rmse": entry["ensemble_rmse"],
                "best_member_rmse": best_rmse,
                "best_member_index": entry["best_index"],
                "worst_member_rmse": worst_rmse,
                "mean_member_rmse": float(np.mean(entry["member_rmse"])),
                "ensemble_gain_vs_best": best_rmse - entry["ensemble_rmse"],
                "ensemble_gain_pct": (
                    (best_rmse - entry["ensemble_rmse"]) / best_rmse * 100
                    if best_rmse > 0
                    else None
                ),
                "mean_offdiagonal_error_correlation": entry["mean_offdiag_corr"],
                "split_used": "test",
            }
        )
        if entry["k"] > 1:
            pd.DataFrame(entry["corr"]).to_csv(
                correlation_dir / f"{entry['run_id']}_error_correlation.csv",
                index=False,
            )
    member_rmse_path = output_dir / "member_rmse.csv"
    pd.DataFrame(member_rows).to_csv(member_rmse_path, index=False)
    ensemble_path = output_dir / "ensemble_vs_best_member.csv"
    ensemble_frame = pd.DataFrame(ensemble_rows)
    ensemble_frame.to_csv(ensemble_path, index=False)

    correlation_plot_path = output_dir / "member_error_correlation_heatmap.png"
    plot_candidates = [
        entry
        for entry in entries
        if entry["k"] > 1 and entry["seed"] == 42 and entry["k"] == prune_k
    ]
    if not plot_candidates:
        plot_candidates = [entry for entry in entries if entry["k"] > 1]
    if plot_candidates:
        representative = sorted(
            plot_candidates, key=lambda entry: entry["k"], reverse=True
        )[0]
        _plot_correlation(
            representative["corr"],
            (
                f"Member error correlation | {representative['run_id']} "
                "(test predictions)"
            ),
            correlation_plot_path,
        )

    pruning_rows: list[dict[str, Any]] = []
    for entry in entries:
        if entry["k"] != prune_k:
            continue
        for row in _random_pruning(
            entry["members"],
            entry["labels"],
            seed=random_seed + entry["seed"],
            subset_draws=subset_draws,
        ):
            pruning_rows.append(
                {
                    "run_id": entry["run_id"],
                    "source_file": entry["source_file"],
                    "dataset": dataset,
                    "model": entry["model"],
                    "seed": entry["seed"],
                    "full_k": entry["k"],
                    **row,
                }
            )
    if not pruning_rows:
        raise ValueError(f"No runs with k={prune_k} found for random pruning")
    pruning_frame = pd.DataFrame(pruning_rows)
    pruning_path = output_dir / "pruning_curve.csv"
    pruning_frame.to_csv(pruning_path, index=False)
    pruning_summary = (
        pruning_frame.groupby(["full_k", "subset_size"])["rmse"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
        .rename(
            columns={
                "count": "n_draws",
                "mean": "rmse_mean",
                "std": "rmse_std",
                "median": "rmse_median",
            }
        )
    )
    summary_path = output_dir / "pruning_curve_summary.csv"
    pruning_summary.to_csv(summary_path, index=False)
    key_sizes = [size for size in (4, 8, prune_k) if size <= prune_k]
    key_points = pruning_summary[pruning_summary["subset_size"].isin(key_sizes)]
    key_points_path = output_dir / "pruning_key_points.csv"
    key_points.to_csv(key_points_path, index=False)
    pruning_plot_path = output_dir / "pruning_curve.png"
    _plot_pruning(pruning_summary, prune_k, pruning_plot_path)

    metadata = {
        "dataset": dataset,
        "metric": "RMSE",
        "split_used": "test",
        "validation_set_used": False,
        "selection_method": (
            "Random member subsets evaluated on saved test predictions only; "
            "not tuned or selected on validation data."
        ),
        "prune_k": prune_k,
        "subset_draws": subset_draws,
        "random_seed": random_seed,
        "runs_analyzed": len(entries),
    }
    metadata_path = output_dir / "analysis_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    outputs = {
        "member_rmse": member_rmse_path,
        "ensemble_vs_best_member": ensemble_path,
        "pruning_curve": pruning_path,
        "pruning_curve_summary": summary_path,
        "pruning_key_points": key_points_path,
        "pruning_curve_plot": pruning_plot_path,
        "metadata": metadata_path,
    }
    if correlation_plot_path.exists():
        outputs["correlation_heatmap"] = correlation_plot_path
    return outputs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-member RMSE, error correlations, ensemble-vs-best "
            "comparison, and random k=16 -> k=4/8 pruning curves."
        ),
        epilog=(
            "All metrics use saved test-set predictions; no validation set is "
            "loaded or used for subset selection."
        ),
    )
    parser.add_argument(
        "--predictions-root",
        type=Path,
        default=Path("results/runs"),
        help="Root containing run folders with predictions.npz/member_outputs.npz.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/member-diversity"),
        help="Output directory under results/ (never outputs/).",
    )
    parser.add_argument("--dataset", default="california_housing")
    parser.add_argument("--prune-k", type=int, default=16)
    parser.add_argument("--subset-draws", type=int, default=100)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        outputs = analyze_member_diversity(
            args.predictions_root,
            args.output,
            dataset=args.dataset,
            prune_k=args.prune_k,
            subset_draws=args.subset_draws,
            random_seed=args.random_seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
