"""Attach post-hoc environment metadata to copies of raw result.json files.

The frozen training source does not record the full Python/package environment.
This script reads raw runs, writes enriched copies to a separate results
directory, and never modifies src/ or overwrites original result.json files.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "torch",
    "tabm",
    "matplotlib",
    "pyyaml",
    "pytest",
    "ruff",
)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _collector_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def collect_environment() -> dict[str, Any]:
    """Collect portable environment metadata without local absolute paths."""
    cuda_available = False
    torch_cuda_version: str | None = None
    gpu_names: list[str] = []
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        torch_cuda_version = torch.version.cuda
        if cuda_available:
            gpu_names = [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ]
    except ImportError:
        pass
    processor = platform.processor().strip()
    environment: dict[str, Any] = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": processor or None,
        "packages": {name: _package_version(name) for name in TRACKED_PACKAGES},
        "cuda_available": cuda_available,
        "torch_cuda_version": torch_cuda_version,
        "gpu_names": gpu_names,
        "collector_git_commit": _collector_git_commit(),
    }
    return environment


def enrich_results(results_root: Path, output_dir: Path) -> dict[str, Any]:
    """Write enriched result copies and an environment summary."""
    if not results_root.is_dir():
        raise ValueError(f"Results directory does not exist: {results_root}")
    resolved_results = results_root.resolve()
    resolved_output = output_dir.resolve()
    if (
        resolved_output == resolved_results
        or resolved_results in resolved_output.parents
    ):
        raise ValueError("Output directory must be outside the raw results directory")
    environment = collect_environment()
    output_dir.mkdir(parents=True, exist_ok=True)
    enriched_runs = 0
    skipped_runs = 0
    for path in sorted(results_root.glob("*/result.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "success":
            skipped_runs += 1
            continue
        run_output = output_dir / path.parent.name
        run_output.mkdir(parents=True, exist_ok=True)
        enriched = dict(record)
        enriched["environment"] = environment
        enriched["source_file"] = path.relative_to(results_root).as_posix()
        (run_output / "result.json").write_text(
            json.dumps(enriched, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (run_output / "environment.json").write_text(
            json.dumps(environment, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        enriched_runs += 1
    if enriched_runs == 0:
        raise ValueError(f"No successful result.json files found under {results_root}")
    summary = {
        "environment": environment,
        "enriched_runs": enriched_runs,
        "skipped_runs": skipped_runs,
    }
    summary_path = output_dir / "environment_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"summary": summary_path, "enriched_runs": enriched_runs}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add environment metadata to copies of raw result.json files."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/runs"),
        help="Directory containing raw per-run result.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/enriched"),
        help="Separate output directory for enriched copies.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    summary = enrich_results(args.results, args.output)
    print(f"environment summary: {summary['summary']}")
    print(f"enriched runs: {summary['enriched_runs']}")


if __name__ == "__main__":
    main()
