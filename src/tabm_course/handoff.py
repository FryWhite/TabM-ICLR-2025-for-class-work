"""Course handoff entry points. Run from the extracted project directory."""

import argparse
import hashlib
import json
import os
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from tabm_course.cli import K_VALUES, SEEDS
from tabm_course.datasets import load_dataset
from tabm_course.reporting import aggregate_results
from tabm_course.training import ExperimentConfig, run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "adult-demo",
            "gpu-demo",
            "partner-demo",
            "adult",
            "gpu",
            "partner",
            "prepare",
            "report",
        ],
    )
    action = parser.parse_args().action
    if action == "report":
        root = Path("outputs/formal")
        sources = set()
        for dataset in ("adult", "covertype", "california_housing"):
            splits = set()
            for model, k, seed in formal_jobs():
                folder = root / f"{dataset}_{model}_k{k}_seed{seed}"
                marker = json.loads((folder / "complete.json").read_text())
                record = json.loads((folder / "result.json").read_text())
                if (
                    record["status"] != "success"
                    or record["max_samples"] is not None
                    or not (folder / "predictions.npz").is_file()
                    or (record["dataset"], record["model"], record["k"], record["seed"])
                    != (dataset, model, k, seed)
                ):
                    raise ValueError(f"Incomplete or inconsistent run: {folder}")
                sources.add(marker["source"])
                splits.add(record["split_identifier"])
            if len(splits) != 1:
                raise ValueError(f"Mixed splits: {dataset}")
        if len(sources) != 1 or len(list(root.glob("*/result.json"))) != 93:
            raise ValueError("Unexpected source versions or run count")
        print(aggregate_results(root, Path("results")))
        return
    if os.name != "nt":
        os.environ.setdefault("TABM_DATA_HOME", str(Path("cache").resolve()))
    if action == "prepare":
        load_dataset("covertype")
        return
    dataset = {"adult": "adult", "gpu": "covertype", "partner": "california_housing"}[
        action.split("-")[0]
    ]
    device = "cuda" if action.startswith("gpu") else "cpu"
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    demo = action.endswith("-demo")
    root = Path("outputs") / ("practice" if demo else "formal")
    jobs = [("mlp", 1, 42), ("tabm", 4, 42)] if demo else formal_jobs()
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.read_bytes())
    for model, k, seed in jobs:
        config = ExperimentConfig(
            dataset,
            model,
            seed,
            k,
            device=device,
            max_samples=4096 if demo else None,
            max_epochs=1 if demo else 50,
        )
        folder = root / f"{dataset}_{model}_k{k}_seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "complete.json"
        identity = {"config": asdict(config), "source": source.hexdigest()}
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise RuntimeError(
                    f"Archive previous results before rerunning {folder}"
                )
            if all(
                (folder / name).is_file() for name in ("result.json", "predictions.npz")
            ):
                print("Already complete:", folder)
                continue
        try:
            result = run_experiment(config, root)
            record = json.loads(result.read_text())
            print(
                folder, record["device_used"], record["validation_metrics"], flush=True
            )
            if demo:
                with np.load(folder / "predictions.npz") as data:
                    print(
                        "test rows, input features:",
                        record["n_test"],
                        record["n_features_after_preprocessing"],
                    )
                    print(
                        "member outputs:",
                        data["member_outputs"].shape,
                        "first ensemble prediction:",
                        data["ensemble_prediction"][0],
                    )
            temp = marker.with_suffix(".tmp")
            temp.write_text(json.dumps(identity))
            temp.replace(marker)
        except Exception:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            (folder / f"failure-{stamp}.log").write_text(
                traceback.format_exc(), encoding="utf8"
            )
            raise


def formal_jobs():
    return [
        ("dummy", 1, 42),
        *((m, 1, s) for m in ("hist_gradient_boosting", "mlp") for s in SEEDS),
        *(("tabm", k, s) for k in K_VALUES for s in SEEDS),
    ]


if __name__ == "__main__":
    main()
