"""Run the partner experiments with the StatLib copy of California Housing."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(
    os.environ.setdefault(
        "TABM_DATA_HOME",
        "D:/DeepLearningTools/datasets/statlib" if os.name == "nt" else "cache/statlib",
    )
)
root.mkdir(parents=True, exist_ok=True)
archive = root / "houses.zip"
if not archive.exists():
    urlretrieve("https://lib.stat.cmu.edu/datasets/houses.zip", archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != (
    "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7"
):
    raise ValueError("Unexpected StatLib archive")
with ZipFile(archive) as z:
    rows = np.loadtxt(z.open("cadata.txt"), skiprows=27, encoding="latin1")
if rows.shape != (20640, 9) or not np.isfinite(rows).all():
    raise ValueError(rows.shape)
# StatLib already orders columns as expected by sklearn's raw cache.
joblib.dump(rows, root / "cal_housing_py3.pkz", compress=6)
demo_only = sys.argv[1:] == ["--demo"]
for action in ["partner-demo"] if demo_only else ["partner-demo", "partner"]:
    subprocess.run([sys.executable, "-m", "tabm_course.handoff", action], check=True)
if demo_only:
    sys.exit(0)
out = Path("outputs/housing-summary")
out.mkdir(exist_ok=True)

records = []
reference = None
for folder in sorted(Path("outputs/formal").glob("california_housing_*")):
    record = json.loads((folder / "result.json").read_text())
    with np.load(folder / "predictions.npz") as data:
        y = data["labels"]
        pred = data["ensemble_prediction"].reshape(-1)
        ids = data["test_index"]
        if reference is None:
            reference = ids
        np.testing.assert_array_equal(ids, reference)
        np.testing.assert_allclose(y, rows[ids, 0] / 100000)
        if "member_outputs" in data:
            np.testing.assert_allclose(
                pred, data["member_outputs"].mean(axis=1).ravel(), atol=1e-5
            )
        error = pred - y
        scores = [
            np.sqrt(np.mean(error**2)),
            np.mean(abs(error)),
            1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2),
        ]
        for key, score in zip(("rmse", "mae", "r2"), scores, strict=True):
            np.testing.assert_allclose(record["test_metrics"][key], score, atol=1e-6)
        records.append(
            [
                record["model"],
                record["k"],
                record["seed"],
                *scores,
                record["training_seconds"],
            ]
        )
        if record["model"] == "tabm" and record["seed"] == 42:
            largest = np.argsort(abs(error))[-10:][::-1]
            pd.DataFrame(
                {
                    "index": ids[largest],
                    "actual": y[largest],
                    "predicted": pred[largest],
                    "error": error[largest],
                }
            ).to_csv(out / f"largest-errors-k{record['k']}.csv", index=False)
            plt.hist(error, bins=60, histtype="step", label=f"k={record['k']}")
if len(records) != 31:
    raise ValueError("Missing runs")
plt.xlabel("Prediction minus target (100,000 USD), seed 42")
plt.ylabel("Count")
plt.legend()
plt.savefig(out / "residuals.png")
plt.close()
frame = pd.DataFrame(
    records, columns=["model", "k", "seed", "rmse", "mae", "r2", "seconds"]
)
frame.to_csv(out / "verified.csv", index=False)
summary = frame.groupby(["model", "k"])[["rmse", "mae", "r2", "seconds"]].agg(
    ["mean", "std"]
)
summary.to_csv(out / "housing.csv")
print(summary.to_string())
