"""Verify saved Adult predictions and report test metrics and classification errors."""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from tabm_course.handoff import formal_jobs
from tabm_course.metrics import classification_metrics

if "--train" in sys.argv:
    subprocess.run([sys.executable, "-m", "tabm_course.handoff", "adult"], check=True)

out = Path("outputs/adult-summary")
out.mkdir(exist_ok=True)
records = []
errors = []
reference = None
for model, k, seed in formal_jobs():
    folder = Path("outputs/formal") / f"adult_{model}_k{k}_seed{seed}"
    marker = json.loads((folder / "complete.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    if result["status"] != "success" or result["max_samples"] is not None:
        raise ValueError(folder)
    with np.load(folder / "predictions.npz") as data:
        y = data["labels"]
        ids = data["test_index"]
        probs = data["ensemble_prediction"]
        if reference is None:
            reference = ids, y, result["split_identifier"], marker["source"]
        np.testing.assert_array_equal(ids, reference[0])
        np.testing.assert_array_equal(y, reference[1])
        if (result["split_identifier"], marker["source"]) != reference[2:]:
            raise ValueError(folder)
        if "member_outputs" in data:
            logits = data["member_outputs"].astype(float)
            weights = np.exp(logits - logits.max(axis=2, keepdims=True))
            average = (weights / weights.sum(axis=2, keepdims=True)).mean(axis=1)
            np.testing.assert_allclose(probs, average, atol=1e-6)
        metrics = classification_metrics(y, probs)
        for key, value in metrics.items():
            np.testing.assert_allclose(value, result["test_metrics"][key])
        pred = probs.argmax(axis=1)
        matrix = confusion_matrix(y, pred, labels=[0, 1])
        records.append(
            dict(
                model=model,
                k=k,
                seed=seed,
                **metrics,
                seconds=result["training_seconds"],
                inference=result["inference_seconds"],
                parameters=result["parameter_count"],
                **dict(zip(["tn", "fp", "fn", "tp"], matrix.ravel(), strict=True)),
            )
        )
        wrong = np.flatnonzero(y != pred)
        for i in wrong[np.argsort(-probs[wrong].max(axis=1))[:10]]:
            errors.append([model, k, seed, ids[i], y[i], pred[i], probs[i, pred[i]]])
        if seed == 42:
            ConfusionMatrixDisplay(matrix, display_labels=["<=50K", ">50K"]).plot(
                cmap="Blues", values_format="d"
            )
            plt.title(f"Adult | {model} | k={k} | seed 42")
            plt.tight_layout()
            plt.savefig(out / f"{model}-{k}.png")
            plt.close()

frame = pd.DataFrame(records)
frame.to_csv(out / "verified.csv", index=False)
pd.DataFrame(
    errors, columns=["model", "k", "seed", "row", "actual", "predicted", "confidence"]
).to_csv(out / "errors.csv", index=False)
summary = frame.drop(columns="seed").groupby(["model", "k"]).agg(["mean", "std"])
summary.to_csv(out / "summary.csv")
print(summary.to_string())
