"""Small deterministic experiments used for installation verification."""

import json
from pathlib import Path

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier

from tabm_course.metrics import classification_metrics


def run_synthetic_smoke_experiment(output_dir: Path, *, seed: int) -> Path:
    """Run a network-free classification smoke test and write traceable JSON."""
    features, labels = make_classification(
        n_samples=80, n_features=6, n_informative=4, random_state=seed
    )
    split = 60
    model = DummyClassifier(strategy="prior")
    model.fit(features[:split], labels[:split])
    probabilities = model.predict_proba(features[split:])
    result = {
        "dataset": "synthetic_classification",
        "task": "classification",
        "model": "constant",
        "seed": seed,
        "metrics": classification_metrics(labels[split:], probabilities),
        "status": "success",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"smoke_seed{seed}.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return output_path
