from pathlib import Path

from tabm_course.experiment import run_synthetic_smoke_experiment


def test_synthetic_smoke_experiment_writes_traceable_result(tmp_path: Path) -> None:
    result_path = run_synthetic_smoke_experiment(tmp_path, seed=42)
    text = result_path.read_text(encoding="utf-8")
    assert '"dataset": "synthetic_classification"' in text
    assert '"model": "constant"' in text
    assert '"seed": 42' in text
    assert '"metrics"' in text
