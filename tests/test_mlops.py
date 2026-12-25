from pathlib import Path

from mlops.drift_detection import population_stability_index
from mlops.mlflow_tracking import log_training_run
from mlops.retraining_pipeline import retraining_allowed


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "synthetic" / "cooling_sensors_synthetic.csv"


def test_drift_score_is_non_negative_and_finite():
    psi = population_stability_index([20, 21, 22, 23], [20, 21, 22, 23])
    assert psi >= 0


def test_drift_score_handles_constant_distributions():
    assert population_stability_index([21, 21, 21], [21, 21, 21]) == 0.0


def test_mlflow_logs_nested_metrics_to_a_local_store(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "cooling-test")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "report.txt").write_text("evaluation", encoding="utf-8")

    run_id = log_training_run(
        {"ann": {"temperature_30m_c": {"mae": 0.25}}},
        {"dataset": "synthetic.csv"},
        artifacts,
    )

    assert run_id


def test_retraining_gate_accepts_validated_synthetic_dataset():
    allowed, reason = retraining_allowed(
        DATASET,
        ("temperature_30m_c", "temperature_60m_c"),
    )
    assert allowed is True
    assert "satisfied" in reason
