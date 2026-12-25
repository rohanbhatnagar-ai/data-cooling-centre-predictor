import os
from pathlib import Path


def log_training_run(metrics: dict, params: dict, artifact_dir: str | Path) -> str:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow is required for experiment tracking") from exc

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        tracking_uri = (
            Path.home() / ".mlflow" / "data-center-cooling-failure"
        ).as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "data-center-cooling-failure"))
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(_flatten_metrics(metrics))
        mlflow.log_artifacts(str(artifact_dir))
        return run.info.run_id


def _flatten_metrics(metrics: dict, prefix: str = "") -> dict[str, float]:
    flattened = {}
    for key, value in metrics.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(_flatten_metrics(value, name))
        elif value is None:
            continue
        elif isinstance(value, (int, float)):
            flattened[name] = float(value)
        else:
            raise TypeError(f"MLflow metric {name} must be numeric or nested")
    return flattened