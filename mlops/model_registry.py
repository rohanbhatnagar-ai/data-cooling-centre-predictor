import os


def register_model(model_uri: str, name: str = "cooling-temperature-ann") -> str:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow is required for model registry operations") from exc

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    result = mlflow.register_model(model_uri=model_uri, name=name)
    return str(result.version)