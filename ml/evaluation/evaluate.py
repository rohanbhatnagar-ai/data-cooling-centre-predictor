import json
from pathlib import Path

import joblib

from ml.data_preprocessing import chronological_split, load_and_clean
from ml.feature_engineering import create_sequence_windows
from ml.models.baseline_model import persistence_forecast
from ml.evaluation.metrics import calculate_metrics
from ml.evaluation.prediction_plots import save_evaluation_plots
from mlops.mlflow_tracking import log_training_run


def evaluate_ann(model_path: str, scaler_path: str, dataset_path: str, output_dir: str) -> dict:
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for ANN evaluation") from exc

    frame = load_and_clean(dataset_path)
    train, validation, test = chronological_split(frame)
    saved_scaler = joblib.load(scaler_path)
    x_test, y_test = create_sequence_windows(test, saved_scaler)

    model = keras.models.load_model(model_path)
    y_pred = model.predict(x_test, verbose=0)
    metrics = calculate_metrics(y_test, y_pred)
    baseline_pred = persistence_forecast(x_test, saved_scaler)
    baseline_metrics = calculate_metrics(y_test, baseline_pred)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data_source_counts = {}
    if "data_source" in frame.columns:
        counts = frame["data_source"].fillna("<missing>").astype(str).value_counts()
        data_source_counts = {str(source): int(count) for source, count in counts.items()}
    report = {
        "ann": metrics,
        "persistence_baseline": baseline_metrics,
        "ann_beats_persistence_by_mae": {
            horizon: metrics[horizon]["mae"] < baseline_metrics[horizon]["mae"]
            for horizon in metrics
        },
        "dataset": {
            "file": Path(dataset_path).name,
            "data_source_counts": data_source_counts,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
        },
        "test_samples": int(len(y_test)),
    }
    (output / "evaluation_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    save_evaluation_plots(None, y_test, y_pred, output)
    report["mlflow_run_id"] = log_training_run(
        metrics={
            "ann": metrics,
            "persistence_baseline": baseline_metrics,
        },
        params={
            "dataset": Path(dataset_path).name,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "test_samples": len(y_test),
        },
        artifact_dir=Path(model_path).resolve().parent,
    )
    (output / "evaluation_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report