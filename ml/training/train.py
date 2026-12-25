import json
from pathlib import Path

import joblib

from ml.config import (
    ARTIFACT_DIR,
    DATASET_PATH,
    FEATURE_COLUMNS,
    HISTORY_STEPS,
)
from ml.data_preprocessing import chronological_split, fit_scaler, load_and_clean
from ml.evaluation.prediction_plots import save_training_loss_plot
from ml.feature_engineering import create_sequence_windows
from ml.models.ann_model import build_ann_model
from ml.training.callbacks import create_training_callbacks


def train(dataset_path: str | Path = DATASET_PATH) -> dict:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Use Python 3.11 and install requirements.txt."
        ) from exc

    tf.keras.utils.set_random_seed(42)
    frame = load_and_clean(dataset_path)
    train_frame, validation_frame, test_frame = chronological_split(frame)
    scaler, _, _ = fit_scaler(train_frame)

    x_train, y_train = create_sequence_windows(train_frame, scaler)
    x_validation, y_validation = create_sequence_windows(validation_frame, scaler)
    x_test, y_test = create_sequence_windows(test_frame, scaler)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "ann_model.keras"
    model = build_ann_model((HISTORY_STEPS, len(FEATURE_COLUMNS)))
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=100,
        batch_size=32,
        callbacks=create_training_callbacks(str(model_path), patience=15),
        verbose=2,
    )

    evaluation_dir = ARTIFACT_DIR / "evaluation"
    save_training_loss_plot(history, evaluation_dir)
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")
    (ARTIFACT_DIR / "feature_columns.json").write_text(
        json.dumps(FEATURE_COLUMNS, indent=2),
        encoding="utf-8",
    )
    (ARTIFACT_DIR / "dataset_shape.json").write_text(
        json.dumps({
            "train_samples": int(len(x_train)),
            "validation_samples": int(len(x_validation)),
            "test_samples": int(len(x_test)),
            "input_shape": [HISTORY_STEPS, len(FEATURE_COLUMNS)],
            "output_shape": [2],
            "training_feature_outlier_counts": {
                column: int(count)
                for column, count in zip(FEATURE_COLUMNS, scaler.outlier_counts_)
            },
        }, indent=2),
        encoding="utf-8",
    )
    return {
        "model_path": str(model_path),
        "train_samples": int(len(x_train)),
        "validation_samples": int(len(x_validation)),
        "test_samples": int(len(x_test)),
        "epochs_ran": len(history.history["loss"]),
        "training_loss_plot": str(evaluation_dir / "training_loss.png"),
    }


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))