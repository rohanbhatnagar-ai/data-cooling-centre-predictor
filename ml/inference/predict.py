import json
from pathlib import Path

import joblib
import numpy as np

from ml.config import ARTIFACT_DIR, FEATURE_COLUMNS
from ml.data_preprocessing import transform_features


class CoolingPredictor:
    def __init__(
        self,
        model_path: str | Path = ARTIFACT_DIR / "ann_model.keras",
        scaler_path: str | Path = ARTIFACT_DIR / "scaler.joblib",
    ):
        try:
            from tensorflow import keras
        except ImportError as exc:
            raise RuntimeError("TensorFlow is required for ANN inference") from exc

        model_file = Path(model_path)
        scaler_file = Path(scaler_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"Trained model not found: {model_file}")
        if not scaler_file.is_file():
            raise FileNotFoundError(f"Scaler not found: {scaler_file}")

        self.model = keras.models.load_model(model_file)
        self.scaler = joblib.load(scaler_file)

    def predict(self, history: list[list[float]]) -> list[float]:
        if len(history) != 12:
            raise ValueError("Exactly 12 historical time steps are required")
        if any(len(row) != len(FEATURE_COLUMNS) for row in history):
            raise ValueError("Each history row must contain 10 sensor features")

        array = np.asarray(history, dtype=np.float32)
        flat_shape = array.reshape(-1, len(FEATURE_COLUMNS))
        scaled = transform_features(flat_shape, self.scaler).reshape(array.shape)
        result = self.model.predict(scaled[np.newaxis, ...], verbose=0)[0]
        return [float(result[0]), float(result[1])]