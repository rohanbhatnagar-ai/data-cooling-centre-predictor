"""Create lag, rolling, and multi-output forecast samples."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ml.config import (
    FEATURE_COLUMNS,
    HISTORY_STEPS,
    HORIZON_STEPS,
    TARGET_COLUMNS,
)
from ml.data_preprocessing import transform_features


def add_rolling_features(
    frame: pd.DataFrame,
    feature_columns: Iterable[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    engineered = frame.copy()
    for column in feature_columns:
        engineered[f"{column}_rolling_mean_6"] = (
            engineered[column].rolling(window=6, min_periods=1).mean()
        )
        engineered[f"{column}_rolling_std_6"] = (
            engineered[column].rolling(window=6, min_periods=1).std().fillna(0.0)
        )
    return engineered.replace([np.inf, -np.inf], np.nan)


def create_sequence_windows(
    frame: pd.DataFrame,
    scaler: StandardScaler,
    feature_columns: Iterable[str] = FEATURE_COLUMNS,
    target_columns: Iterable[str] = TARGET_COLUMNS,
    history_steps: int = HISTORY_STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    columns = list(feature_columns)
    targets = list(target_columns)
    frame = frame.reset_index(drop=True)
    scaled_features = transform_features(frame[columns], scaler).astype(np.float32)
    target_values = frame[targets].to_numpy(dtype=np.float32)
    valid_indices = [
        index for index in range(history_steps - 1, len(frame))
        if np.isfinite(target_values[index]).all()
    ]
    samples = [
        scaled_features[index - history_steps + 1:index + 1]
        for index in valid_indices
    ]
    output = [
        target_values[index].tolist()
        for index in valid_indices
    ]

    if not samples:
        raise ValueError("Not enough rows to create forecast sequences")
    return np.asarray(samples, dtype=np.float32), np.asarray(output, dtype=np.float32)
