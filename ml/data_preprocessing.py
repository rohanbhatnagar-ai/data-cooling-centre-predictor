"""Chronological data cleaning and train/validation/test splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ml.config import (
    FEATURE_COLUMNS,
    SAMPLE_INTERVAL_MINUTES,
    TARGET_COLUMNS,
    TIMESTAMP_COLUMN,
)


def load_and_clean(
    csv_path: str | Path,
    feature_columns: Iterable[str] = FEATURE_COLUMNS,
    target_columns: Iterable[str] = TARGET_COLUMNS,
) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)
    frame[TIMESTAMP_COLUMN] = pd.to_datetime(frame[TIMESTAMP_COLUMN], utc=True, errors="coerce")
    frame = frame.dropna(subset=[TIMESTAMP_COLUMN]).sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    frame = frame.drop_duplicates()
    if frame[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError("Dataset contains conflicting rows with duplicate timestamps")
    timestamp_differences = frame[TIMESTAMP_COLUMN].diff().dropna()
    expected_interval = pd.Timedelta(minutes=SAMPLE_INTERVAL_MINUTES)
    irregular_intervals = timestamp_differences != expected_interval
    if irregular_intervals.any():
        raise ValueError(
            f"Expected timestamps every {SAMPLE_INTERVAL_MINUTES} minutes; "
            f"found {int(irregular_intervals.sum())} intervals with a different duration"
        )

    numeric_columns = list(feature_columns) + list(target_columns)
    missing = [column for column in numeric_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")

    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return frame


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions leave no test data")

    frame = frame.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    train_end = int(len(frame) * train_fraction)
    validation_end = int(len(frame) * (train_fraction + validation_fraction))
    train = frame.iloc[:train_end].copy()
    validation = frame.iloc[train_end:validation_end].copy()
    test = frame.iloc[validation_end:].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Dataset is too small for chronological train/validation/test splits")
    return train, validation, test


def fit_scaler(
    train: pd.DataFrame,
    feature_columns: Iterable[str] = FEATURE_COLUMNS,
) -> tuple[StandardScaler, np.ndarray, np.ndarray]:
    columns = list(feature_columns)
    values = train[columns].to_numpy(dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    all_missing = np.isnan(values).all(axis=0)
    if all_missing.any():
        missing_columns = [column for column, missing in zip(columns, all_missing) if missing]
        raise ValueError(f"Training partition has no values for features: {missing_columns}")

    imputation_values = np.nanmedian(values, axis=0)
    lower_bounds = np.nanquantile(values, 0.01, axis=0)
    upper_bounds = np.nanquantile(values, 0.99, axis=0)
    prepared = np.where(np.isnan(values), imputation_values, values)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(prepared)
    scaler.imputation_values_ = imputation_values
    scaler.outlier_lower_bounds_ = lower_bounds
    scaler.outlier_upper_bounds_ = upper_bounds
    scaler.outlier_counts_ = (
        (values < lower_bounds) | (values > upper_bounds)
    ).sum(axis=0)
    return scaler, train_scaled, values.astype(np.float32)


def transform_features(
    features: pd.DataFrame | np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    imputation_values = getattr(scaler, "imputation_values_", None)
    if imputation_values is None:
        raise ValueError("Scaler is missing fitted imputation parameters; retrain the model")

    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != scaler.n_features_in_:
        raise ValueError(
            f"Expected a 2D feature array with {scaler.n_features_in_} columns"
        )
    values = values.copy()
    values[~np.isfinite(values)] = np.nan
    values = np.where(np.isnan(values), imputation_values, values)
    return scaler.transform(values)
