from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.config import FEATURE_COLUMNS, TARGET_COLUMNS
from ml.data_preprocessing import (
    chronological_split,
    fit_scaler,
    load_and_clean,
    transform_features,
)
from ml.feature_engineering import create_sequence_windows


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "synthetic" / "cooling_sensors_synthetic.csv"


def test_load_clean_and_chronological_split():
    frame = load_and_clean(DATASET)
    assert len(frame) == 5000
    assert frame[TARGET_COLUMNS].isna().sum().to_dict() == {
        "temperature_30m_c": 6,
        "temperature_60m_c": 12,
    }

    train, validation, test = chronological_split(frame)

    assert len(train) > 0
    assert len(validation) > 0
    assert len(test) > 0
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()


def test_load_clean_rejects_timestamps_that_do_not_match_configured_cadence(tmp_path):
    rows = {
        "timestamp": ["2025-01-01T00:00:00Z", "2025-01-01T00:10:00Z"],
        **{column: [20.0, 21.0] for column in FEATURE_COLUMNS},
        **{column: [22.0, 23.0] for column in TARGET_COLUMNS},
    }
    dataset = tmp_path / "irregular.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)

    with pytest.raises(ValueError, match="Expected timestamps every 5 minutes"):
        load_and_clean(dataset)


def test_scaler_is_fitted_only_on_training_data():
    frame = load_and_clean(DATASET)
    train, validation, _ = chronological_split(frame)
    scaler, _, _ = fit_scaler(train)
    means = scaler.mean_

    assert means.shape == (10,)
    assert not np.allclose(means, validation.iloc[:, 1:11].to_numpy(dtype=float).mean(axis=0))


def test_scaler_imputes_and_clips_from_training_partition_only():
    features = np.arange(100, dtype=float).reshape(-1, 1) + np.arange(len(FEATURE_COLUMNS))
    train = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    train.loc[0, FEATURE_COLUMNS[0]] = np.nan
    scaler, _, _ = fit_scaler(train)

    validation = np.full((1, len(FEATURE_COLUMNS)), 50.0)
    validation[0, 0] = 10000.0
    validation[0, 1] = np.nan
    scaled = transform_features(validation, scaler)

    prepared = np.where(np.isnan(validation), scaler.imputation_values_, validation)
    assert np.isfinite(scaled).all()
    assert scaler.imputation_values_[1] == np.median(train[FEATURE_COLUMNS[1]])
    assert scaler.outlier_upper_bounds_[0] == np.nanquantile(train[FEATURE_COLUMNS[0]], 0.99)
    assert scaler.outlier_counts_[0] > 0
    assert np.allclose(scaled, scaler.transform(prepared))


def test_sequence_windows_have_ann_shapes():
    frame = load_and_clean(DATASET)
    train, _, _ = chronological_split(frame)
    scaler, _, _ = fit_scaler(train)
    x, y = create_sequence_windows(frame.iloc[:500].copy(), scaler)

    assert x.shape == (489, 12, 10)
    assert y.shape == (489, 2)


def test_sequence_windows_exclude_rows_without_future_targets():
    frame = load_and_clean(DATASET)
    train, _, test = chronological_split(frame)
    scaler, _, _ = fit_scaler(train)

    _, y_test = create_sequence_windows(test, scaler)

    assert np.isfinite(y_test).all()
    assert len(y_test) == len(test) - 11 - 12


def test_evaluation_metrics_are_real_and_horizon_specific():
    from ml.evaluation.metrics import calculate_metrics

    actual = np.array([[20.0, 21.0], [22.0, 23.0]], dtype=np.float32)
    predicted = np.array([[21.0, 22.0], [23.0, 24.0]], dtype=np.float32)
    metrics = calculate_metrics(actual, predicted)

    assert metrics["temperature_30m_c"]["mae"] == 1.0
    assert metrics["temperature_60m_c"]["mae"] == 1.0