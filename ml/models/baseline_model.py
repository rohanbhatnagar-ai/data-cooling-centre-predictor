"""Simple persistence baseline."""

import numpy as np


def persistence_forecast(x: np.ndarray, train_scaler) -> np.ndarray:
    """Predict both horizons as the latest scaled inlet temperature."""
    if x.ndim != 3:
        raise ValueError("Expected an array shaped (samples, history_steps, features)")

    latest_scaled_inlet = x[:, -1, 0]
    latest_inlet = train_scaler.inverse_transform(
        np.column_stack([
            latest_scaled_inlet,
            np.zeros((len(latest_scaled_inlet), train_scaler.n_features_in_ - 1)),
        ])
    )[:, 0]
    return np.column_stack([latest_inlet, latest_inlet])