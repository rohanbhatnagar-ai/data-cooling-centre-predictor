import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if y_true.shape != y_pred.shape:
        raise ValueError("Actual and predicted arrays must have the same shape")

    horizon_names = ["temperature_30m_c", "temperature_60m_c"]
    result = {}
    for index, name in enumerate(horizon_names):
        errors = y_true[:, index] - y_pred[:, index]
        result[name] = {
            "mae": float(mean_absolute_error(y_true[:, index], y_pred[:, index])),
            "rmse": float(np.sqrt(mean_squared_error(y_true[:, index], y_pred[:, index]))),
            "r2": float(r2_score(y_true[:, index], y_pred[:, index])) if len(errors) > 1 else None,
        }
    return result