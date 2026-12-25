from __future__ import annotations

import numpy as np


def detect_sensor_anomalies(values: list[float], z_limit: float = 3.5) -> list[bool]:
    array = np.asarray(values, dtype=float)
    if len(array) < 2:
        return [False] * len(array)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    if mad == 0:
        return [False] * len(array)
    modified_z_scores = 0.6745 * np.abs((array - median) / mad)
    z_scores = modified_z_scores
    return (z_scores > z_limit).tolist()
