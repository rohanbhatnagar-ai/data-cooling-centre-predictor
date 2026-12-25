import numpy as np


def population_stability_index(reference: list[float], current: list[float], bins: int = 10) -> float:
    reference_array = np.asarray(reference, dtype=float)
    current_array = np.asarray(current, dtype=float)
    if len(reference_array) == 0 or len(current_array) == 0:
        raise ValueError("Reference and current drift samples must not be empty")
    if bins < 2:
        raise ValueError("PSI requires at least two bins")
    if not np.isfinite(reference_array).all() or not np.isfinite(current_array).all():
        raise ValueError("Drift samples must contain only finite values")

    minimum = min(reference_array.min(), current_array.min())
    maximum = max(reference_array.max(), current_array.max())
    if minimum == maximum:
        minimum -= 0.5
        maximum += 0.5
    edges = np.linspace(
        minimum,
        maximum,
        bins + 1,
    )
    reference_counts = np.histogram(reference_array, bins=edges)[0].astype(float)
    current_counts = np.histogram(current_array, bins=edges)[0].astype(float)
    reference_share = np.clip(reference_counts / reference_counts.sum(), 1e-6, None)
    current_share = np.clip(current_counts / current_counts.sum(), 1e-6, None)
    psi = np.sum((current_share - reference_share) * np.log(current_share / reference_share))
    return float(psi)