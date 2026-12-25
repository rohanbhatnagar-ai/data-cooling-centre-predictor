import os


def get_thresholds() -> dict[str, float]:
    return {
        "warning_temperature_c": float(os.getenv("WARNING_TEMPERATURE_C", "28.0")),
        "high_risk_temperature_c": float(os.getenv("HIGH_RISK_TEMPERATURE_C", "32.0")),
        "critical_temperature_c": float(os.getenv("CRITICAL_TEMPERATURE_C", "35.0")),
        "rapid_rise_threshold_c": float(os.getenv("RAPID_RISE_THRESHOLD_C", "1.5")),
    }