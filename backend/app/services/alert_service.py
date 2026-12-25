from backend.app.config import (
    CRITICAL_TEMPERATURE_C,
    HIGH_RISK_TEMPERATURE_C,
    RAPID_RISE_THRESHOLD_C,
    WARNING_TEMPERATURE_C,
)


def calculate_risk(predicted_30m: float, predicted_60m: float, current: float) -> str:
    maximum = max(predicted_30m, predicted_60m)
    rise = maximum - current

    if maximum >= CRITICAL_TEMPERATURE_C:
        return "CRITICAL"
    if maximum >= HIGH_RISK_TEMPERATURE_C:
        return "HIGH_RISK"
    if maximum >= WARNING_TEMPERATURE_C or rise >= RAPID_RISE_THRESHOLD_C:
        return "WARNING"
    return "NORMAL"


def alert_message(risk_level: str, predicted_30m: float, predicted_60m: float) -> str:
    if risk_level == "NORMAL":
        return "Cooling conditions are within configured limits."
    return (
        f"{risk_level.replace('_', ' ')} cooling risk: "
        f"forecast temperatures are {predicted_30m:.1f} C at 30 minutes "
        f"and {predicted_60m:.1f} C at 60 minutes."
    )