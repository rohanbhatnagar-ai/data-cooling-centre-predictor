from backend.app.services.alert_service import calculate_risk


def calculate_cooling_risk(predicted_30m: float, predicted_60m: float, current: float) -> str:
    return calculate_risk(predicted_30m, predicted_60m, current)