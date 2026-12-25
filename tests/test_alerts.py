from backend.app.services.alert_service import calculate_risk


def test_normal_risk_at_low_temperature():
    assert calculate_risk(27.0, 27.5, 27.0) == "NORMAL"


def test_rapid_rise_is_warning():
    assert calculate_risk(28.0, 29.0, 27.0) == "WARNING"


def test_warning_temperature_threshold():
    assert calculate_risk(28.0, 27.5, 27.9) == "WARNING"


def test_high_risk_threshold():
    assert calculate_risk(33.0, 33.5, 30.0) == "HIGH_RISK"


def test_critical_risk_threshold():
    assert calculate_risk(36.0, 36.5, 31.0) == "CRITICAL"


def test_anomaly_detection_flags_only_the_outlier():
    from monitoring.anomaly_detection import detect_sensor_anomalies

    flags = detect_sensor_anomalies([20.0, 20.1, 19.9, 20.0, 50.0])
    assert flags[-1] is True
    assert sum(flags) == 1