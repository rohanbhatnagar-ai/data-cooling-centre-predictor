from fastapi.testclient import TestClient

from backend.app.api.routes import model_metrics
from backend.app.api.routes import predictions as prediction_routes
from backend.app.main import app


client = TestClient(app)


def test_root_and_health():
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "healthy"


def test_frontend_origin_can_call_api():
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_metrics_endpoint_exposes_evaluation_report_rows(tmp_path, monkeypatch):
    report_path = tmp_path / "evaluation_metrics.json"
    report_path.write_text(
        '{"ann":{"temperature_30m_c":{"mae":0.2,"rmse":0.3,"r2":0.8}},'
        '"persistence_baseline":{"temperature_30m_c":{"mae":0.4,"rmse":0.5,"r2":0.6}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(model_metrics, "EVALUATION_METRICS_PATH", report_path)

    response = client.get("/metrics")

    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 2
    assert rows[0]["mae"] == 0.2
    assert rows[1]["mae"] == 0.4


def test_invalid_sensor_payload_is_rejected():
    response = client.post("/predict", json={"room_humidity_percent": -1})
    assert response.status_code == 422


def test_invalid_history_rows_are_rejected():
    payload = {
        "server_inlet_temperature_c": 25.0,
        "server_outlet_temperature_c": 32.0,
        "room_humidity_percent": 45.0,
        "airflow_rate_cfm": 9000.0,
        "cooling_power_kw": 80.0,
        "it_equipment_power_kw": 240.0,
        "compressor_pressure_bar": 7.0,
        "fan_speed_rpm": 3000.0,
        "outside_temperature_c": 30.0,
        "cooling_setpoint_c": 21.0,
        "history": [[25.0] * 9 for _ in range(12)],
    }

    assert client.post("/predict", json=payload).status_code == 422


def test_prediction_without_trained_model_is_explicitly_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(prediction_routes, "MODEL_PATH", tmp_path / "missing.keras")
    monkeypatch.setattr(prediction_routes, "SCALER_PATH", tmp_path / "missing.joblib")

    payload = {
        "data_source": "synthetic",
        "server_inlet_temperature_c": 25.0,
        "server_outlet_temperature_c": 32.0,
        "room_humidity_percent": 45.0,
        "airflow_rate_cfm": 9000.0,
        "cooling_power_kw": 80.0,
        "it_equipment_power_kw": 240.0,
        "compressor_pressure_bar": 7.0,
        "fan_speed_rpm": 3000.0,
        "outside_temperature_c": 30.0,
        "cooling_setpoint_c": 21.0,
        "history": [[25.0, 32.0, 45.0, 9000.0, 80.0, 240.0, 7.0, 3000.0, 30.0, 21.0] for _ in range(12)],
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 503
    assert "No trained ANN" in response.json()["detail"]