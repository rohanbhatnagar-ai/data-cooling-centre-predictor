from sqlalchemy import inspect

from backend.app.database.connection import Base, engine
from backend.app.database import models as _models


def test_database_tables_are_created():
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    assert {"sensor_readings", "predictions", "cooling_alerts", "model_metrics"} <= tables


def test_database_health_endpoint():
    from fastapi.testclient import TestClient
    from backend.app.main import app

    response = TestClient(app).get("/db-health")
    assert response.status_code == 200
    assert response.json()["database"] == "healthy"