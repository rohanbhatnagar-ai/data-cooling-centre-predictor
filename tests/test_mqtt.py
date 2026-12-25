from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database.connection import Base
from backend.app.database.models import Prediction
from mqtt.mqtt_subscriber import ingest_payload, predict_from_history
from mqtt.sensor_simulator import generate_reading


def test_simulator_payload_is_explicitly_synthetic():
    payload = generate_reading(seed=42)
    assert payload["data_source"] == "synthetic"
    assert payload["timestamp"]
    assert "server_inlet_temperature_c" in payload


def test_simulator_accepts_a_virtual_sample_timestamp():
    sample_timestamp = datetime(2025, 1, 1, tzinfo=timezone.utc)

    payload = generate_reading(seed=42, timestamp=sample_timestamp)

    assert payload["timestamp"] == sample_timestamp.isoformat()


def test_mqtt_ingest_persists_synthetic_reading():
    payload = generate_reading(seed=7)
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()
    try:
        reading = ingest_payload(payload, db)
        assert reading.id is not None
        assert reading.data_source == "synthetic"
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_mqtt_history_generates_prediction_only_when_cadence_is_valid():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    test_session = sessionmaker(bind=engine)()
    start = datetime.now(timezone.utc) - timedelta(minutes=55)

    class StubPredictor:
        def predict(self, history):
            assert len(history) == 12
            assert len(history[-1]) == 10
            return [25.0, 26.0]

    try:
        reading = None
        for index in range(12):
            payload = generate_reading(seed=index)
            payload["timestamp"] = (start + timedelta(minutes=5 * index)).isoformat()
            reading = ingest_payload(payload, test_session)

        prediction = predict_from_history(test_session, reading, StubPredictor())

        assert prediction is not None
        assert prediction.temperature_30m_c == 25.0
        assert prediction.temperature_60m_c == 26.0
        assert test_session.query(Prediction).count() == 1
    finally:
        test_session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_mqtt_history_does_not_predict_for_irregular_cadence():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    test_session = sessionmaker(bind=engine)()
    start = datetime.now(timezone.utc) - timedelta(minutes=55)

    class UnexpectedPredictor:
        def predict(self, history):
            raise AssertionError("Predictor must not run for irregular timestamps")

    try:
        reading = None
        for index in range(12):
            sample_timestamp = start + timedelta(minutes=5 * index)
            if index == 6:
                sample_timestamp += timedelta(minutes=1)
            payload = generate_reading(seed=index, timestamp=sample_timestamp)
            reading = ingest_payload(payload, test_session)

        assert predict_from_history(test_session, reading, UnexpectedPredictor()) is None
        assert test_session.query(Prediction).count() == 0
    finally:
        test_session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
