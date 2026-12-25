import json
import logging
from datetime import timedelta
from typing import Protocol

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.config import MODEL_PATH, SCALER_PATH
from backend.app.database.connection import SessionLocal
from backend.app.database.models import Prediction, SensorReading
from backend.app.schemas.sensor_schema import SensorReadingCreate
from backend.app.services.prediction_service import save_prediction
from ml.config import FEATURE_COLUMNS, HISTORY_STEPS, SAMPLE_INTERVAL_MINUTES
from mqtt.mqtt_config import MQTT_HOST, MQTT_PORT, MQTT_TOPIC

logger = logging.getLogger(__name__)


class CoolingPredictionModel(Protocol):
    def predict(self, history: list[list[float]]) -> list[float]:
        ...


def ingest_payload(payload: dict, db: Session) -> SensorReading:
    validated = SensorReadingCreate.model_validate(payload)
    if validated.data_source != "synthetic":
        raise ValueError("MQTT ingest only accepts readings explicitly labelled synthetic")

    reading = SensorReading(
        timestamp=validated.timestamp,
        data_source="synthetic",
        **validated.model_dump(exclude={"timestamp", "data_source", "history"}),
    )
    db.add(reading)
    db.commit()
    db.refresh(reading)
    return reading


def predict_from_history(
    db: Session,
    reading: SensorReading,
    predictor: CoolingPredictionModel,
) -> Prediction | None:
    history_rows = (
        db.query(SensorReading)
        .filter(SensorReading.data_source == reading.data_source)
        .order_by(SensorReading.timestamp.desc())
        .limit(HISTORY_STEPS)
        .all()
    )
    history_rows.reverse()
    if len(history_rows) != HISTORY_STEPS or history_rows[-1].id != reading.id:
        return None

    timestamps = [row.timestamp for row in history_rows]
    expected_interval = timedelta(minutes=SAMPLE_INTERVAL_MINUTES)
    if any(
        later - earlier != expected_interval
        for earlier, later in zip(timestamps, timestamps[1:])
    ):
        return None

    history = [
        [getattr(row, column) for column in FEATURE_COLUMNS]
        for row in history_rows
    ]
    temperatures = predictor.predict(history)
    if len(temperatures) != 2:
        raise ValueError("Cooling predictor must return both forecast horizons")
    return save_prediction(db, reading, temperatures[0], temperatures[1])


def run_subscriber() -> None:
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError("paho-mqtt is required to subscribe to sensor readings") from exc

    predictor = None
    if MODEL_PATH.is_file() and SCALER_PATH.is_file():
        from ml.inference.predict import CoolingPredictor

        predictor = CoolingPredictor(MODEL_PATH, SCALER_PATH)
    else:
        logger.warning("No trained ANN/scaler found; MQTT sensor readings will be stored without predictions")

    def on_message(client, userdata, message):
        db = SessionLocal()
        try:
            payload = json.loads(message.payload.decode("utf-8"))
            reading = ingest_payload(payload, db)
            if predictor is not None:
                prediction = predict_from_history(db, reading, predictor)
                if prediction is None:
                    logger.info("Stored sensor reading; waiting for 12 regularly spaced readings")
        except (KeyError, OSError, RuntimeError, SQLAlchemyError, TypeError, ValueError) as exc:
            db.rollback()
            logger.warning("Rejected MQTT message: %s", exc)
        finally:
            db.close()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.subscribe(MQTT_TOPIC, qos=1)
    client.loop_forever()


if __name__ == "__main__":
    run_subscriber()