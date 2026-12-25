from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.app.database.models import CoolingAlert, Prediction, SensorReading
from backend.app.schemas.sensor_schema import SensorReadingCreate
from backend.app.services.alert_service import alert_message, calculate_risk


def save_reading(db: Session, payload: SensorReadingCreate) -> SensorReading:
    reading = SensorReading(
        timestamp=payload.timestamp or datetime.now(timezone.utc),
        data_source=payload.data_source,
        **payload.model_dump(exclude={"timestamp", "data_source", "history"}),
    )
    db.add(reading)
    db.commit()
    db.refresh(reading)
    return reading


def save_prediction(
    db: Session,
    reading: SensorReading,
    temperature_30m_c: float,
    temperature_60m_c: float,
) -> Prediction:
    risk = calculate_risk(
        temperature_30m_c,
        temperature_60m_c,
        reading.server_inlet_temperature_c,
    )
    prediction = Prediction(
        sensor_reading_id=reading.id,
        temperature_30m_c=temperature_30m_c,
        temperature_60m_c=temperature_60m_c,
        risk_level=risk,
    )
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    if risk != "NORMAL":
        db.add(CoolingAlert(
            prediction_id=prediction.id,
            risk_level=risk,
            message=alert_message(risk, temperature_30m_c, temperature_60m_c),
        ))
        db.commit()
    return prediction