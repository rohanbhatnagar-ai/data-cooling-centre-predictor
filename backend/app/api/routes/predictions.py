from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.config import MODEL_PATH, SCALER_PATH
from backend.app.database.connection import get_db
from backend.app.database.models import Prediction
from backend.app.schemas.sensor_schema import SensorReadingCreate
from backend.app.services.prediction_service import save_prediction, save_reading

router = APIRouter()


@router.post("/predict")
def predict(payload: SensorReadingCreate, db: Session = Depends(get_db)):
    if not MODEL_PATH.is_file() or not SCALER_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No trained ANN or scaler is available. Train and register a model first.",
        )
    if payload.history is None:
        raise HTTPException(status_code=422, detail="A 12-step sensor history is required.")

    try:
        from ml.inference.predict import CoolingPredictor

        temperatures = CoolingPredictor(MODEL_PATH, SCALER_PATH).predict(payload.history)
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Model inference unavailable: {exc}") from exc

    reading = save_reading(db, payload)
    prediction = save_prediction(db, reading, temperatures[0], temperatures[1])
    return {
        "sensor_reading_id": reading.id,
        "temperature_30m_c": prediction.temperature_30m_c,
        "temperature_60m_c": prediction.temperature_60m_c,
        "risk_level": prediction.risk_level,
        "timestamp": prediction.timestamp,
    }


@router.get("/predictions")
def list_predictions(limit: int = 100, db: Session = Depends(get_db)):
    return db.query(Prediction).order_by(Prediction.timestamp.desc()).limit(limit).all()