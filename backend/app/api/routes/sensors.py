from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.database.models import SensorReading

router = APIRouter()


@router.get("/sensors")
def list_sensors(limit: int = 100, db: Session = Depends(get_db)):
    return db.query(SensorReading).order_by(SensorReading.timestamp.desc()).limit(limit).all()