from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.database.models import CoolingAlert

router = APIRouter()


@router.get("/alerts")
def list_alerts(limit: int = 100, db: Session = Depends(get_db)):
    return db.query(CoolingAlert).order_by(CoolingAlert.timestamp.desc()).limit(limit).all()