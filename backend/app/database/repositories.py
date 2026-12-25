from sqlalchemy.orm import Session

from backend.app.database.models import (
    CoolingAlert,
    ModelMetric,
    Prediction,
    SensorReading,
)


class SensorRepository:
    def __init__(self, db: Session):
        self.db = db

    def latest(self, limit: int = 100) -> list[SensorReading]:
        return (
            self.db.query(SensorReading)
            .order_by(SensorReading.timestamp.desc())
            .limit(limit)
            .all()
        )


class PredictionRepository:
    def __init__(self, db: Session):
        self.db = db

    def latest(self, limit: int = 100) -> list[Prediction]:
        return (
            self.db.query(Prediction)
            .order_by(Prediction.timestamp.desc())
            .limit(limit)
            .all()
        )


class AlertRepository:
    def __init__(self, db: Session):
        self.db = db

    def latest(self, limit: int = 100) -> list[CoolingAlert]:
        return (
            self.db.query(CoolingAlert)
            .order_by(CoolingAlert.timestamp.desc())
            .limit(limit)
            .all()
        )


class MetricRepository:
    def __init__(self, db: Session):
        self.db = db

    def latest(self) -> list[ModelMetric]:
        return (
            self.db.query(ModelMetric)
            .order_by(ModelMetric.timestamp.desc())
            .all()
        )