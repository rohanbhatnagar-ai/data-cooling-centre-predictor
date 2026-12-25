import json

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.database.connection import get_db
from backend.app.database.models import ModelMetric
from ml.config import ARTIFACT_DIR

router = APIRouter()
EVALUATION_METRICS_PATH = ARTIFACT_DIR / "evaluation" / "evaluation_metrics.json"


@router.get("/metrics")
def list_metrics(db: Session = Depends(get_db)):
    stored_metrics = db.query(ModelMetric).order_by(ModelMetric.timestamp.desc()).all()
    if stored_metrics or not EVALUATION_METRICS_PATH.is_file():
        return stored_metrics

    report = json.loads(EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))
    rows = []
    for model_name in ("ann", "persistence_baseline"):
        for horizon, metrics in report[model_name].items():
            rows.append({
                "id": f"{model_name}:{horizon}",
                "horizon": f"{model_name}: {horizon}",
                **metrics,
            })
    return rows