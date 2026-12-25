from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes.alerts import router as alerts_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.model_metrics import router as metrics_router
from backend.app.api.routes.predictions import router as predictions_router
from backend.app.api.routes.sensors import router as sensors_router
from backend.app.config import CORS_ORIGINS
from backend.app.database.connection import Base, engine
from backend.app.database import models as _models
from sqlalchemy import text


Base.metadata.create_all(bind=engine)

app = FastAPI(title="Data Center Cooling Failure Predictor", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(health_router)
app.include_router(predictions_router)
app.include_router(sensors_router)
app.include_router(alerts_router)
app.include_router(metrics_router)


@app.get("/prometheus")
def prometheus_metrics():
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
    from fastapi.responses import Response

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/db-health")
def database_health():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {"database": "healthy"}