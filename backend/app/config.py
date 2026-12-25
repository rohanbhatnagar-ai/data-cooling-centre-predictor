import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

APP_NAME = os.getenv("APP_NAME", "Data Center Cooling Failure Predictor")
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{PROJECT_ROOT / 'cooling.db'}",
)
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "ml" / "artifacts" / "ann_model.keras"))
SCALER_PATH = Path(os.getenv("SCALER_PATH", PROJECT_ROOT / "ml" / "artifacts" / "scaler.joblib"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

WARNING_TEMPERATURE_C = float(os.getenv("WARNING_TEMPERATURE_C", "28.0"))
HIGH_RISK_TEMPERATURE_C = float(os.getenv("HIGH_RISK_TEMPERATURE_C", "32.0"))
CRITICAL_TEMPERATURE_C = float(os.getenv("CRITICAL_TEMPERATURE_C", "35.0"))
RAPID_RISE_THRESHOLD_C = float(os.getenv("RAPID_RISE_THRESHOLD_C", "1.5"))