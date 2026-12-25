from datetime import datetime

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    sensor_reading_id: int
    temperature_30m_c: float
    temperature_60m_c: float
    risk_level: str
    timestamp: datetime