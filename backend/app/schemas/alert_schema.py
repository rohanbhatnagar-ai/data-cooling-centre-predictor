from datetime import datetime

from pydantic import BaseModel


class CoolingAlertResponse(BaseModel):
    id: int
    prediction_id: int
    timestamp: datetime
    risk_level: str
    message: str