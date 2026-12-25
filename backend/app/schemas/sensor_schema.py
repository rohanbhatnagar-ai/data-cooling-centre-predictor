from datetime import datetime
from math import isfinite
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ml.config import FEATURE_COLUMNS


class SensorReadingCreate(BaseModel):
    timestamp: datetime | None = None
    data_source: Literal["real", "synthetic"] = "real"
    server_inlet_temperature_c: float = Field(ge=-50, le=150)
    server_outlet_temperature_c: float = Field(ge=-50, le=150)
    room_humidity_percent: float = Field(ge=0, le=100)
    airflow_rate_cfm: float = Field(ge=0)
    cooling_power_kw: float = Field(ge=0)
    it_equipment_power_kw: float = Field(ge=0)
    compressor_pressure_bar: float = Field(ge=0)
    fan_speed_rpm: float = Field(ge=0)
    outside_temperature_c: float = Field(ge=-50, le=150)
    cooling_setpoint_c: float = Field(ge=-50, le=150)
    history: list[list[float]] | None = Field(default=None, min_length=12, max_length=12)

    @field_validator("history")
    @classmethod
    def validate_history_values(cls, history: list[list[float]] | None) -> list[list[float]] | None:
        if history is None:
            return None
        if any(len(step) != len(FEATURE_COLUMNS) for step in history):
            raise ValueError(f"Each history step must contain {len(FEATURE_COLUMNS)} sensor features")
        if any(not isfinite(value) for step in history for value in step):
            raise ValueError("Sensor history values must be finite")
        return history