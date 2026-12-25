from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.connection import Base


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    data_source: Mapped[str] = mapped_column(String(20), default="real")
    server_inlet_temperature_c: Mapped[float] = mapped_column(Float)
    server_outlet_temperature_c: Mapped[float] = mapped_column(Float)
    room_humidity_percent: Mapped[float] = mapped_column(Float)
    airflow_rate_cfm: Mapped[float] = mapped_column(Float)
    cooling_power_kw: Mapped[float] = mapped_column(Float)
    it_equipment_power_kw: Mapped[float] = mapped_column(Float)
    compressor_pressure_bar: Mapped[float] = mapped_column(Float)
    fan_speed_rpm: Mapped[float] = mapped_column(Float)
    outside_temperature_c: Mapped[float] = mapped_column(Float)
    cooling_setpoint_c: Mapped[float] = mapped_column(Float)

    predictions: Mapped[list["Prediction"]] = relationship(back_populates="sensor_reading")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sensor_reading_id: Mapped[int] = mapped_column(ForeignKey("sensor_readings.id"), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    temperature_30m_c: Mapped[float] = mapped_column(Float)
    temperature_60m_c: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(20))

    sensor_reading: Mapped[SensorReading] = relationship(back_populates="predictions")
    alerts: Mapped[list["CoolingAlert"]] = relationship(back_populates="prediction")


class CoolingAlert(Base):
    __tablename__ = "cooling_alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    risk_level: Mapped[str] = mapped_column(String(20))
    message: Mapped[str] = mapped_column(Text)

    prediction: Mapped[Prediction] = relationship(back_populates="alerts")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    horizon: Mapped[str] = mapped_column(String(30))
    mae: Mapped[float] = mapped_column(Float)
    rmse: Mapped[float] = mapped_column(Float)
    r2: Mapped[float] = mapped_column(Float)