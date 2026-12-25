from datetime import datetime, timezone
import numpy as np


def generate_reading(seed: int | None = None, timestamp: datetime | None = None) -> dict:
    rng = np.random.default_rng(seed)
    inlet = float(rng.normal(24.0, 1.2))
    outlet = float(inlet + rng.normal(7.0, 0.5))
    return {
        "timestamp": (timestamp or datetime.now(timezone.utc)).isoformat(),
        "data_source": "synthetic",
        "server_inlet_temperature_c": inlet,
        "server_outlet_temperature_c": outlet,
        "room_humidity_percent": float(np.clip(rng.normal(48.0, 3.0), 25.0, 70.0)),
        "airflow_rate_cfm": float(np.clip(rng.normal(9000.0, 500.0), 4000.0, 14000.0)),
        "cooling_power_kw": float(np.clip(rng.normal(80.0, 5.0), 20.0, 140.0)),
        "it_equipment_power_kw": float(np.clip(rng.normal(240.0, 20.0), 100.0, 500.0)),
        "compressor_pressure_bar": float(np.clip(rng.normal(7.0, 0.15), 4.0, 10.0)),
        "fan_speed_rpm": float(np.clip(rng.normal(3000.0, 150.0), 800.0, 5000.0)),
        "outside_temperature_c": float(rng.normal(30.0, 2.0)),
        "cooling_setpoint_c": 21.0,
    }