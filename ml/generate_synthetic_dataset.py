"""Generate clearly-labelled demo data for local development.

This output is synthetic and must not be represented as real data-center
measurements or used to claim production model accuracy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "cooling_sensors_synthetic.csv"


def generate(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamp = pd.date_range("2025-01-01", periods=rows, freq="5min", tz="UTC")
    trend = np.linspace(0.0, 2.5, rows)
    cycle = 1.2 * np.sin(np.arange(rows) / 90.0)

    inlet = 21.5 + trend + cycle + rng.normal(0.0, 0.18, rows)
    outlet = inlet + 7.0 + 0.002 * np.arange(rows) + rng.normal(0.0, 0.25, rows)
    humidity = np.clip(48.0 - 0.3 * trend + rng.normal(0.0, 2.0, rows), 25.0, 70.0)
    airflow = np.clip(9800.0 - 80.0 * trend + rng.normal(0.0, 180.0, rows), 4000.0, 14000.0)
    cooling_power = np.clip(80.0 + 0.8 * trend + rng.normal(0.0, 2.0, rows), 20.0, 140.0)
    it_power = np.clip(240.0 + 10.0 * np.sin(np.arange(rows) / 160.0) + rng.normal(0.0, 5.0, rows), 100.0, 500.0)
    pressure = np.clip(6.8 - 0.004 * trend + rng.normal(0.0, 0.08, rows), 4.0, 10.0)
    fan_speed = np.clip(3000.0 + 90.0 * trend + rng.normal(0.0, 60.0, rows), 800.0, 5000.0)
    outside = 30.0 + 2.0 * np.sin(np.arange(rows) / 210.0) + rng.normal(0.0, 0.5, rows)
    setpoint = np.full(rows, 21.0)

    # Targets are future temperature values aligned to the timestamp index.
    temperature_30m_c = np.roll(inlet, -6)
    temperature_60m_c = np.roll(inlet, -12)
    temperature_30m_c[-6:] = np.nan
    temperature_60m_c[-12:] = np.nan

    frame = pd.DataFrame({
        "timestamp": timestamp,
        "server_inlet_temperature_c": inlet,
        "server_outlet_temperature_c": outlet,
        "room_humidity_percent": humidity,
        "airflow_rate_cfm": airflow,
        "cooling_power_kw": cooling_power,
        "it_equipment_power_kw": it_power,
        "compressor_pressure_bar": pressure,
        "fan_speed_rpm": fan_speed,
        "outside_temperature_c": outside,
        "cooling_setpoint_c": setpoint,
        "temperature_30m_c": temperature_30m_c,
        "temperature_60m_c": temperature_60m_c,
        "data_source": "synthetic",
    })
    frame.attrs["description"] = "Synthetic demo telemetry; not real operational data"
    return frame


def main() -> int:
    frame = generate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(frame)} labelled synthetic rows to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
