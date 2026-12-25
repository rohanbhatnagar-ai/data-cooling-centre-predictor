from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "synthetic" / "cooling_sensors_synthetic.csv"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"

FEATURE_COLUMNS = [
    "server_inlet_temperature_c",
    "server_outlet_temperature_c",
    "room_humidity_percent",
    "airflow_rate_cfm",
    "cooling_power_kw",
    "it_equipment_power_kw",
    "compressor_pressure_bar",
    "fan_speed_rpm",
    "outside_temperature_c",
    "cooling_setpoint_c",
]

TARGET_COLUMNS = [
    "temperature_30m_c",
    "temperature_60m_c",
]

TIMESTAMP_COLUMN = "timestamp"
SAMPLE_INTERVAL_MINUTES = 5
HISTORY_STEPS = 12
HORIZON_STEPS = {
    "temperature_30m_c": 6,
    "temperature_60m_c": 12,
}
