
"""Validate a sensor telemetry CSV and report quality issues.

The validator is deliberately conservative: it does not infer, rename, or
fabricate missing columns.  A real dataset must pass with an explicit schema.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


CANONICAL_COLUMNS = {
    "timestamp": {"timestamp", "datetime", "date_time", "time"},
    "server_inlet_temperature_c": {"server_inlet_temperature_c", "inlet_temperature_c", "server_inlet_temp"},
    "server_outlet_temperature_c": {"server_outlet_temperature_c", "outlet_temperature_c", "server_outlet_temp"},
    "room_humidity_percent": {"room_humidity_percent", "humidity_percent", "room_humidity"},
    "airflow_rate_cfm": {"airflow_rate_cfm", "airflow_cfm", "airflow"},
    "cooling_power_kw": {"cooling_power_kw", "cooling_power"},
    "it_equipment_power_kw": {"it_equipment_power_kw", "it_power_kw", "it_power"},
    "compressor_pressure_bar": {"compressor_pressure_bar", "compressor_pressure"},
    "fan_speed_rpm": {"fan_speed_rpm", "fan_speed"},
    "outside_temperature_c": {"outside_temperature_c", "outside_temp_c", "outside_temperature"},
    "cooling_setpoint_c": {"cooling_setpoint_c", "setpoint_c", "cooling_setpoint"},
}


def validate_dataset(csv_path: str | Path) -> dict:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)
    normalized = {str(column).strip().lower(): column for column in frame.columns}

    mapped = {}
    missing = []
    for canonical, aliases in CANONICAL_COLUMNS.items():
        match = next((normalized[alias] for alias in aliases if alias in normalized), None)
        if match is None:
            missing.append(canonical)
        else:
            mapped[canonical] = match

    duplicate_count = int(frame.duplicated().sum())
    missing_counts = frame.isna().sum().to_dict()
    report = {
        "file": str(path),
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "mapped_columns": mapped,
        "missing_required_columns": missing,
        "duplicate_rows": duplicate_count,
        "missing_values": {key: int(value) for key, value in missing_counts.items() if value},
        "dtypes": {key: str(value) for key, value in frame.dtypes.items()},
    }

    timestamp_source = mapped.get("timestamp")
    if timestamp_source:
        parsed = pd.to_datetime(frame[timestamp_source], errors="coerce", utc=True)
        valid = parsed.dropna()
        ordered_unique = valid.drop_duplicates().sort_values()
        diffs = ordered_unique.diff().dropna()
        median_frequency = diffs.median() if not diffs.empty else None

        report["timestamp_parse_failures"] = int(parsed.isna().sum())
        report["duplicate_timestamps"] = int(valid.duplicated().sum())
        report["timestamps_monotonic"] = bool(valid.is_monotonic_increasing)
        report["timestamp_frequency_median"] = (
            str(median_frequency) if median_frequency is not None else None
        )
        report["timestamp_frequency_deviation_count"] = (
            int((diffs != median_frequency).sum()) if median_frequency is not None else 0
        )
        report["timestamp_range_start"] = (
            str(ordered_unique.iloc[0]) if not ordered_unique.empty else None
        )
        report["timestamp_range_end"] = (
            str(ordered_unique.iloc[-1]) if not ordered_unique.empty else None
        )

    targets = [
        column for column in frame.columns
        if str(column).lower() in {"temperature_30m_c", "temperature_60m_c", "server_inlet_temperature_30m_c", "server_inlet_temperature_60m_c"}
    ]
    report["target_columns"] = targets
    report["missing_target_columns"] = [
        column for column in ("temperature_30m_c", "temperature_60m_c")
        if column not in frame.columns
    ]
    if "data_source" in frame.columns:
        source_counts = frame["data_source"].fillna("<missing>").astype(str).value_counts()
        report["data_source_counts"] = {
            str(source): int(count) for source, count in source_counts.items()
        }
    return report


def main(argv: Iterable[str] | None = None) -> int:
    arguments = list(argv or sys.argv[1:])
    if not arguments:
        print("Usage: python ml/data_validation.py <csv-path>")
        return 2

    for argument in arguments:
        try:
            report = validate_dataset(argument)
            print(json.dumps(report, indent=2))
        except Exception as exc:
            print(json.dumps({"file": argument, "error": str(exc)}, indent=2))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
