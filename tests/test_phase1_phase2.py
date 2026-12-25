import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from ml.data_validation import validate_dataset


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "data" / "synthetic" / "cooling_sensors_synthetic.csv"


def test_synthetic_dataset_is_labelled_and_has_expected_schema():
    subprocess.run(
        [sys.executable, str(ROOT / "ml" / "generate_synthetic_dataset.py")],
        check=True,
        cwd=ROOT,
    )
    frame = pd.read_csv(SYNTHETIC)

    assert set(frame["data_source"].unique()) == {"synthetic"}
    assert "server_inlet_temperature_c" in frame.columns
    assert "temperature_30m_c" in frame.columns
    assert "temperature_60m_c" in frame.columns
    assert pd.to_datetime(frame["timestamp"], utc=True).is_monotonic_increasing


def test_validator_reports_synthetic_dataset_cadence_and_label_gaps():
    report = validate_dataset(SYNTHETIC)

    assert report["row_count"] == 5000
    assert report["timestamp_frequency_median"] == "0 days 00:05:00"
    assert report["timestamp_frequency_deviation_count"] == 0
    assert report["timestamps_monotonic"] is True
    assert report["duplicate_timestamps"] == 0
    assert report["missing_values"] == {
        "temperature_30m_c": 6,
        "temperature_60m_c": 12,
    }
    assert report["missing_target_columns"] == []
    assert report["data_source_counts"] == {"synthetic": 5000}


def test_dataset_validation_reports_missing_mappings(tmp_path):
    csv_path = tmp_path / "minimal.csv"
    csv_path.write_text(
        "timestamp,inlet_temperature_c\n"
        "2025-01-01 00:05:00,21\n"
        "2025-01-01 00:00:00,20\n"
        "2025-01-01 00:05:00,22\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(ROOT / "ml" / "data_validation.py"), str(csv_path)],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )

    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert "server_outlet_temperature_c" in report["missing_required_columns"]
    assert report["missing_target_columns"] == [
        "temperature_30m_c",
        "temperature_60m_c",
    ]
    assert report["duplicate_rows"] == 0
    assert report["duplicate_timestamps"] == 1
    assert report["timestamps_monotonic"] is False
    assert report["timestamp_frequency_median"] == "0 days 00:05:00"
