from pathlib import Path

import pandas as pd


MINIMUM_VALIDATED_ROWS = 5000


def retraining_allowed(dataset_path: str | Path, target_columns: tuple[str, ...]) -> tuple[bool, str]:
    path = Path(dataset_path)
    if not path.is_file():
        return False, f"Dataset not found: {path}"

    frame = pd.read_csv(path)
    missing = [column for column in target_columns if column not in frame.columns]
    if missing:
        return False, f"Missing targets: {missing}"

    target_coverage = frame[list(target_columns)].notna().mean().min()
    if len(frame) < MINIMUM_VALIDATED_ROWS:
        return False, f"Requires at least {MINIMUM_VALIDATED_ROWS} rows; found {len(frame)}"
    if target_coverage < 0.95:
        return False, f"Target coverage is below 95 percent: {target_coverage:.3f}"
    return True, "Retraining prerequisites satisfied"