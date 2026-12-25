from dataclasses import dataclass


@dataclass(frozen=True)
class AnnConfig:
    history_steps: int = 12
    feature_count: int = 10
    hidden_units: tuple[int, ...] = (128, 64, 32)
    output_count: int = 2
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 100
    validation_patience: int = 15
    artifact_name: str = "ann_model.keras"