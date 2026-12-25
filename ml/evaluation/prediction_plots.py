from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_training_loss_plot(history, output_dir: str | Path) -> None:
    if "loss" not in history.history:
        raise ValueError("Training history does not contain a loss series")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="training loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "training_loss.png", dpi=150)
    plt.close()


def save_evaluation_plots(history, y_true: np.ndarray, y_pred: np.ndarray, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if history is not None:
        save_training_loss_plot(history, output)

    for index, label in enumerate(("30-minute", "60-minute")):
        plt.figure(figsize=(8, 5))
        plt.plot(y_true[:, index], label="actual")
        plt.plot(y_pred[:, index], label="predicted")
        plt.xlabel("Chronological test sample")
        plt.ylabel("Temperature (C)")
        plt.title(f"{label} forecast")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output / f"{label.split('-')[0]}_minute_prediction.png", dpi=150)
        plt.close()