"""Artificial Neural Network architecture for temperature forecasting."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorflow import keras


def build_ann_model(input_shape: tuple[int, int] = (12, 10)):
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Use Python 3.11 and install requirements.txt."
        ) from exc

    inputs = keras.Input(shape=input_shape, name="sensor_history")
    x = keras.layers.Flatten(name="flatten_history")(inputs)
    x = keras.layers.Dense(128, activation="relu", name="dense_128")(x)
    x = keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_32")(x)
    outputs = keras.layers.Dense(
        2,
        activation="linear",
        name="temperature_forecast",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="cooling_temperature_ann")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mean_squared_error",
        metrics=["mean_absolute_error"],
    )
    return model