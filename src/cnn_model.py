"""
Lightweight CNN for gesture classification — Conv2D, pooling, dropout, dense, softmax only.

Designed for small input maps (e.g. 96x96x1) and low latency on CPU/GPU.
"""

from __future__ import annotations

from typing import List

from tensorflow import keras
from tensorflow.keras import layers


def build_gesture_cnn(
    input_shape: tuple,
    num_classes: int,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Compact stack: blocks of Conv -> ReLU -> MaxPool, dropout, then Flatten -> Dense -> Softmax.
    """
    inputs = keras.Input(shape=input_shape, name="hand_image")
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="gesture_probs")(x)

    model = keras.Model(inputs, outputs, name="gesture_link_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_weight_auto(counts: List[int]) -> dict:
    """Inverse-frequency weights to balance uneven folder sizes."""
    total = sum(counts)
    n = len(counts)
    weights = {}
    for i, c in enumerate(counts):
        weights[i] = (total / (n * max(c, 1))) if total > 0 else 1.0
    return weights
