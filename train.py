"""
Train the Gesture-Link CNN on dataset/<class> folders.

Outputs:
  models/gesture_cnn.keras — saved model
  models/class_names.json — label order (must match inference)
  training_outputs/ — loss/accuracy plots, confusion matrix PNG

Uses validation split, augmentation, metrics, and sklearn classification report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.cnn_model import build_gesture_cnn, class_weight_auto
from src.constants import CLASS_NAMES
from src.preprocess import PreprocessConfig


def load_dataset(dataset_root: Path, img_size: tuple):
    """Load grayscale PNGs; labels follow alphabetical folder order (CLASS_NAMES)."""
    images = []
    labels = []
    for idx, name in enumerate(CLASS_NAMES):
        folder = dataset_root / name
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.png")):
            im = tf.keras.utils.load_img(p, color_mode="grayscale", target_size=img_size)
            arr = tf.keras.utils.img_to_array(im).squeeze(-1)
            images.append(arr)
            labels.append(idx)
        for p in sorted(folder.glob("*.jpg")):
            im = tf.keras.utils.load_img(p, color_mode="grayscale", target_size=img_size)
            arr = tf.keras.utils.img_to_array(im).squeeze(-1)
            images.append(arr)
            labels.append(idx)

    if not images:
        raise SystemExit(
            f"No images found under {dataset_root}. Run collect_dataset.py first."
        )

    x = np.stack(images).astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=-1)
    y = np.array(labels, dtype=np.int32)
    return x, y


def augmentation_model(input_shape: tuple) -> keras.Model:
    """Lightweight on-GPU augmentation using Keras layers."""
    inp = keras.Input(shape=input_shape)
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomRotation(0.12)(x)
    x = layers.RandomZoom(0.08)(x)
    x = layers.RandomContrast(0.12)(x)
    return keras.Model(inp, x, name="augment")


def plot_history(history: keras.callbacks.History, out_dir: Path) -> None:
    hist = history.history
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist.get("loss", []), label="train")
    plt.plot(hist.get("val_loss", []), label="val")
    plt.title("Loss")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist.get("accuracy", []), label="train")
    plt.plot(hist.get("val_accuracy", []), label="val")
    plt.title("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "training_history.png", dpi=150)
    plt.close()


def plot_confusion(cm: np.ndarray, labels: list, out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion matrix")
    plt.colorbar()
    tick = np.arange(len(labels))
    plt.xticks(tick, labels, rotation=45, ha="right")
    plt.yticks(tick, labels)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Gesture-Link CNN")
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    cfg = PreprocessConfig()
    img_size = cfg.target_size

    x, y = load_dataset(args.dataset, img_size)
    class_counts = [int(np.sum(y == i)) for i in range(len(CLASS_NAMES))]
    print("Samples per class:", dict(zip(CLASS_NAMES, class_counts)))

    try:
        x_train, x_val, y_train, y_val = train_test_split(
            x, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        x_train, x_val, y_train, y_val = train_test_split(
            x, y, test_size=0.2, random_state=42
        )

    input_shape = x_train.shape[1:]
    model = build_gesture_cnn(input_shape, num_classes=len(CLASS_NAMES), learning_rate=args.lr)
    aug = augmentation_model(input_shape)

    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(args.batch)
        .prefetch(tf.data.AUTOTUNE)
    )

    cw = class_weight_auto(class_counts)
    sample_w_train = np.array([cw[int(i)] for i in y_train], dtype=np.float32)

    train_ds_w = tf.data.Dataset.from_tensor_slices((x_train, y_train, sample_w_train))
    train_ds_w = train_ds_w.shuffle(buffer_size=len(x_train)).batch(args.batch).prefetch(
        tf.data.AUTOTUNE
    )

    def map_aug_w(xb, yb, wb):
        xb = aug(xb, training=True)
        return xb, yb, wb

    train_ds_w = train_ds_w.map(map_aug_w, num_parallel_calls=tf.data.AUTOTUNE)

    early = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=8, restore_best_weights=True
    )
    reduce = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
    )

    history = model.fit(
        train_ds_w,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[early, reduce],
        verbose=1,
    )

    models_dir = ROOT / "models"
    out_dir = ROOT / "training_outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "gesture_cnn.keras"
    model.save(model_path)
    # Also save .h5 for realtime_prediction.py (load_model("models/gesture_model.h5"))
    model.save(models_dir / "gesture_model.h5")
    with open(models_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, indent=2)

    plot_history(history, out_dir)

    y_pred = np.argmax(model.predict(x_val, batch_size=args.batch, verbose=0), axis=1)
    cm = confusion_matrix(y_val, y_pred, labels=list(range(len(CLASS_NAMES))))
    plot_confusion(cm, CLASS_NAMES, out_dir / "confusion_matrix.png")

    present = sorted(set(y_val.tolist()) | set(y_pred.tolist()))
    report_names = [CLASS_NAMES[i] for i in present]
    report = classification_report(
        y_val,
        y_pred,
        labels=present,
        target_names=report_names,
        digits=4,
        zero_division=0,
    )
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved model to {model_path} and {models_dir / 'gesture_model.h5'}")


if __name__ == "__main__":
    main()
