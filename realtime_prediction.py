"""
Gesture-Link — real-time CNN prediction + reliable system actions.

System control (PyAutoGUI only for volume — no pycaw):
  Palm      → 3x volumeup (audible volume increase)
  Fist      → 3x volumedown
  Peace     → playpause media key
  Three     → Ctrl++ browser zoom (+ optional Ctrl+scroll fallback)
  Thumbs Up → scroll up

Stability: confidence gate + multi-frame smoothing + 1s cooldown between actions.
On-screen flash shows the last triggered action name.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.constants import CLASS_NAMES
from src.gesture_actions import StabilityFilter
from src.preprocess import (
    PreprocessConfig,
    create_background_subtractor,
    extract_hand_pipeline,
    preprocess_for_cnn,
)
from src.system_actions import (
    ACTION_DISPLAY_NAMES,
    browser_zoom_in,
    play_pause,
    scroll_up,
    volume_down,
    volume_up,
)

# --- Tuning (CNN pipeline unchanged) ---
CONFIDENCE_THRESHOLD = 0.60
COOLDOWN_SECONDS = 1.0          # Minimum 1 second between fired actions
SMOOTH_FRAME_COUNT = 3          # Same gesture N frames in a row (reduces false triggers)
ACTION_FLASH_SEC = 1.8          # How long the big on-screen action label stays visible
DEFAULT_MODEL_H5 = ROOT / "models" / "gesture_model.h5"
DEFAULT_MODEL_KERAS = ROOT / "models" / "gesture_cnn.keras"
PROCESS_WIDTH = 640

ACTIONABLE_GESTURES = frozenset({"palm", "fist", "peace", "three", "thumbs_up"})


def resolve_model_path(explicit: Path | None) -> Path:
    if explicit and explicit.exists():
        return explicit
    if DEFAULT_MODEL_H5.exists():
        return DEFAULT_MODEL_H5
    if DEFAULT_MODEL_KERAS.exists():
        return DEFAULT_MODEL_KERAS
    return explicit or DEFAULT_MODEL_H5


def load_class_names(models_dir: Path) -> list[str]:
    p = models_dir / "class_names.json"
    if p.exists():
        names = json.loads(p.read_text(encoding="utf-8"))
        return [str(n).strip().lower() for n in names]
    return CLASS_NAMES


def normalize_prediction(raw_label: str, class_names: list[str]) -> str:
    label = str(raw_label).strip().lower()
    if label in class_names:
        return label
    compact = label.replace(" ", "_").replace("-", "_")
    for name in class_names:
        if compact == name.replace(" ", "_"):
            return name
    return label


def roi_is_valid(roi: np.ndarray | None) -> bool:
    if roi is None or roi.size == 0:
        return False
    h, w = roi.shape[:2]
    if h < 16 or w < 16:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return float(np.std(gray)) >= 4.0


def extract_roi_from_frame(
    frame: np.ndarray,
    contour: np.ndarray | None,
    bbox: tuple[int, int, int, int] | None,
) -> np.ndarray | None:
    if contour is None or bbox is None:
        return None
    x, y, bw, bh = bbox
    x2 = min(frame.shape[1], x + bw)
    y2 = min(frame.shape[0], y + bh)
    x1 = max(0, x)
    y1 = max(0, y)
    if x2 <= x1 or y2 <= y1:
        return None
    roi = frame[y1:y2, x1:x2]
    return roi if roi_is_valid(roi) else None


def predict_gesture(
    model: tf.keras.Model,
    cnn_input: np.ndarray,
    class_names: list[str],
) -> tuple[str, float]:
    batch = np.expand_dims(cnn_input, axis=0)
    probs = np.asarray(model(batch, training=False), dtype=np.float32)[0]
    idx = int(np.argmax(probs))
    if idx >= len(class_names):
        idx = 0
    label = normalize_prediction(class_names[idx], class_names)
    return label, float(probs[idx])


def execute_action_for_prediction(prediction: str) -> str | None:
    """
    Run real OS action for confirmed gesture.

    Returns display name for HUD (e.g. 'VOLUME UP') or None if no action.
    """
    if prediction == "palm":
        volume_up()
        return ACTION_DISPLAY_NAMES["palm"]
    if prediction == "fist":
        volume_down()
        return ACTION_DISPLAY_NAMES["fist"]
    if prediction == "peace":
        play_pause()
        return ACTION_DISPLAY_NAMES["peace"]
    if prediction == "three":
        browser_zoom_in()
        return ACTION_DISPLAY_NAMES["three"]
    if prediction == "thumbs_up":
        scroll_up()
        return ACTION_DISPLAY_NAMES["thumbs_up"]
    return None


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    gesture: str,
    confidence_pct: float,
    active_action: str,
    status: str,
    hand_detected: bool,
    flash_text: str | None,
    flash_remaining: float,
) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 100), (25, 25, 25), -1)
    color = (80, 220, 120) if hand_detected else (100, 100, 220)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  |  Gesture: {gesture}  |  Conf: {confidence_pct:.1f}%",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
    )
    cv2.putText(
        frame,
        f"Last action: {active_action}",
        (10, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (120, 255, 200),
        2,
    )
    cv2.putText(frame, status, (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
    cv2.putText(frame, "Press q to quit", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

    # Large visible flash when an action just fired (Volume Up, Zoom In, etc.)
    if flash_text and flash_remaining > 0:
        alpha = min(1.0, flash_remaining / ACTION_FLASH_SEC)
        bar_h = 56
        y0 = h // 2 - bar_h // 2
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y0), (w, y0 + bar_h), (40, 120, 40), -1)
        cv2.addWeighted(overlay, 0.55 * alpha, frame, 1 - 0.55 * alpha, 0, frame)
        scale = 1.1
        thickness = 3
        (tw, th), _ = cv2.getTextSize(flash_text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
        tx = (w - tw) // 2
        ty = y0 + (bar_h + th) // 2
        cv2.putText(
            frame,
            flash_text,
            (tx, ty),
            cv2.FONT_HERSHEY_DUPLEX,
            scale,
            (255, 255, 255),
            thickness,
        )


def run(camera_id: int = 0, model_path: Path | None = None, process_w: int = PROCESS_WIDTH) -> None:
    path = resolve_model_path(model_path)
    if not path.exists():
        print(f"Model not found: {path}")
        print("Train first: python train.py --dataset dataset")
        return

    print(f"Loading model: {path}")
    model = load_model(str(path))
    class_names = load_class_names(path.parent)
    print(f"Classes: {class_names}")
    print(f"Confidence >= {CONFIDENCE_THRESHOLD:.0%}  |  Cooldown: {COOLDOWN_SECONDS}s  |  Smooth: {SMOOTH_FRAME_COUNT} frames")

    cfg = PreprocessConfig()
    bg = create_background_subtractor()

    # Cooldown inside StabilityFilter + same label must repeat SMOOTH_FRAME_COUNT times
    stability = StabilityFilter(
        window_size=SMOOTH_FRAME_COUNT,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        cooldown_sec=COOLDOWN_SECONDS,
        neutral_ignore=True,
    )

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    prev_t = time.perf_counter()
    fps_smooth = 30.0
    warmup_frames = 30
    frame_idx = 0
    active_action = "None"
    last_status = "Ready — focus browser/media app for zoom & play"
    flash_text: str | None = None
    flash_until = 0.0

    print("Gesture-Link running. Tip: click browser or Spotify before zoom/play. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        now = time.perf_counter()
        fps_inst = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps_inst
        flash_remaining = max(0.0, flash_until - now)

        disp = cv2.resize(
            frame,
            (process_w, int(frame.shape[0] * process_w / max(frame.shape[1], 1))),
        )

        _, contour, bbox, cnn_tensor = extract_hand_pipeline(disp, bg, cfg)
        roi = extract_roi_from_frame(disp, contour, bbox)

        gesture_txt = "—"
        conf_pct = 0.0
        status = last_status

        if frame_idx <= warmup_frames:
            status = "Warming up background..."
            gesture_txt = "warmup"
        elif contour is None:
            stability.reset()
            status = "No hand detected"
            gesture_txt = "no hand"
        elif roi is None:
            stability.reset()
            status = "Invalid ROI"
            gesture_txt = "invalid roi"
        else:
            tensor = cnn_tensor
            if float(np.std(tensor)) < 0.02:
                tensor = preprocess_for_cnn(roi, cfg)

            prediction, confidence = predict_gesture(model, tensor, class_names)
            gesture_txt = prediction
            conf_pct = confidence * 100.0

            cv2.drawContours(disp, [contour], -1, (0, 255, 100), 2)

            if confidence <= CONFIDENCE_THRESHOLD:
                stability.recent_labels.clear()
                status = f"Low confidence (<{CONFIDENCE_THRESHOLD:.0%})"
            elif prediction == "neutral":
                stability.recent_labels.clear()
                status = "Neutral"
            elif prediction not in ACTIONABLE_GESTURES:
                status = f"Unknown: {prediction!r}"
            else:
                status = f"Hold {prediction}..."
                confirmed = stability.update(prediction, confidence, time.time())
                if confirmed:
                    display = execute_action_for_prediction(confirmed)
                    if display:
                        active_action = display
                        flash_text = display
                        flash_until = now + ACTION_FLASH_SEC
                        status = f"Triggered: {display}"
                        print("ACTION TRIGGERED:", display)
                        # Tip: zoom/play need focus on target app
                        if confirmed in ("peace", "three"):
                            print("  (Click browser or media app if nothing happened)")

        last_status = status

        draw_hud(
            disp,
            fps=fps_smooth,
            gesture=gesture_txt,
            confidence_pct=conf_pct,
            active_action=active_action,
            status=status,
            hand_detected=contour is not None and roi is not None,
            flash_text=flash_text,
            flash_remaining=flash_remaining,
        )

        cv2.imshow("Gesture-Link Real-Time", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Exited.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gesture-Link real-time prediction + actions")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=PROCESS_WIDTH)
    args = parser.parse_args()
    run(camera_id=args.camera, model_path=args.model, process_w=args.width)


if __name__ == "__main__":
    main()
