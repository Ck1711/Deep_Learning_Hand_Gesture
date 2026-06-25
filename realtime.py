"""
Real-time Gesture-Link inference: webcam -> OpenCV preprocessing -> CNN -> actions.

Dynamic gestures (motion) are evaluated from contour / optical flow; static gestures use
the CNN with temporal smoothing, confidence gating, and cooldowns.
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.constants import CLASS_NAMES
from src.gesture_actions import (
    DYNAMIC_ACTION_LABELS,
    DynamicCooldown,
    STATIC_ACTION_LABELS,
    StabilityFilter,
    run_dynamic_action,
    run_static_action,
)
from src.motion_tracking import DynamicGesture, MotionConfig, MotionTracker
from src.preprocess import PreprocessConfig, create_background_subtractor, extract_hand_pipeline


def load_class_names(models_dir: Path) -> list:
    p = models_dir / "class_names.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return CLASS_NAMES


class SoftmaxSmoother:
    """Exponential moving average over softmax vectors to reduce jitter."""

    def __init__(self, num_classes: int, alpha: float = 0.35):
        self.num_classes = num_classes
        self.alpha = alpha
        self.state: np.ndarray | None = None

    def update(self, probs: np.ndarray) -> tuple[str, float]:
        p = probs.astype(np.float64).reshape(-1)
        if self.state is None or self.state.shape != p.shape:
            self.state = p
        else:
            self.state = self.alpha * p + (1 - self.alpha) * self.state
        idx = int(np.argmax(self.state))
        conf = float(self.state[idx])
        class_names = getattr(self, "_names", None)
        name = class_names[idx] if class_names is not None else str(idx)
        return name, conf

    def set_class_names(self, names: list) -> None:
        self._names = names


def draw_overlay(
    frame: np.ndarray,
    fps: float,
    gesture: str,
    conf: float,
    action: str,
    hand_ok: bool,
) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 72), (20, 20, 20), -1)
    col = (80, 220, 80) if hand_ok else (80, 80, 220)
    cv2.putText(
        frame,
        f"FPS:{fps:4.1f}  Gesture:{gesture}  Conf:{conf:.2f}  Action:{action}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        col,
        2,
    )
    cv2.putText(
        frame,
        "q quit | Gesture-Link CNN + motion (no MediaPipe)",
        (10, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
    )


def run(
    model_path: Path,
    camera_id: int = 0,
    process_w: int = 640,
) -> None:
    models_dir = model_path.parent
    class_names = load_class_names(models_dir)
    if len(class_names) != len(CLASS_NAMES):
        print("Warning: class_names.json length differs from default constants.")

    model = tf.keras.models.load_model(model_path)
    cfg = PreprocessConfig()
    bg = create_background_subtractor()
    motion_cfg = MotionConfig()
    tracker = MotionTracker(cfg=motion_cfg)
    stability = StabilityFilter()
    dyn_cd = DynamicCooldown()

    smoother = SoftmaxSmoother(num_classes=len(class_names))
    smoother.set_class_names(class_names)

    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    prev_time = time.perf_counter()
    fps_smooth = 30.0
    warmup_frames = 45
    frame_idx = 0
    last_action_text = "none"

    print("Starting realtime pipeline. Press 'q' to exit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        disp = cv2.resize(frame, (process_w, int(frame.shape[0] * process_w / frame.shape[1])))
        now = time.perf_counter()
        fps_inst = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps_inst

        _, contour, bbox, cnn_in = extract_hand_pipeline(disp, bg, cfg)
        hand_ok = contour is not None

        if frame_idx <= warmup_frames:
            tracker.update(contour, disp.shape[:2])
            draw_overlay(disp, fps_smooth, "warmup", 0.0, "none", False)
            cv2.imshow("Gesture-Link", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        tracker.update(contour, disp.shape[:2])
        dyn = tracker.interpret_motion(disp, bbox)

        gesture_txt = "none"
        conf = 0.0
        action_txt = last_action_text

        if not hand_ok:
            smoother.state = None
            stability.recent_labels.clear()
            gesture_txt = "no hand"
            conf = 0.0
            action_txt = last_action_text
        else:
            batch = np.expand_dims(cnn_in, axis=0)
            probs = np.asarray(model(batch, training=False))[0]
            gesture_txt, conf = smoother.update(probs)

            dyn_label = run_dynamic_action(dyn, dyn_cd, time.time())
            if dyn_label is not None:
                action_txt = DYNAMIC_ACTION_LABELS[DynamicGesture(dyn_label)]
                last_action_text = action_txt
                stability.recent_labels.clear()
            else:
                confirmed = stability.update(gesture_txt, conf, time.time())
                if confirmed:
                    run_static_action(confirmed)
                    action_txt = STATIC_ACTION_LABELS.get(confirmed, confirmed)
                    last_action_text = action_txt

        if contour is not None:
            cv2.drawContours(disp, [contour], -1, (0, 255, 100), 2)

        draw_overlay(disp, fps_smooth, gesture_txt, conf, action_txt, hand_ok)
        cv2.imshow("Gesture-Link", disp)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="Gesture-Link realtime control")
    ap.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "gesture_cnn.keras",
        help="Path to trained .keras model",
    )
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640, help="Processing width (smaller = faster)")
    args = ap.parse_args()

    if not args.model.exists():
        print(f"Model not found: {args.model}. Train with train.py first.")
        return

    run(args.model, camera_id=args.camera, process_w=args.width)


if __name__ == "__main__":
    main()
