"""
Webcam dataset collection for Gesture-Link.

Saves preprocessed hand crops (same pipeline as training/inference) into dataset/<class>/

Controls (keyboard):
  1 fist      2 neutral    3 palm     4 peace
  5 three     6 thumbs_up    r reset BG    q quit

Hold the gesture and tap the number to capture ~15 augmented variants per keypress.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.constants import CLASS_NAMES, CLASS_TO_FOLDER
from src.preprocess import (
    PreprocessConfig,
    create_background_subtractor,
    extract_hand_pipeline,
    preprocess_for_cnn,
)

# Map keys 1-6 to class labels (same order as CLASS_NAMES)
KEY_TO_CLASS = {
    ord("1"): "fist",
    ord("2"): "neutral",
    ord("3"): "palm",
    ord("4"): "peace",
    ord("5"): "three",
    ord("6"): "thumbs_up",
}


def augment_variants(roi_bgr: np.ndarray, cfg: PreprocessConfig) -> list:
    """On-the-fly augmentation for richer dataset from single capture."""
    out = []
    if roi_bgr.size == 0 or roi_bgr.shape[0] < 8:
        return out
    base = preprocess_for_cnn(roi_bgr, cfg)
    out.append((base * 255).astype(np.uint8).squeeze(-1))

    for angle in (-12, -6, 6, 12):
        h, w = roi_bgr.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rot = cv2.warpAffine(roi_bgr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        t = preprocess_for_cnn(rot, cfg)
        out.append((t * 255).astype(np.uint8).squeeze(-1))

    bright = roi_bgr.copy()
    bright = cv2.convertScaleAbs(bright, alpha=1.15, beta=10)
    dark = cv2.convertScaleAbs(roi_bgr.copy(), alpha=0.9, beta=-10)
    for alt in (bright, dark):
        t = preprocess_for_cnn(alt, cfg)
        out.append((t * 255).astype(np.uint8).squeeze(-1))

    flip = cv2.flip(roi_bgr, 1)
    t = preprocess_for_cnn(flip, cfg)
    out.append((t * 255).astype(np.uint8).squeeze(-1))
    return out


def _is_usable_roi(roi: np.ndarray | None) -> bool:
    """
    Guard after contour crop: reject empty, tiny, or near-uniform (black) ROIs.

    Does not change src/preprocess.py — only blocks bad saves at capture time.
    """
    if roi is None or roi.size == 0:
        return False
    h, w = roi.shape[:2]
    if h < 16 or w < 16:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return float(np.std(gray)) >= 4.0


def _is_usable_gray(img_gray: np.ndarray) -> bool:
    """Skip flat black augmented tiles before imwrite."""
    return img_gray.size > 0 and float(np.std(img_gray)) >= 2.0


def run(dataset_root: Path, camera_id: int = 0) -> None:
    cfg = PreprocessConfig()
    bg = create_background_subtractor()
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    dataset_root.mkdir(parents=True, exist_ok=True)
    for name in CLASS_NAMES:
        (dataset_root / CLASS_TO_FOLDER[name]).mkdir(parents=True, exist_ok=True)

    counts = {n: len(list((dataset_root / CLASS_TO_FOLDER[n]).glob("*.png"))) for n in CLASS_NAMES}

    print("Gesture-Link dataset capture. Ensure good lighting and plain background.")
    print("Keys 1-6 save augmented samples for each class. 'r' resets background model. 'q' quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        _, contour, bbox, cnn_tensor = extract_hand_pipeline(frame, bg, cfg)
        display = frame.copy()

        # FIX 1: No dummy (10,10) array — a fake ROI always passed `roi.size > 40`.
        roi = None

        # FIX 2: Extract ROI only when contour + bbox exist; crop must be in-bounds.
        if contour is not None and bbox is not None:
            cv2.drawContours(display, [contour], -1, (0, 255, 0), 2)

            x, y, bw, bh = bbox

            x2 = min(frame.shape[1], x + bw)
            y2 = min(frame.shape[0], y + bh)

            x1 = max(0, x)
            y1 = max(0, y)

            if x2 > x1 and y2 > y1:
                roi = frame[y1:y2, x1:x2]
                print("VALID ROI")

        preview = (cnn_tensor.squeeze(-1) * 255).astype(np.uint8)
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        preview = cv2.resize(preview, (192, 192))

        hud = np.zeros((120, display.shape[1], 3), dtype=np.uint8)
        msg = " | ".join(f"{n}:{counts[n]}" for n in CLASS_NAMES)
        cv2.putText(hud, msg[:90], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.putText(
            hud,
            "1 fist 2 neutral 3 palm 4 peace 5 three 6 thumbs_up | r reset BG | q quit",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 220, 180),
            1,
        )

        combo = np.vstack([display, hud])
        ph = min(240, preview.shape[0])
        pw = min(240, preview.shape[1])
        pv = cv2.resize(preview, (pw, ph))
        pad_w = combo.shape[1] - pw
        if pad_w > 0:
            pv = np.pad(pv, ((0, 0), (0, pad_w), (0, 0)), mode="constant")
        combo = np.vstack([combo, pv])

        cv2.imshow("Gesture-Link Capture", combo)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("r"):
            bg = create_background_subtractor()
            print("Background subtractor reset.")

        label = KEY_TO_CLASS.get(key)

        # FIX 3: Require real hand detection — not `roi.size > 40` on a dummy array.
        if label and contour is not None and roi is not None:
            if not _is_usable_roi(roi):
                print("Save skipped: ROI too small or low contrast (black frame).")
            else:
                # FIX 4: Debug before save
                print("Saving:", label)
                folder = dataset_root / CLASS_TO_FOLDER[label]
                stamp = int(time.time() * 1000)
                variants = augment_variants(roi, cfg)

                # FIX: Do not fall back to cnn_tensor — blank when no hand was segmented.
                if not variants:
                    print("Save skipped: augmentation returned no images.")
                else:
                    saved_n = 0
                    for i, img_gray in enumerate(variants):
                        if not _is_usable_gray(img_gray):
                            continue
                        path = folder / f"{label}_{stamp}_{i}.png"
                        # FIX 5: Log imwrite result per file
                        ok_write = cv2.imwrite(str(path), img_gray)
                        print("Saved:", ok_write, path)
                        if ok_write:
                            saved_n += 1
                    counts[label] = len(list(folder.glob("*.png")))
                    print(f"Finished {label}: {saved_n} file(s) -> {folder} (total {counts[label]})")

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect Gesture-Link CNN dataset")
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset", help="Dataset root")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    run(args.dataset, args.camera)


if __name__ == "__main__":
    main()
