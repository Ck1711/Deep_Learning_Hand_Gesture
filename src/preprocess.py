"""
Image preprocessing for hand region extraction using classical computer vision only.

No landmark models — uses background subtraction, HSV skin segmentation,
morphology, and contour analysis so the CNN receives consistent, normalized crops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """Tunable preprocessing parameters (match training and inference)."""

    target_size: Tuple[int, int] = (96, 96)
    blur_kernel: Tuple[int, int] = (5, 5)
    morph_kernel: Tuple[int, int] = (5, 5)
    min_contour_area: int = 800
    # HSV skin range (adjust if lighting or skin tone differs)
    hsv_lower: Tuple[int, int, int] = (0, 30, 60)
    hsv_upper: Tuple[int, int, int] = (35, 255, 255)


def create_background_subtractor() -> cv2.BackgroundSubtractor:
    """MOG2 learns background over time; helps isolate moving foreground (hand)."""
    return cv2.createBackgroundSubtractorMOG2(history=80, varThreshold=25, detectShadows=False)


def segment_skin_hsv(frame_bgr: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Binary mask from HSV skin-color segmentation."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(cfg.hsv_lower), np.array(cfg.hsv_upper))
    return mask


def refine_mask(
    raw_mask: np.ndarray,
    cfg: PreprocessConfig,
) -> np.ndarray:
    """Noise removal + hole filling via morphology."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, cfg.morph_kernel)
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def largest_hand_contour(
    mask: np.ndarray,
    min_area: int,
) -> Optional[np.ndarray]:
    """Return the largest contour above area threshold (assumed hand)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < min_area:
        return None
    return best


def bbox_from_contour(contour: np.ndarray, pad_ratio: float = 0.15) -> Tuple[int, int, int, int]:
    """Bounding box with padding (relative to box size)."""
    x, y, w, h = cv2.boundingRect(contour)
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)
    return x - pad_x, y - pad_y, w + 2 * pad_x, h + 2 * pad_y


def crop_roi(frame_bgr: np.ndarray, box: Tuple[int, int, int, int], shape: Tuple[int, int]) -> np.ndarray:
    """Crop ROI and clamp to image bounds."""
    h, w = shape[:2]
    x, y, bw, bh = box
    x1 = max(x, 0)
    y1 = max(y, 0)
    x2 = min(x + bw, w)
    y2 = min(y + bh, h)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return frame_bgr[y1:y2, x1:x2]


def preprocess_for_cnn(
    roi_bgr: np.ndarray,
    cfg: PreprocessConfig,
) -> np.ndarray:
    """
    Pipeline: grayscale -> Gaussian blur -> adaptive threshold -> resize -> normalize.

    Returns float32 array shaped (H, W, 1) with values in [0, 1].
    """
    if roi_bgr.size == 0 or roi_bgr.shape[0] < 8 or roi_bgr.shape[1] < 8:
        gray = np.zeros(cfg.target_size, dtype=np.uint8)
    else:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, cfg.blur_kernel, 0)
        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=11,
            C=2,
        )
    resized = cv2.resize(gray, cfg.target_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=-1)


def extract_hand_pipeline(
    frame_bgr: np.ndarray,
    bg_subtractor: Optional[cv2.BackgroundSubtractor],
    cfg: PreprocessConfig,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Tuple[int, int, int, int]], np.ndarray]:
    """
    Full pipeline: combine foreground mask with skin mask, largest contour, CNN tensor.

    Returns:
        display_frame: BGR frame with optional contour drawn by caller
        contour: largest contour or None
        bbox: (x, y, w, h) for ROI or None
        cnn_input: (H, W, 1) float32 normalized — neutral-like zeros if no hand
    """
    h, w = frame_bgr.shape[:2]
    skin = segment_skin_hsv(frame_bgr, cfg)
    skin = refine_mask(skin, cfg)

    if bg_subtractor is not None:
        fg = bg_subtractor.apply(frame_bgr)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        combined = cv2.bitwise_and(skin, fg)
    else:
        combined = skin

    combined = refine_mask(combined, cfg)
    contour = largest_hand_contour(combined, cfg.min_contour_area)

    if contour is None:
        blank = np.zeros((*cfg.target_size, 1), dtype=np.float32)
        return frame_bgr, None, None, blank

    box = bbox_from_contour(contour)
    roi = crop_roi(frame_bgr, box, (h, w))
    tensor = preprocess_for_cnn(roi, cfg)
    return frame_bgr, contour, box, tensor


def stack_for_batch(cnn_input: np.ndarray) -> np.ndarray:
    """Add batch dimension for Keras: (1, H, W, 1)."""
    return np.expand_dims(cnn_input, axis=0)
