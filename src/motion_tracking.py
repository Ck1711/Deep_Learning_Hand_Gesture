"""
Dynamic gesture cues using contour centroid history and optional sparse optical flow.

No pose/landmark libraries — motion is derived from the same segmented hand region
used for the CNN, so static shape (CNN) and movement (geometry over time) stay consistent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np


class DynamicGesture(Enum):
    NONE = "none"
    MOVE_LEFT = "move_left"
    MOVE_RIGHT = "move_right"
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    ROTATE_CW = "rotate_cw"
    ROTATE_CCW = "rotate_ccw"


@dataclass
class MotionConfig:
    """Thresholds for motion vs noise; tune for your camera FPS and distance."""

    history_len: int = 15
    min_displacement_px: float = 35.0
    swipe_velocity_px: float = 25.0
    rotation_deg_per_frame: float = 3.5
    optical_flow_downscale: float = 0.5


@dataclass
class MotionTracker:
    """
    Tracks centroid of the hand contour and principal-axis angle for rotation-like motion.

    Optical flow on the hand ROI refines swipe direction when foreground mask shifts quickly.
    """

    cfg: MotionConfig = field(default_factory=MotionConfig)
    centroid_history: Deque[Tuple[float, float]] = field(default_factory=deque)
    angle_history: Deque[float] = field(default_factory=deque)
    prev_gray_roi: Optional[np.ndarray] = None
    prev_roi_box: Optional[Tuple[int, int, int, int]] = None

    def reset(self) -> None:
        self.centroid_history.clear()
        self.angle_history.clear()
        self.prev_gray_roi = None
        self.prev_roi_box = None

    def _centroid(self, contour: np.ndarray) -> Tuple[float, float]:
        m = cv2.moments(contour)
        if m["m00"] < 1e-6:
            return (0.0, 0.0)
        return (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))

    def _orientation_deg(self, contour: np.ndarray) -> float:
        """Angle (degrees) of object orientation from image moments (stable for convex blobs)."""
        m = cv2.moments(contour)
        mu20 = m["mu20"] / m["m00"] if m["m00"] > 1e-6 else 0
        mu02 = m["mu02"] / m["m00"] if m["m00"] > 1e-6 else 0
        mu11 = m["mu11"] / m["m00"] if m["m00"] > 1e-6 else 0
        return float(0.5 * np.degrees(np.arctan2(2 * mu11, mu20 - mu02)))

    def update(self, contour: Optional[np.ndarray], frame_shape: Tuple[int, int]) -> None:
        """Push centroid and orientation; trim history."""
        if contour is None:
            return
        cx, cy = self._centroid(contour)
        ang = self._orientation_deg(contour)
        self.centroid_history.append((cx, cy))
        self.angle_history.append(ang)
        maxlen = self.cfg.history_len
        while len(self.centroid_history) > maxlen:
            self.centroid_history.popleft()
        while len(self.angle_history) > maxlen:
            self.angle_history.popleft()

    def optical_flow_delta(
        self,
        frame_bgr: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[float, float]:
        """
        Lucas-Kanade optical flow mean shift on downscaled grayscale ROI (sparse flow proxy).

        Returns approximate (dx, dy) in full-resolution pixels for last frame pair.
        """
        if bbox is None:
            return (0.0, 0.0)
        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return (0.0, 0.0)

        roi = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        scale = self.cfg.optical_flow_downscale
        small = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        if self.prev_gray_roi is None or self.prev_roi_box != bbox:
            self.prev_gray_roi = small
            self.prev_roi_box = bbox
            return (0.0, 0.0)

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray_roi,
            small,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        self.prev_gray_roi = small
        mean_dx = float(np.mean(flow[..., 0])) / scale
        mean_dy = float(np.mean(flow[..., 1])) / scale
        return (mean_dx, mean_dy)

    def interpret_motion(self, frame_bgr: np.ndarray, bbox: Optional[Tuple[int, int, int, int]]) -> DynamicGesture:
        """
        Classify dynamic gesture from centroid displacement, velocity proxy, and angle delta.

        Priority: strong translation (swipe / pan) -> rotation delta -> none.
        """
        flow_dx, flow_dy = self.optical_flow_delta(frame_bgr, bbox)

        if len(self.centroid_history) < 4:
            return DynamicGesture.NONE

        pts = list(self.centroid_history)
        x0, y0 = pts[0]
        x1, y1 = pts[-1]
        dx = x1 - x0 + flow_dx * 2.0
        dy = y1 - y0 + flow_dy * 2.0

        # Horizontal vs vertical dominance for swipe / track change
        if abs(dx) > abs(dy) and abs(dx) > self.cfg.min_displacement_px:
            if dx < -self.cfg.min_displacement_px * 0.5:
                return DynamicGesture.MOVE_LEFT
            if dx > self.cfg.min_displacement_px * 0.5:
                return DynamicGesture.MOVE_RIGHT

        vel_y = (pts[-1][1] - pts[-2][1]) if len(pts) >= 2 else 0.0
        vel_y += flow_dy
        if abs(dy) > abs(dx) and (
            abs(dy) > self.cfg.min_displacement_px or abs(vel_y) > self.cfg.swipe_velocity_px
        ):
            if dy < 0 or vel_y < -self.cfg.swipe_velocity_px * 0.5:
                return DynamicGesture.SWIPE_UP
            if dy > 0 or vel_y > self.cfg.swipe_velocity_px * 0.5:
                return DynamicGesture.SWIPE_DOWN

        if len(self.angle_history) >= 4:
            angles: List[float] = list(self.angle_history)
            da = angles[-1] - angles[0]
            # unwrap large jumps (wraparound at +/-180)
            while da > 180:
                da -= 360
            while da < -180:
                da += 360
            if abs(da) > self.cfg.rotation_deg_per_frame * 3:
                if da > 0:
                    return DynamicGesture.ROTATE_CW
                return DynamicGesture.ROTATE_CCW

        return DynamicGesture.NONE
