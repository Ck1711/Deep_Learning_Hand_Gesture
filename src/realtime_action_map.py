"""
Real-time gesture → system action mapping for Gesture-Link.

Volume uses pycaw; keyboard/media/scroll use PyAutoGUI (and Windows VK for play/pause).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

from src.gesture_actions import (
    media_play_pause,
    scroll_up,
    volume_down_pycaw,
    volume_up_pycaw,
    zoom_in,
)

# Gesture class name (CNN label) → callable that performs the OS action
GESTURE_ACTIONS: Dict[str, Callable[[], None]] = {
    "palm": volume_up_pycaw,       # Increase volume (pycaw)
    "fist": volume_down_pycaw,     # Decrease volume (pycaw)
    "peace": media_play_pause,     # Play / Pause — pyautogui.press("playpause")
    "three": zoom_in,              # Zoom in — Ctrl + + (PyAutoGUI)
    "thumbs_up": scroll_up,        # Scroll up (PyAutoGUI)
    # "neutral" intentionally omitted — no action
}

# Human-readable text for the on-screen HUD
GESTURE_ACTION_LABELS: Dict[str, str] = {
    "palm": "Volume Up",
    "fist": "Volume Down",
    "peace": "Play / Pause",
    "three": "Zoom In (Ctrl++)",
    "thumbs_up": "Scroll Up",
    "neutral": "No action",
}


def action_label_for_gesture(gesture: str) -> str:
    """Return UI label for a gesture (neutral and unknown included)."""
    return GESTURE_ACTION_LABELS.get(gesture, "No action")


def execute_gesture_action(gesture: str) -> Optional[str]:
    """
    Run the mapped action for `gesture`.

    Returns the gesture name if an action ran, else None (neutral / unknown).
    """
    if gesture == "neutral":
        return None
    fn = GESTURE_ACTIONS.get(gesture)
    if fn is None:
        return None
    fn()
    return gesture
