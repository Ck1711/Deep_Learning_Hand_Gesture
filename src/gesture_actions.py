"""
Map CNN static labels and dynamic motion events to OS-level actions.

Volume: pycaw (endpoint volume API). Other controls: PyAutoGUI shortcuts.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import pyautogui

from src.motion_tracking import DynamicGesture

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02

VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3

# Volume: use src.pycaw_volume (compatible with modern pycaw AudioDevice.EndpointVolume)
from src.pycaw_volume import volume_down as volume_down_pycaw
from src.pycaw_volume import volume_up as volume_up_pycaw


def set_brightness_windows(delta_percent: int) -> None:
    if sys.platform != "win32":
        return
    try:
        ps = (
            "$b = Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightness | "
            "Select-Object -Expand CurrentBrightness; "
            "$m = Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods; "
            f"$t = [Math]::Max(0, [Math]::Min(100, $b + {delta_percent})); "
            "$m.WmiSetBrightness($t, 1) | Out-Null"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        pass


def zoom_in() -> None:
    pyautogui.hotkey("ctrl", "=")


def zoom_out() -> None:
    pyautogui.hotkey("ctrl", "-")


def media_play_pause() -> None:
    """Play/Pause — PyAutoGUI media key (works on many Windows setups)."""
    try:
        pyautogui.press("playpause")
    except Exception:
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            KEYEVENTF_EXTENDEDKEY = 0x0001
            KEYEVENTF_KEYUP = 0x0002
            user32.keybd_event(VK_MEDIA_PLAY_PAUSE, 0, KEYEVENTF_EXTENDEDKEY, 0)
            user32.keybd_event(VK_MEDIA_PLAY_PAUSE, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)


def media_next() -> None:
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        KEYEVENTF_EXTENDEDKEY = 0x0001
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_MEDIA_NEXT_TRACK, 0, KEYEVENTF_EXTENDEDKEY, 0)
        user32.keybd_event(VK_MEDIA_NEXT_TRACK, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
    else:
        pyautogui.press("nexttrack")


def media_previous() -> None:
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        KEYEVENTF_EXTENDEDKEY = 0x0001
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(VK_MEDIA_PREV_TRACK, 0, KEYEVENTF_EXTENDEDKEY, 0)
        user32.keybd_event(VK_MEDIA_PREV_TRACK, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)
    else:
        pyautogui.press("prevtrack")


def scroll_up(amount: int = 3) -> None:
    pyautogui.scroll(amount)


def scroll_down(amount: int = 3) -> None:
    pyautogui.scroll(-amount)


@dataclass
class StabilityFilter:
    """Multi-frame confirmation; set cooldown_sec=0 to disable cooldown (debug)."""

    window_size: int = 5
    confidence_threshold: float = 0.60
    cooldown_sec: float = 0.0
    neutral_ignore: bool = True

    recent_labels: List[str] = field(default_factory=list)
    last_fire_time: float = 0.0
    last_action_label: Optional[str] = None

    def reset(self) -> None:
        self.recent_labels.clear()
        self.last_fire_time = 0.0
        self.last_action_label = None

    def update(self, label: str, confidence: float, now: float) -> Optional[str]:
        if confidence < self.confidence_threshold:
            self.recent_labels.clear()
            return None
        if self.neutral_ignore and label == "neutral":
            self.recent_labels.clear()
            return None

        self.recent_labels.append(label)
        if len(self.recent_labels) > self.window_size:
            self.recent_labels.pop(0)

        if len(self.recent_labels) < self.window_size:
            return None

        if len(set(self.recent_labels)) != 1:
            return None

        confirmed = self.recent_labels[0]
        if self.cooldown_sec > 0 and (now - self.last_fire_time) < self.cooldown_sec:
            return None
        self.last_fire_time = now
        self.last_action_label = confirmed
        self.recent_labels.clear()
        return confirmed


@dataclass
class DynamicCooldown:
    cooldown_sec: float = 1.2
    last_event: float = 0.0
    last_kind: Optional[str] = None

    def allow(self, kind: str, now: float) -> bool:
        if now - self.last_event < self.cooldown_sec and self.last_kind == kind:
            return False
        self.last_event = now
        self.last_kind = kind
        return True


STATIC_ACTIONS: Dict[str, Callable[[], None]] = {
    "palm": volume_up_pycaw,
    "fist": volume_down_pycaw,
    "peace": media_play_pause,
    "three": zoom_in,
    "thumbs_up": scroll_up,
}

STATIC_ACTION_LABELS: Dict[str, str] = {
    "palm": "Volume Up",
    "fist": "Volume Down",
    "peace": "Play / Pause",
    "three": "Zoom In",
    "thumbs_up": "Scroll Up",
    "neutral": "No action",
}

DYNAMIC_ACTION_LABELS: Dict[DynamicGesture, str] = {
    DynamicGesture.NONE: "",
    DynamicGesture.MOVE_LEFT: "Previous track",
    DynamicGesture.MOVE_RIGHT: "Next track",
    DynamicGesture.SWIPE_UP: "Brightness +",
    DynamicGesture.SWIPE_DOWN: "Brightness -",
    DynamicGesture.ROTATE_CW: "Scroll down",
    DynamicGesture.ROTATE_CCW: "Scroll up",
}

DYNAMIC_ACTIONS: Dict[DynamicGesture, Callable[[], None]] = {
    DynamicGesture.MOVE_LEFT: media_previous,
    DynamicGesture.MOVE_RIGHT: media_next,
    DynamicGesture.SWIPE_UP: lambda: set_brightness_windows(10),
    DynamicGesture.SWIPE_DOWN: lambda: set_brightness_windows(-10),
    DynamicGesture.ROTATE_CW: lambda: scroll_down(4),
    DynamicGesture.ROTATE_CCW: lambda: scroll_up(4),
}


def run_static_action(label: str) -> str:
    fn = STATIC_ACTIONS.get(label)
    if fn:
        fn()
        return label
    return "neutral"


def run_dynamic_action(g: DynamicGesture, cooldown: DynamicCooldown, now: float) -> Optional[str]:
    if g == DynamicGesture.NONE:
        return None
    action_name = f"dyn_{g.value}"
    if not cooldown.allow(action_name, now):
        return None
    fn = DYNAMIC_ACTIONS.get(g)
    if fn:
        fn()
        return g.value
    return None
