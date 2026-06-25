"""
Reliable Windows system actions via PyAutoGUI (keyboard / scroll).

Volume uses repeated virtual key presses so changes are clearly audible.
No pycaw — avoids API/version issues on Windows.
"""

from __future__ import annotations

import time

import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.03

VOLUME_KEY_REPEAT = 3
SCROLL_UP_AMOUNT = 8
ZOOM_SCROLL_AMOUNT = 4


def volume_up(repeats: int = VOLUME_KEY_REPEAT) -> None:
    """Raise system volume — multiple key presses per gesture trigger."""
    for _ in range(repeats):
        pyautogui.press("volumeup")
        time.sleep(0.04)


def volume_down(repeats: int = VOLUME_KEY_REPEAT) -> None:
    for _ in range(repeats):
        pyautogui.press("volumedown")
        time.sleep(0.04)


def play_pause() -> None:
    pyautogui.press("playpause")


def browser_zoom_in() -> None:
    """
    Browser zoom in: Ctrl++ (works in Chrome, Edge, Firefox when focused).

    Fallback: Ctrl + mouse wheel up for apps that ignore hotkey.
    """
    try:
        pyautogui.hotkey("ctrl", "+")
    except Exception:
        pyautogui.hotkey("ctrl", "=")
    time.sleep(0.05)
    try:
        pyautogui.keyDown("ctrl")
        pyautogui.scroll(ZOOM_SCROLL_AMOUNT)
        pyautogui.keyUp("ctrl")
    except Exception:
        pass


def scroll_up(amount: int = SCROLL_UP_AMOUNT) -> None:
    pyautogui.scroll(amount)


# Display names for HUD flash
ACTION_DISPLAY_NAMES = {
    "palm": "VOLUME UP",
    "fist": "VOLUME DOWN",
    "peace": "PLAY / PAUSE",
    "three": "ZOOM IN",
    "thumbs_up": "SCROLL UP",
}
