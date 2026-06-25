"""
Windows master volume control via pycaw.

FIX: Newer pycaw (e.g. 20251023) returns AudioDevice from GetSpeakers().
     AudioDevice has EndpointVolume — it does NOT have .Activate().
     Calling devices.Activate(...) causes:
       'AudioDevice' object has no attribute 'Activate'

     This module uses EndpointVolume first, then legacy IMMDevice.Activate as fallback.
"""

from __future__ import annotations

from typing import Any, Optional

import pyautogui

_volume: Optional[Any] = None
_PYCAW_STEP = 0.05


def _get_volume():
    """
    Return IAudioEndpointVolume-like interface for the default speakers.

    Modern pycaw:
        volume = AudioUtilities.GetSpeakers().EndpointVolume

    Legacy pycaw (older tutorials):
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
    """
    global _volume
    if _volume is not None:
        return _volume

    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    devices = AudioUtilities.GetSpeakers()

    # --- Modern API (pycaw 2024+) — correct for your install ---
    endpoint = getattr(devices, "EndpointVolume", None)
    if endpoint is not None:
        _volume = endpoint
        return _volume

    # --- Legacy API: Activate on underlying IMMDevice, not on AudioDevice ---
    if hasattr(devices, "_dev") and getattr(devices._dev, "Activate", None):
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL

        interface = devices._dev.Activate(
            IAudioEndpointVolume._iid_,
            CLSCTX_ALL,
            None,
        )
        _volume = cast(interface, POINTER(IAudioEndpointVolume))
        return _volume

    if hasattr(devices, "Activate"):
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL

        interface = devices.Activate(
            IAudioEndpointVolume._iid_,
            CLSCTX_ALL,
            None,
        )
        _volume = cast(interface, POINTER(IAudioEndpointVolume))
        return _volume

    raise AttributeError(
        "Could not obtain volume endpoint from pycaw. "
        "Try: pip install --upgrade pycaw comtypes"
    )


def reset_volume_cache() -> None:
    """Clear cached endpoint (e.g. after audio device change)."""
    global _volume
    _volume = None


def volume_up(step: float = _PYCAW_STEP) -> None:
    """Increase master volume by `step` (0.0–1.0 scale). Falls back to volumeup key."""
    try:
        volume = _get_volume()
        current = volume.GetMasterVolumeLevelScalar()
        volume.SetMasterVolumeLevelScalar(min(current + step, 1.0), None)
        print("-> Volume Up")
    except Exception as exc:
        print(f"[pycaw] volume_up failed: {exc} — using volumeup key")
        pyautogui.press("volumeup")


def volume_down(step: float = _PYCAW_STEP) -> None:
    """Decrease master volume by `step`. Falls back to volumedown key."""
    try:
        volume = _get_volume()
        current = volume.GetMasterVolumeLevelScalar()
        volume.SetMasterVolumeLevelScalar(max(current - step, 0.0), None)
        print("-> Volume Down")
    except Exception as exc:
        print(f"[pycaw] volume_down failed: {exc} — using volumedown key")
        pyautogui.press("volumedown")
