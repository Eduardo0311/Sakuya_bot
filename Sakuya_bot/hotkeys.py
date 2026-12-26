"""Global hotkey controller for push-to-talk and quit.

Uses pynput for cross-platform global keyboard listening. Works even
when the Live2D viewer or any other window has focus.

Key names come from `HotkeyConfig` as plain strings ("f2", "f10") and
are resolved here via `keymap.parse_key`. This keeps the settings dialog
and `config.py` free of pynput.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from pynput import keyboard

from config import HotkeyConfig
from keymap import format_key, parse_key

logger = logging.getLogger(__name__)


class HotkeyController:
    """Manages global hotkeys for record (push-to-talk), quit and settings."""

    def __init__(
        self,
        config: HotkeyConfig,
        on_quit: Optional[Callable[[], None]] = None,
        on_settings: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        try:
            self.record_key = parse_key(config.record_key)
            self.quit_key = parse_key(config.quit_key)
            self.settings_key = parse_key(config.settings_key)
        except ValueError as exc:
            raise ValueError(f"Invalid hotkey configuration: {exc}") from exc

        self._on_quit = on_quit
        self._on_settings = on_settings
        self.recording = threading.Event()
        self._listener: Optional[keyboard.Listener] = None

    def start(self) -> None:
        def on_press(key) -> None:
            if _key_matches(key, self.record_key):
                self.recording.set()
            elif _key_matches(key, self.quit_key):
                if self._on_quit is not None:
                    self._on_quit()
            elif _key_matches(key, self.settings_key):
                if self._on_settings is not None:
                    self._on_settings()

        def on_release(key) -> None:
            if _key_matches(key, self.record_key):
                self.recording.clear()

        self._listener = keyboard.Listener(
            on_press=on_press,
            on_release=on_release,
        )
        self._listener.daemon = True
        self._listener.start()
        logger.info(
            "Hotkeys active: hold %s to record, %s for settings, %s to quit.",
            format_key(self.record_key),
            format_key(self.settings_key),
            format_key(self.quit_key),
        )

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


def _key_matches(event_key, target_key) -> bool:
    """Compares a pynput event key against a configured target key.

    Special keys (keyboard.Key) match by identity. Character keys
    (keyboard.KeyCode) match by their `char`, because the event carries
    a virtual-key code that `KeyCode.from_char()` does not set, so a
    naive `==` would be False.
    """
    if event_key == target_key:
        return True
    if (
        isinstance(event_key, keyboard.KeyCode)
        and isinstance(target_key, keyboard.KeyCode)
        and event_key.char is not None
        and event_key.char == target_key.char
    ):
        return True
    return False