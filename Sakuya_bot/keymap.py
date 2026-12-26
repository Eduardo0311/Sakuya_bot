"""Mapping between config strings and pynput keys.

Config stores hotkeys as plain strings so `config.py` stays free of a
pynput dependency (important for the settings dialog, which runs on the
Qt thread and validates user input as strings).

This module is the *only* place that translates those strings into
pynput objects. It is imported by `hotkeys.py` (runtime) and, later,
by `settings_dialog.py` (validation).
"""

from __future__ import annotations

from pynput import keyboard

# Common special keys. Resolved lazily so a missing attribute on a given
# platform (e.g. `f20` on some layouts) does not break import.
_KEY_NAMES = (
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
    "esc", "tab", "space", "enter", "backspace", "delete",
    "home", "end", "page_up", "page_down",
    "up", "down", "left", "right",
    "shift", "ctrl", "alt",
)

_SPECIAL_KEYS: dict[str, keyboard.Key] = {}
for _name in _KEY_NAMES:
    _attr = getattr(keyboard.Key, _name, None)
    if _attr is not None:
        _SPECIAL_KEYS[_name] = _attr

# Friendly aliases for common alternatives.
_ALIASES = {
    "escape": "esc",
    "return": "enter",
    "del": "delete",
    "spacebar": "space",
    "arrow_up": "up",
    "arrow_down": "down",
    "arrow_left": "left",
    "arrow_right": "right",
}


def parse_key(name: str) -> keyboard.Key | keyboard.KeyCode:
    """Parses a config string like 'f2' into a pynput key.

    Single-character strings become KeyCode (letters/digits).
    Multi-character strings must match a named special key.
    Raises ValueError on unknown names.
    """
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Empty key name")

    normalized = _ALIASES.get(normalized, normalized)

    if normalized in _SPECIAL_KEYS:
        return _SPECIAL_KEYS[normalized]

    if len(normalized) == 1:
        return keyboard.KeyCode.from_char(normalized)

    raise ValueError(
        f"Unknown key: {name!r}. "
        f"Try one of: {sorted(_SPECIAL_KEYS)} or a single character."
    )


def format_key(key: keyboard.Key | keyboard.KeyCode) -> str:
    """Human-readable string for a pynput key (for logs and the dialog)."""
    if isinstance(key, keyboard.Key):
        return key.name.upper()
    if isinstance(key, keyboard.KeyCode) and key.char:
        return key.char
    return str(key)