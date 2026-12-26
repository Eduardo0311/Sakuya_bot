"""Entrypoint for the Sakuya local assistant.

Responsibilities:
    - parse CLI flags (--init-config, --settings)
    - load / init the config
    - configure logging
    - validate startup files
    - hand off to `app.run_app` (or to the dialog in --settings mode)

Everything else lives in `app.py` (Qt shell), `bot.py` (bot loop) and
the domain modules.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from app import run_app
from config import Config
from logging_config import setup_logging

CONFIG_PATH = Path("settings.json")



def _handle_init_config(path: Path) -> bool:
    """If --init-config was passed, writes a default settings.json and
    returns True (the caller should exit)."""
    if "--init-config" not in sys.argv:
        return False
    if path.exists():
        print(f"Warning: overwriting existing {path}", file=sys.stderr)
    Config().save(path)
    print(f"Wrote default config to {path}")
    return True


def _run_settings_editor(path: Path) -> None:
    """`--settings` mode: opens only the settings dialog (no bot, no viewer).

    Useful for first-run setup or editing without loading Whisper/Kokoro.
    """
    from PySide6.QtWidgets import QApplication, QDialog

    from settings_dialog import SettingsDialog

    app = QApplication(sys.argv)  # noqa: F841 (needed for widgets)

    try:
        config = Config.load(path)
    except (ValueError, OSError) as exc:
        print(f"Error loading {path}: {exc}", file=sys.stderr)
        print(
            "Fix the file manually or remove it and try again.",
            file=sys.stderr,
        )
        sys.exit(1)

    dialog = SettingsDialog(config)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        dialog.get_config().save(path)
        print(f"Configuration saved to {path}")
    else:
        print("Cancelled; no changes written.")


def main() -> None:

    if _handle_init_config(CONFIG_PATH):
        return

    if "--settings" in sys.argv:
        _run_settings_editor(CONFIG_PATH)
        return

    try:
        config = Config.load(CONFIG_PATH)
    except (ValueError, OSError) as exc:
        print(f"Error loading {CONFIG_PATH}: {exc}", file=sys.stderr)
        print(
            "Run with --init-config to write a default config.",
            file=sys.stderr,
        )
        sys.exit(1)

    setup_logging(level=config.logging.level, file=config.logging.file)

    try:
        config = Config.load(CONFIG_PATH)
    except (ValueError, OSError) as exc:
        print(f"Error loading {CONFIG_PATH}: {exc}", file=sys.stderr)
        print(
            "Run with --init-config to write a default config.",
            file=sys.stderr,
        )
        sys.exit(1)

    setup_logging(level=config.logging.level, file=config.logging.file)
    log = logging.getLogger(__name__)

    if not CONFIG_PATH.exists():
        try:
            config.save(CONFIG_PATH)
            log.info(
                "No config file at %s; created one with defaults. "
                "Edit it or press F9 to change settings.",
                CONFIG_PATH,
            )
        except OSError as exc:
            log.warning(
                "Could not write default config to %s (%s); "
                "running with in-memory defaults.",
                CONFIG_PATH, exc,
            )

    try:
        run_app(config, str(CONFIG_PATH))
    except FileNotFoundError as exc:
        logging.getLogger(__name__).error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()