"""Central logging configuration.

Call `setup_logging()` once at the entrypoint. Every module uses
`logging.getLogger(__name__)` and lets messages propagate here.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DEFAULT_DATEFMT = "%H:%M:%S"

_SENTINEL = "_sakuya_logging_configured"


def setup_logging(
    level: int | str = logging.INFO,
    file: Optional[str | Path] = None,
    force: bool = False,
) -> None:
    """Configures the root logger. Safe to call more than once.

    When `force=True`, existing handlers are removed and closed before
    adding the new ones, so the log level / file can be reconfigured
    without restarting the process.
    """
    root = logging.getLogger()
    if getattr(root, _SENTINEL, False) and not force:
        return

    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:  # noqa: BLE001
                pass

    numeric_level = _coerce_level(level)
    root.setLevel(numeric_level)

    formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATEFMT)

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(formatter)
    stderr_handler.setLevel(numeric_level)
    root.addHandler(stderr_handler)

    if file is not None:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(numeric_level)
        root.addHandler(file_handler)

    setattr(root, _SENTINEL, True)


def _coerce_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    name = level.upper()
    numeric = getattr(logging, name, None)
    if not isinstance(numeric, int):
        raise ValueError(f"Unknown log level: {level!r}")
    return numeric