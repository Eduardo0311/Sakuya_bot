"""Persistence and querying of the conversation history (JSON per date)."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import date
from pathlib import Path
from typing import Iterable, Literal, TypedDict

logger = logging.getLogger(__name__)

Role = Literal["system", "user", "assistant"]


class Message(TypedDict):
    """Structure of a message exchanged with the model."""

    role: Role
    content: str


DEFAULT_FILE = Path("chat_history.json")

_VALID_ROLES = ("system", "user", "assistant")


class ChatHistory:
    """On-disk history: a list of messages per each YYYY-MM-DD date."""

    def __init__(self, file: str | Path = DEFAULT_FILE) -> None:
        self.file = Path(file)
        self._lock = threading.Lock()

    # ---------- Load / save ----------

    def load(self) -> dict[str, list[Message]]:
        """Returns the entire history. Empty if it doesn't exist or is corrupt.

        Malformed entries (bad shape, unknown roles, non-string content)
        are dropped with a warning rather than crashing.
        """
        if not self.file.exists():
            return {}
        try:
            with self.file.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read %s (%s); starting empty.", self.file, exc)
            return {}
        if not isinstance(data, dict):
            logger.warning("%s is not a JSON object; starting empty.", self.file)
            return {}
        return _validate_history(data)

    def _save(self, data: dict[str, list[Message]]) -> None:
        """Writes the history atomically (temp file + os.replace)."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(self.file.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.file)

    # ---------- Queries ----------

    def most_recent_date(self) -> str | None:
        """Most recent date in YYYY-MM-DD format, or None if empty."""
        dates = self.load().keys()
        return max(dates) if dates else None

    def messages_from_dates(self, dates: Iterable[str]) -> list[Message]:
        """Concatenates the messages of the given dates, in that order."""
        history = self.load()
        messages: list[Message] = []
        for day in dates:
            day_messages = history.get(day)
            if not day_messages:
                logger.warning("No records found for the date: %s", day)
                continue
            logger.info("Loading %d messages from %s...", len(day_messages), day)
            messages.extend(day_messages)
        return messages

    # ---------- Writes ----------

    def add_interaction(
        self,
        prompt: str,
        response: str,
        date_str: str | None = None,
    ) -> None:
        """Saves a (user, assistant) pair under the given date (today by default).

        Thread-safe: concurrent writers are serialised via an internal lock.
        """
        day = date_str or str(date.today())
        with self._lock:
            history = self.load()
            history.setdefault(day, [])
            history[day].append({"role": "user", "content": prompt})
            history[day].append({"role": "assistant", "content": response})
            self._save(history)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def _validate_history(data: dict) -> dict[str, list[Message]]:
    """Filters out malformed entries, keeping only valid messages.

    The schema is `{day: [Message, Message, ...]}`. Anything that does
    not conform is skipped with a warning so a single corrupt entry
    cannot wipe out the rest of the history.
    """
    result: dict[str, list[Message]] = {}
    for day, messages in data.items():
        if not isinstance(messages, list):
            logger.warning("Skipping non-list day entry %r", day)
            continue
        valid: list[Message] = []
        for msg in messages:
            if (
                isinstance(msg, dict)
                and msg.get("role") in _VALID_ROLES
                and isinstance(msg.get("content"), str)
            ):
                valid.append({"role": msg["role"], "content": msg["content"]})
            else:
                logger.warning("Skipping malformed message in %s: %r", day, msg)
        result[day] = valid
    return result