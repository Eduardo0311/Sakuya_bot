"""Bot loop: reads speech, queries AI, speaks, drives lip-sync.

Owns the orchestrator types that live between the worker thread and
the Qt main thread:

    - BotSignals:  Qt signals (worker -> main)
    - BotContext:  shared stop flag + listener handle
    - SakuyaBot:   the turn loop

Domain dependencies are declared as Protocols so the orchestrator can
be tested with mocks without importing Listener / TTS / AIConnection.

The worker entry point (`run_bot_worker`) and the factories that build
the concrete objects live in `app.py`, keeping this module free of
construction logic.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Protocols (duck-typed dependencies of SakuyaBot)
# ---------------------------------------------------------------------

class ListenerProtocol(Protocol):
    """Anything that turns the microphone into text on demand."""

    def listen(self) -> str | None: ...
    def stop(self) -> None: ...


class TTSProtocol(Protocol):
    """Anything that turns text into WAV files."""

    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray: ...
    def save_wav(
        self, audio: np.ndarray, path: Optional[str | Path] = None
    ) -> Path: ...


class AIConnectionProtocol(Protocol):
    """Anything that answers a user prompt."""

    def respond(self, user_input: str) -> str: ...


class AudioEmitter(Protocol):
    """A Qt-Signal-like emitter (anything with an .emit(str) method)."""

    def emit(self, wav_path: str) -> None: ...


class SignalsProtocol(Protocol):
    """The subset of BotSignals that SakuyaBot actually uses."""

    play_audio: AudioEmitter


# ---------------------------------------------------------------------
# Signals: worker thread -> Qt main thread
# ---------------------------------------------------------------------

class BotSignals(QObject):
    """Signals emitted by the worker thread to the Qt main thread."""

    play_audio = Signal(str)


# ---------------------------------------------------------------------
# Shared state between threads
# ---------------------------------------------------------------------

class BotContext:
    """Thread-safe holder so main can request a stop from any thread."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self._listener: Optional[ListenerProtocol] = None
        self._lock = threading.Lock()

    def set_listener(self, listener: ListenerProtocol) -> None:
        with self._lock:
            self._listener = listener

    def request_stop(self) -> None:
        self.stop.set()
        with self._lock:
            listener = self._listener
        if listener is not None:
            listener.stop()


# ---------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------

class SakuyaBot:
    """Reads speech, queries Ollama, speaks with Kokoro, drives lip-sync."""

    def __init__(
        self,
        ai: AIConnectionProtocol,
        stop: threading.Event,
        listener: ListenerProtocol,
        tts: TTSProtocol,
        signals: SignalsProtocol,
    ) -> None:
        self.ai = ai
        self.stop = stop
        self.listener = listener
        self.tts = tts
        self.signals = signals

    def run(self) -> None:
        logger.info("Sakuya local assistant (voice + avatar) starting")
        logger.info("Hold F2 to record, release to send. Press F10 to quit.")

        while not self.stop.is_set():
            try:
                user_input = self.listener.listen()
            except (EOFError, KeyboardInterrupt):
                logger.info("Interrupted by user.")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break
            self._respond(user_input)

    def _respond(self, message: str) -> None:
        t_ai_start = time.perf_counter()
        try:
            response = self.ai.respond(message)
        except Exception:  # noqa: BLE001
            logger.exception("AI failed on '%s'", message[:40])
            return
        ai_elapsed = time.perf_counter() - t_ai_start

        logger.info("Sakuya -> %s\nRespuesta en %.2fs", response, ai_elapsed)

        t_tts_start = time.perf_counter()
        try:
            audio = self.tts.synthesize(response)
        except Exception:  # noqa: BLE001
            logger.exception("TTS failed")
            return

        if audio.size == 0:
            logger.warning("TTS returned empty audio.")
            return

        wav_path = self.tts.save_wav(audio)

        if self.stop.is_set():
            return

        try:
            sd.play(audio, samplerate=self.tts.sample_rate)
        except Exception:  # noqa: BLE001
            logger.exception("Audio playback failed")
            return

        tts_elapsed = time.perf_counter() - t_tts_start
        logger.info("Leyendo respuesta en %.2fs", tts_elapsed)

        self.signals.play_audio.emit(str(wav_path))

        # Wait for playback to finish, but allow the quit hotkey to
        # interrupt mid-reply. Audio duration + 0.5 s of safety margin.
        duration = len(audio) / self.tts.sample_rate
        deadline = time.time() + duration + 0.5
        while not self.stop.is_set() and time.time() < deadline:
            time.sleep(0.05)

        sd.stop()