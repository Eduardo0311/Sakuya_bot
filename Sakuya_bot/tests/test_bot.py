"""Smoke test: SakuyaBot runs one turn with fully mocked dependencies.

This is the acceptance criterion of Phase 4: SakuyaBot can be
instantiated and driven without touching real hardware, disk or the
network. The mocks satisfy the Protocols declared in `bot.py`.

Requires: pytest. Run with:

    pytest tests/test_bot.py -v
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

import bot as bot_module
from bot import SakuyaBot


# ---------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------

class FakeListener:
    """Yields pre-canned transcripts, one per listen() call."""

    def __init__(self, inputs: list[str]) -> None:
        self._inputs = list(inputs)
        self.stopped = False

    def listen(self) -> str | None:
        if self.stopped or not self._inputs:
            return None
        return self._inputs.pop(0)

    def stop(self) -> None:
        self.stopped = True


class FakeTTS:
    """Records synthesized text; returns 0.1 s of silence at 24 kHz."""

    sample_rate = 24000

    def __init__(self) -> None:
        self.synthesized: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.synthesized.append(text)
        return np.zeros(2400, dtype=np.float32)  # 0.1 s

    def save_wav(
        self, audio: np.ndarray, path: str | Path | None = None
    ) -> Path:
        return Path("fake.wav")


class FakeAI:
    """Records prompts; returns pre-canned replies."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def respond(self, user_input: str) -> str:
        self.prompts.append(user_input)
        return self._replies.pop(0)


class FakeEmitter:
    """Mimics a Qt signal (just needs .emit(str))."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def emit(self, wav_path: str) -> None:
        self.calls.append(wav_path)


class FakeSignals:
    """Mimics BotSignals."""

    def __init__(self) -> None:
        self.play_audio = FakeEmitter()


# ---------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------

def test_sakuya_bot_runs_one_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full turn: listen -> AI -> TTS -> play -> signal -> stop.

    No GPU, no disk, no audio device, no Ollama, no Qt.
    """
    stop_event = threading.Event()

    # When SakuyaBot calls sd.play(), immediately signal stop so the
    # "wait for playback" loop exits without sleeping for 0.6 s.
    def fake_play(audio, samplerate):
        stop_event.set()

    monkeypatch.setattr(bot_module.sd, "play", fake_play)
    monkeypatch.setattr(bot_module.sd, "stop", lambda: None)

    listener = FakeListener(["hello"])
    tts = FakeTTS()
    ai = FakeAI(["hi there"])
    signals = FakeSignals()

    bot = SakuyaBot(ai, stop_event, listener, tts, signals)
    bot.run()

    assert ai.prompts == ["hello"]
    assert tts.synthesized == ["hi there"]
    assert signals.play_audio.calls == ["fake.wav"]