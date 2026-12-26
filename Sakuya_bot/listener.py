"""Local ASR listener: microphone capture + faster-whisper transcription.

Recording is triggered by a global hotkey (hold to record, release to
stop), handled by hotkeys.HotkeyController.

Requires: faster-whisper, sounddevice, numpy, pynput.
GPU: CUDA 12.8 + cuDNN 9 (see README for RTX 5060 specifics).
"""

from __future__ import annotations

import glob
import logging
import os
import site
import threading
import time

import numpy as np
import sounddevice as sd

from config import ASRConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SAMPLE_RATE = 16000          # Whisper expects 16 kHz
CHANNELS = 1                 # mono
DTYPE = "float32"
BLOCK_SIZE = 1024            # ~64 ms per block at 16 kHz


# ---------------------------------------------------------------------
# CUDA environment
# ---------------------------------------------------------------------

def prepare_cuda_env() -> None:
    """Sets CUDA env vars so ctranslate2 finds its DLLs.

    Must run before `WhisperModel` is instantiated: that is when the
    CUDA driver initializes (and reads CUDA_MODULE_LOADING) and when
    ctranslate2 searches PATH for the NVIDIA wheel DLLs.

    Safe to call multiple times; idempotent.
    """
    os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
    for folder in site.getsitepackages():
        for path in glob.glob(os.path.join(folder, "nvidia", "*", "bin")):
            os.environ["PATH"] = path + os.pathsep + os.environ["PATH"]


# ---------------------------------------------------------------------
# Microphone capture
# ---------------------------------------------------------------------

def record_while_key_held(
    hotkeys,
    stop_event: threading.Event,
) -> np.ndarray:
    """Records audio while the record key is held down.

    Blocks until the user presses the record key, then captures samples
    until release. If `stop_event` fires at any point, returns an empty
    array immediately so the bot loop can exit.

    The microphone stream stays open the whole time; the callback only
    appends samples while `hotkeys.recording` is set, so we avoid the
    latency of opening/closing the device on every turn.
    """
    chunks: list[np.ndarray] = []

    def _callback(indata, frames, time_info, status):
        if status:
            # Optional: log(status) for debugging
            pass
        if hotkeys.recording.is_set():
            chunks.append(indata.copy().reshape(-1))

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        blocksize=BLOCK_SIZE,
        callback=_callback,
    )
    with stream:
        # Wait for the user to press the record key (or a stop signal).
        while not hotkeys.recording.is_set() and not stop_event.is_set():
            time.sleep(0.05)

        if stop_event.is_set():
            return np.zeros(0, dtype=np.float32)

        logger.info("Recording... release the key to stop.")

        # Wait for the user to release the record key (or a stop signal).
        while hotkeys.recording.is_set() and not stop_event.is_set():
            time.sleep(0.02)

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks).astype(np.float32)
    logger.info("Captured %.2f s of audio.", len(audio) / SAMPLE_RATE)
    return audio


# ---------------------------------------------------------------------
# ASR
# ---------------------------------------------------------------------

class Listener:
    """Owns the WhisperModel and exposes listen() -> str | None.

    Mirrors the old ChatReader.next_comment() contract so the
    orchestrator can swap sources without changing its loop.
    """

    def __init__(self, hotkeys, config: ASRConfig) -> None:
        self.hotkeys = hotkeys
        self.config = config
        self._stop = threading.Event()

        if config.device.startswith("cuda"):
            prepare_cuda_env()

        # Imported lazily: ctranslate2 may load CUDA DLLs on import, and
        # prepare_cuda_env() must have run first.
        from faster_whisper import WhisperModel

        if config.device.startswith("cuda"):
            try:
                logger.info(
                    "Loading faster-whisper '%s' on %s (%s)...",
                    config.model_size, config.device, config.compute_type,
                )
                self.model = WhisperModel(
                    config.model_size,
                    device=config.device,
                    compute_type=config.compute_type,
                )
            except Exception as exc:
                logger.warning(
                    "CUDA ASR init failed (%s); falling back to CPU (int8). "
                    "Expect slower transcription.",
                    exc,
                )
                self.model = WhisperModel(
                    config.model_size,
                    device="cpu",
                    compute_type="int8",
                )
        else:
            logger.info(
                "Loading faster-whisper '%s' on %s (%s)...",
                config.model_size, config.device, config.compute_type,
            )
            self.model = WhisperModel(
                config.model_size,
                device=config.device,
                compute_type=config.compute_type,
            )

        logger.info("ASR model loaded.")
        self._warmup()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()

    def _warmup(self) -> None:
        """Runs one trivial inference to trigger lazy CUDA initialization.

        CTranslate2 loads weights when WhisperModel is constructed, but
        compiles CUDA kernels and creates cuBLAS handles on the first
        encode(). Consuming the generator here moves that cost to startup.
        """
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1 s of silence
        logger.info("Warming up ASR model (first-run CUDA init)...")
        t0 = time.time()
        segments, _ = self.model.transcribe(
            silence,
            language=self.config.language,
            vad_filter=False,
            beam_size=1,
        )
        for _ in segments:
            pass
        logger.info("Warm-up done in %.2f s.", time.time() - t0)

    def listen(self) -> str | None:
        """Records one utterance (hold-to-talk) and returns its transcript.

        Returns None if stopped, if a stop signal fires while recording,
        or if the transcript is empty.
        """
        if self._stop.is_set():
            return None

        audio = record_while_key_held(self.hotkeys, self._stop)
        if audio.size == 0:
            return None
        if len(audio) < SAMPLE_RATE // 2:  # less than 0.5 s of audio
            logger.info("Too short, ignoring.")
            return None

        return self.transcribe(audio)

    def transcribe(self, audio: np.ndarray) -> str | None:
        """Runs faster-whisper on a 1-D float32 array and returns text."""
        segments, info = self.model.transcribe(
            audio,
            language=self.config.language,
            vad_filter=self.config.vad_filter,
            vad_parameters=dict(min_silence_duration_ms=500),
            beam_size=5,
        )
        text = "".join(segment.text for segment in segments).strip()
        if not text:
            logger.info("Empty transcript.")
            return None
        logger.info("Heard: %s", text)
        return text