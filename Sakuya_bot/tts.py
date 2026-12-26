"""Kokoro TTS wrapper: text -> 24 kHz float32 audio -> WAV for lip-sync."""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

# Avoid network calls to Hugging Face after the first download.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_LOGS", "-all")

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

from config import TTSConfig

logger = logging.getLogger(__name__)

# Kokoro's native output is 24 kHz float32.
SAMPLE_RATE = 24000


class TTS:
    """Owns the Kokoro pipeline and produces WAV files on demand."""

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self.sample_rate = SAMPLE_RATE  # 24000 Hz — Kokoro's native output
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

        if config.device.startswith("cuda"):
            try:
                logger.info("Loading Kokoro TTS on %s...", config.device)
                self.pipeline = KPipeline(
                    lang_code=config.lang_code,
                    repo_id="hexgrad/Kokoro-82M",
                    device=config.device,
                )
                self._actual_device = config.device
            except Exception as exc:
                logger.warning(
                    "CUDA TTS init failed (%s); falling back to CPU. "
                    "Expect slower synthesis.",
                    exc,
                )
                self.pipeline = KPipeline(
                    lang_code=config.lang_code,
                    repo_id="hexgrad/Kokoro-82M",
                    device="cpu",
                )
                self._actual_device = "cpu"
        else:
            logger.info("Loading Kokoro TTS on %s...", config.device)
            self.pipeline = KPipeline(
                lang_code=config.lang_code,
                repo_id="hexgrad/Kokoro-82M",
                device=config.device,
            )
            self._actual_device = config.device

        logger.info("Kokoro TTS loaded on %s.", self._actual_device)

    def synthesize(self, text: str) -> np.ndarray:
        """Returns a 1-D float32 array at 24 kHz."""
        fragments: list[np.ndarray] = []
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self._actual_device.startswith("cuda")
            else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            generator = self.pipeline(
                text,
                voice=self.config.voice,
                speed=self.config.speed,
                split_pattern=r"\n+",
            )
            for _gs, _ps, audio in generator:
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                fragments.append(audio)
        if not fragments:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(fragments)

    def save_wav(
        self,
        audio: np.ndarray,
        path: Optional[str | Path] = None,
    ) -> Path:
        """Writes `audio` to a WAV. If `path` is None, picks a unique
        file inside `self.config.cache_dir`."""
        if path is None:
            file_path = self.config.cache_dir / f"{uuid.uuid4()}.wav"
        else:
            file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(file_path), audio, SAMPLE_RATE)
        return file_path

    def synthesize_to_wav(
        self,
        text: str,
        path: Optional[str | Path] = None,
    ) -> Path:
        """Convenience: synthesize + save in one call."""
        audio = self.synthesize(text)
        return self.save_wav(audio, path)