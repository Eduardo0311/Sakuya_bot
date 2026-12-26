"""Typed configuration objects with JSON persistence.

Every configurable value in the assistant lives here. Modules receive
a sub-config (AIConfig, TTSConfig, …) and never read from a global.

Design:
    - Sub-configs are frozen dataclasses, validated in __post_init__.
    - `Config.load` tolerates missing keys and old files; corrupt JSON
      falls back to defaults with a warning.
    - Paths serialise as strings, tuples as lists.
    - Hotkeys are plain strings ("f2") so this module has no runtime
      dependency on pynput. `keymap.py` resolves them for the hotkey
      controller (and the settings dialog).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, Union, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class AIConfig:
    model: str = "qwen3.5:4b"
    personality_file: Path = Path("personality.md")
    system_prompt: str = "You are an AI assistant with long-term persistent memory."
    dates_to_remember: tuple[str, ...] = ()
    temperature: float = 0.7
    think: bool = False
    max_context_pairs: int = 20
    request_timeout: float = 60.0
    request_retries: int = 1
     # --- Ollama tuning ---
    num_ctx: int = 4096          # context window; default for qwen3.5 may be 32K+
    num_gpu: int = 99            # layers on GPU; 99 = "all, don't ask"
    num_predict: int = 200       # max tokens per reply; -1 = unlimited
    keep_alive: str = "5m"       # Ollama unloads after this much idle
    # --- Tool calling ---
    tools_enabled: bool = True
    tool_iterations_max: int = 5

    def __post_init__(self) -> None:
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(
                f"AIConfig.temperature must be in [0, 2], got {self.temperature!r}"
            )
        if self.max_context_pairs < 0:
            raise ValueError(
                f"AIConfig.max_context_pairs must be >= 0, "
                f"got {self.max_context_pairs!r}"
            )
        if not self.model:
            raise ValueError("AIConfig.model must not be empty")
        if self.request_timeout <= 0:
            raise ValueError(
                f"AIConfig.request_timeout must be positive, "
                f"got {self.request_timeout!r}"
            )
        if self.request_retries < 0:
            raise ValueError(
                f"AIConfig.request_retries must be >= 0, "
                f"got {self.request_retries!r}"
            )
        if self.tool_iterations_max < 1:
            raise ValueError(
                f"AIConfig.tool_iterations_max must be >= 1, "
                f"got {self.tool_iterations_max!r}"
            )


@dataclass(frozen=True)
class ASRConfig:
    model_size: str = "medium"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: str = "en"
    vad_filter: bool = True

    def __post_init__(self) -> None:
        if not self.model_size:
            raise ValueError("ASRConfig.model_size must not be empty")
        if not (self.device == "cpu" or self.device.startswith("cuda")):
            raise ValueError(
                f"ASRConfig.device must be 'cpu' or 'cuda*', got {self.device!r}"
            )


@dataclass(frozen=True)
class TTSConfig:
    voice: str = "af_heart"
    speed: float = 1.0
    device: str = "cuda"
    cache_dir: Path = Path("audio_cache")
    lang_code: str = "a"

    def __post_init__(self) -> None:
        if not 0.5 <= self.speed <= 2.0:
            raise ValueError(
                f"TTSConfig.speed must be in [0.5, 2.0], got {self.speed!r}"
            )
        if not (self.device == "cpu" or self.device.startswith("cuda")):
            raise ValueError(
                f"TTSConfig.device must be 'cpu' or 'cuda*', got {self.device!r}"
            )
        if not self.voice:
            raise ValueError("TTSConfig.voice must not be empty")


@dataclass(frozen=True)
class ViewerConfig:
    model_path: Path = Path("Sakuya/object_live2d_009_101.asset.model3.json")
    width: int = 400
    height: int = 600

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"ViewerConfig.width/height must be positive, "
                f"got {self.width}x{self.height}"
            )


@dataclass(frozen=True)
class HotkeyConfig:
    record_key: str = "f2"
    quit_key: str = "f10"
    settings_key: str = "f9"
    # Validation happens in keymap.parse_key when the controller
    # (or the settings dialog) is constructed, to keep this module
    # free of a pynput dependency.


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    file: Optional[Path] = None

    def __post_init__(self) -> None:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level.upper() not in valid:
            raise ValueError(
                f"LoggingConfig.level must be one of {sorted(valid)}, "
                f"got {self.level!r}"
            )


@dataclass(frozen=True)
class HistoryConfig:
    file: Path = Path("chat_history.json")


# ---------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """Root configuration. Compose of all sub-configs."""

    ai: AIConfig = field(default_factory=AIConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)

    # ---------- Persistence ----------

    @classmethod
    def load(cls, path: Path) -> "Config":
        """Loads config from `path`. Missing file → defaults.

        Corrupt JSON → warning + defaults. Invalid values → ValueError
        (the caller should show the user the offending field).
        """
        if not path.exists():
            return cls()

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read %s (%s); using defaults.", path, exc)
            return cls()

        if not isinstance(data, dict):
            logger.warning("%s is not a JSON object; using defaults.", path)
            return cls()

        return cls(
            ai=_from_dict(AIConfig, data.get("ai", {})),
            asr=_from_dict(ASRConfig, data.get("asr", {})),
            tts=_from_dict(TTSConfig, data.get("tts", {})),
            viewer=_from_dict(ViewerConfig, data.get("viewer", {})),
            hotkeys=_from_dict(HotkeyConfig, data.get("hotkeys", {})),
            logging=_from_dict(LoggingConfig, data.get("logging", {})),
            history=_from_dict(HistoryConfig, data.get("history", {})),
        )

    def save(self, path: Path) -> None:
        """Writes config to `path` atomically (tmp file + os.replace)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(_to_serializable(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, path)


# ---------------------------------------------------------------------
# (De)serialisation helpers
# ---------------------------------------------------------------------

def _to_serializable(obj: Any) -> Any:
    """Recursively converts dataclasses/Paths/tuples to JSON-safe values."""
    if is_dataclass(obj):
        return {f.name: _to_serializable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return [_to_serializable(item) for item in obj]
    return obj


def _from_dict(cls, data: dict) -> Any:
    """Builds a dataclass `cls` from `data`, coercing Path/tuple fields.

    Unknown keys are silently ignored; missing keys fall back to the
    dataclass defaults. This is what makes old settings files (from
    previous versions) still loadable.
    """
    if not isinstance(data, dict):
        return cls()

    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        hint = hints.get(f.name)
        kwargs[f.name] = (
            _coerce_value(data[f.name], hint) if hint is not None else data[f.name]
        )
    return cls(**kwargs)


def _coerce_value(value: Any, hint: Any) -> Any:
    """Converts a JSON value to the type declared by `hint`."""
    if value is None:
        return None

    origin = get_origin(hint)
    # Optional[X] / X | None → unwrap to X
    if origin is Union or str(origin) == "<class 'types.UnionType'>":
        args = [a for a in get_args(hint) if a is not type(None)]
        if len(args) == 1:
            return _coerce_value(value, args[0])
        return value

    # Path from string
    if hint is Path:
        return value if isinstance(value, Path) else Path(value)

    # tuple[...] from list
    if origin is tuple:
        if isinstance(value, tuple):
            return value
        if isinstance(value, list):
            elem_hint = get_args(hint)[0] if get_args(hint) else str
            return tuple(_coerce_value(v, elem_hint) for v in value)

    return value