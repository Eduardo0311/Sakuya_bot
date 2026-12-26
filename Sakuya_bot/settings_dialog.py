"""Settings dialog for editing the Config interactively.

Shows a QTabWidget with one tab per Config section. Each tab exposes
`get_config()` returning the sub-config built from form values.

The dialog returns the resulting Config via `get_config()`. Applying
it (save + restart) is the caller's responsibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config import (
    AIConfig,
    ASRConfig,
    Config,
    HistoryConfig,
    HotkeyConfig,
    LoggingConfig,
    TTSConfig,
    ViewerConfig,
)
from keymap import parse_key


# ---------------------------------------------------------------------
# Base tab
# ---------------------------------------------------------------------

class _ConfigTab(QWidget):
    """Form layout with helpers for path pickers."""

    def __init__(self) -> None:
        super().__init__()
        self._layout = QFormLayout()
        self.setLayout(self._layout)

    def _add_path_row(
        self,
        label: str,
        initial: Path,
        *,
        is_dir: bool = False,
    ) -> QLineEdit:
        edit = QLineEdit(str(initial))
        btn = QPushButton("...")
        btn.setFixedWidth(30)

        def pick() -> None:
            if is_dir:
                chosen = QFileDialog.getExistingDirectory(
                    self, f"Select {label}"
                )
            else:
                chosen, _ = QFileDialog.getOpenFileName(
                    self, f"Select {label}"
                )
            if chosen:
                edit.setText(chosen)

        btn.clicked.connect(pick)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit)
        layout.addWidget(btn)
        self._layout.addRow(label, row)
        return edit

    def get_config(self) -> Any:
        raise NotImplementedError


# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------

class AITab(_ConfigTab):
    def __init__(self, config: AIConfig) -> None:
        super().__init__()

        self._model = QLineEdit(config.model)
        self._layout.addRow("Model:", self._model)

        self._temperature = QDoubleSpinBox()
        self._temperature.setRange(0.0, 2.0)
        self._temperature.setSingleStep(0.05)
        self._temperature.setDecimals(2)
        self._temperature.setValue(config.temperature)
        self._layout.addRow("Temperature:", self._temperature)

        self._think = QCheckBox("Enable thinking (Qwen reasoning)")
        self._think.setChecked(config.think)
        self._layout.addRow("Think:", self._think)

        self._max_pairs = QSpinBox()
        self._max_pairs.setRange(0, 500)
        self._max_pairs.setValue(config.max_context_pairs)
        self._layout.addRow("Max context pairs:", self._max_pairs)

        self._personality_file = self._add_path_row(
            "Personality file:", config.personality_file
        )

        self._system_prompt = QTextEdit(config.system_prompt)
        self._system_prompt.setMaximumHeight(80)
        self._layout.addRow("System prompt:", self._system_prompt)

        self._timeout = QDoubleSpinBox()
        self._timeout.setRange(0.1, 300.0)
        self._timeout.setSingleStep(0.5)
        self._timeout.setDecimals(1)
        self._timeout.setSuffix(" s")
        self._timeout.setValue(config.request_timeout)
        self._layout.addRow("Request timeout:", self._timeout)

        self._retries = QSpinBox()
        self._retries.setRange(0, 10)
        self._retries.setValue(config.request_retries)
        self._layout.addRow("Request retries:", self._retries)

        self._tools_enabled = QCheckBox("Enable tool use (open browser, search, etc.)")
        self._tools_enabled.setChecked(config.tools_enabled)
        self._layout.addRow("Tools:", self._tools_enabled)

        self._tool_iters = QSpinBox()
        self._tool_iters.setRange(1, 20)
        self._tool_iters.setValue(config.tool_iterations_max)
        self._layout.addRow("Max tool iterations:", self._tool_iters)

    def get_config(self) -> AIConfig:
        return AIConfig(
            model=self._model.text(),
            personality_file=Path(self._personality_file.text()),
            system_prompt=self._system_prompt.toPlainText(),
            temperature=self._temperature.value(),
            think=self._think.isChecked(),
            max_context_pairs=self._max_pairs.value(),
            request_timeout=self._timeout.value(),
            request_retries=self._retries.value(),
            tools_enabled=self._tools_enabled.isChecked(),
            tool_iterations_max=self._tool_iters.value(),
        )


class ASRTab(_ConfigTab):
    def __init__(self, config: ASRConfig) -> None:
        super().__init__()

        self._model_size = QComboBox()
        self._model_size.setEditable(True)
        self._model_size.addItems([
            "tiny", "base", "small", "medium", "large-v2", "large-v3",
        ])
        self._model_size.setCurrentText(config.model_size)
        self._layout.addRow("Model size:", self._model_size)

        self._device = QComboBox()
        self._device.setEditable(True)
        self._device.addItems(["cuda", "cpu"])
        self._device.setCurrentText(config.device)
        self._layout.addRow("Device:", self._device)

        self._compute_type = QComboBox()
        self._compute_type.setEditable(True)
        self._compute_type.addItems([
            "float16", "int8_float16", "int8", "float32",
        ])
        self._compute_type.setCurrentText(config.compute_type)
        self._layout.addRow("Compute type:", self._compute_type)

        self._language = QComboBox()
        self._language.setEditable(True)
        self._language.addItems([
            "en", "es", "fr", "de", "it", "pt", "ru", "ja", "ko", "zh",
        ])
        self._language.setCurrentText(config.language)
        self._layout.addRow("Language:", self._language)

        self._vad_filter = QCheckBox("Filter silence with VAD")
        self._vad_filter.setChecked(config.vad_filter)
        self._layout.addRow("VAD filter:", self._vad_filter)

    def get_config(self) -> ASRConfig:
        return ASRConfig(
            model_size=self._model_size.currentText(),
            device=self._device.currentText(),
            compute_type=self._compute_type.currentText(),
            language=self._language.currentText(),
            vad_filter=self._vad_filter.isChecked(),
        )


class TTSTab(_ConfigTab):
    def __init__(self, config: TTSConfig) -> None:
        super().__init__()

        self._voice = QComboBox()
        self._voice.setEditable(True)
        self._voice.addItems([
            "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica",
            "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
            "am_michael", "am_onyx", "am_puck", "am_santa",
            "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
            "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
        ])
        self._voice.setCurrentText(config.voice)
        self._layout.addRow("Voice:", self._voice)

        self._speed = QDoubleSpinBox()
        self._speed.setRange(0.5, 2.0)
        self._speed.setSingleStep(0.05)
        self._speed.setDecimals(2)
        self._speed.setValue(config.speed)
        self._layout.addRow("Speed:", self._speed)

        self._device = QComboBox()
        self._device.setEditable(True)
        self._device.addItems(["cuda", "cpu"])
        self._device.setCurrentText(config.device)
        self._layout.addRow("Device:", self._device)

        self._cache_dir = self._add_path_row(
            "Cache dir:", config.cache_dir, is_dir=True
        )

        self._lang_code = QLineEdit(config.lang_code)
        self._lang_code.setToolTip(
            "'a' American English, 'b' British English, …"
        )
        self._layout.addRow("Language code:", self._lang_code)

    def get_config(self) -> TTSConfig:
        return TTSConfig(
            voice=self._voice.currentText(),
            speed=self._speed.value(),
            device=self._device.currentText(),
            cache_dir=Path(self._cache_dir.text()),
            lang_code=self._lang_code.text(),
        )


class ViewerTab(_ConfigTab):
    def __init__(self, config: ViewerConfig) -> None:
        super().__init__()

        self._model_path = self._add_path_row(
            "Model path:", config.model_path
        )

        self._width = QSpinBox()
        self._width.setRange(100, 2000)
        self._width.setSingleStep(50)
        self._width.setValue(config.width)
        self._layout.addRow("Width:", self._width)

        self._height = QSpinBox()
        self._height.setRange(100, 2000)
        self._height.setSingleStep(50)
        self._height.setValue(config.height)
        self._layout.addRow("Height:", self._height)

    def get_config(self) -> ViewerConfig:
        return ViewerConfig(
            model_path=Path(self._model_path.text()),
            width=self._width.value(),
            height=self._height.value(),
        )


class HotkeysTab(_ConfigTab):
    def __init__(self, config: HotkeyConfig) -> None:
        super().__init__()

        self._record = QLineEdit(config.record_key)
        self._record.setToolTip(
            "Single char (e.g. 'r') or named key (f1..f12, space, tab, esc, …)"
        )
        self._layout.addRow("Record key:", self._record)

        self._quit = QLineEdit(config.quit_key)
        self._layout.addRow("Quit key:", self._quit)

        self._settings = QLineEdit(config.settings_key)
        self._layout.addRow("Settings key:", self._settings)

    def get_config(self) -> HotkeyConfig:
        config = HotkeyConfig(
            record_key=self._record.text().strip(),
            quit_key=self._quit.text().strip(),
            settings_key=self._settings.text().strip(),
        )
        for name, key in [
            ("record_key", config.record_key),
            ("quit_key", config.quit_key),
            ("settings_key", config.settings_key),
        ]:
            try:
                parse_key(key)
            except ValueError as exc:
                raise ValueError(f"Invalid {name}: {exc}") from exc
        return config


class LoggingTab(_ConfigTab):
    def __init__(self, config: LoggingConfig) -> None:
        super().__init__()

        self._level = QComboBox()
        self._level.addItems(
            ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        )
        self._level.setCurrentText(config.level.upper())
        self._layout.addRow("Level:", self._level)

        initial_file = config.file if config.file is not None else Path("")
        self._file = self._add_path_row("Log file:", initial_file)
        self._file.setPlaceholderText("(empty = stderr only)")

    def get_config(self) -> LoggingConfig:
        file_text = self._file.text().strip()
        return LoggingConfig(
            level=self._level.currentText(),
            file=Path(file_text) if file_text else None,
        )


class HistoryTab(_ConfigTab):
    def __init__(self, config: HistoryConfig) -> None:
        super().__init__()
        self._file = self._add_path_row("History file:", config.file)

    def get_config(self) -> HistoryConfig:
        return HistoryConfig(file=Path(self._file.text()))


# ---------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------

class SettingsDialog(QDialog):
    """Edit the full Config in tabs. Call `get_config()` after exec()."""

    def __init__(
        self,
        config: Config,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Sakuya Settings")
        self.setMinimumWidth(520)
        self._centered = False

        # The Live2D viewer is always-on-top; without this flag the
        # dialog would appear behind it and be unclickable.
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

        self._result_config: Config | None = None

        self._ai_tab = AITab(config.ai)
        self._asr_tab = ASRTab(config.asr)
        self._tts_tab = TTSTab(config.tts)
        self._viewer_tab = ViewerTab(config.viewer)
        self._hotkeys_tab = HotkeysTab(config.hotkeys)
        self._logging_tab = LoggingTab(config.logging)
        self._history_tab = HistoryTab(config.history)

        tabs = QTabWidget()
        tabs.addTab(self._ai_tab, "AI")
        tabs.addTab(self._asr_tab, "ASR")
        tabs.addTab(self._tts_tab, "TTS")
        tabs.addTab(self._viewer_tab, "Viewer")
        tabs.addTab(self._hotkeys_tab, "Hotkeys")
        tabs.addTab(self._logging_tab, "Logging")
        tabs.addTab(self._history_tab, "History")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)

    def showEvent(self, event) -> None:  # noqa: ANN001 (Qt event)
        super().showEvent(event)
        if not self._centered:
            # First show: center the dialog on the primary screen.
            # `adjustSize()` forces the layout to settle so frameGeometry()
            # reports the final window size.
            self.adjustSize()
            screen = QApplication.primaryScreen().availableGeometry()
            frame = self.frameGeometry()
            frame.moveCenter(screen.center())
            self.move(frame.topLeft())
            self._centered = True

        # Bring to front among always-on-top windows (the viewer is one).
        self.raise_()
        self.activateWindow()

    def _on_accept(self) -> None:
        try:
            config = self._build_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid configuration", str(exc))
            return
        self._result_config = config
        self.accept()

    def _build_config(self) -> Config:
        return Config(
            ai=self._ai_tab.get_config(),
            asr=self._asr_tab.get_config(),
            tts=self._tts_tab.get_config(),
            viewer=self._viewer_tab.get_config(),
            hotkeys=self._hotkeys_tab.get_config(),
            logging=self._logging_tab.get_config(),
            history=self._history_tab.get_config(),
        )

    def get_config(self) -> Config:
        if self._result_config is None:
            raise RuntimeError("get_config() called before dialog was accepted")
        return self._result_config