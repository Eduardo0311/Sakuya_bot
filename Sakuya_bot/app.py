"""Qt application shell: viewer, hotkeys, signals, worker thread.

Responsibilities:
    - Factories that build Listener / TTS / ChatHistory / AIConnection.
    - `AppState`: owns the running instances, supports restarting the
      worker with a new configuration (option A from the plan).
    - `run_app`: wire everything up, block on the Qt event loop.

`main.py` calls `run_app(config)` after logging is configured.
"""

from __future__ import annotations

import logging
import signal
import sys
import threading
from typing import Callable, Optional

import sounddevice as sd
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from ai_connection import AIConnection
from bot import BotContext, BotSignals, SakuyaBot
from config import AIConfig, ASRConfig, Config, HistoryConfig, TTSConfig
from historial import ChatHistory
from hotkeys import HotkeyController
from listener import Listener
from logging_config import setup_logging
from settings_dialog import SettingsDialog
from tts import TTS
from viewer import Live2DViewer

logger = logging.getLogger(__name__)

CONFIG_PATH = "settings.json"  # overwritten at runtime; see main.py


# ---------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------

def build_listener(config: ASRConfig, hotkeys: HotkeyController) -> Listener:
    return Listener(hotkeys=hotkeys, config=config)


def build_tts(config: TTSConfig) -> TTS:
    return TTS(config)


def build_history(config: HistoryConfig) -> ChatHistory:
    return ChatHistory(config.file)


def build_ai(config: AIConfig, history: ChatHistory) -> AIConnection:
    return AIConnection(history, config)


# ---------------------------------------------------------------------
# Startup validation
# ---------------------------------------------------------------------

def validate_startup(config: Config) -> None:
    """Fails fast on missing required files; warns on optional ones."""
    if not config.viewer.model_path.is_file():
        raise FileNotFoundError(
            f"Live2D model not found: {config.viewer.model_path}. "
            f"Check viewer.model_path in settings.json."
        )
    if not config.ai.personality_file.is_file():
        logger.info(
            "Personality file not found: %s. Using system_prompt.",
            config.ai.personality_file,
        )


# ---------------------------------------------------------------------
# Worker entry point
# ---------------------------------------------------------------------

def run_bot_worker(
    config: Config,
    hotkeys: HotkeyController,
    ctx: BotContext,
    signals: BotSignals,
) -> None:
    """Builds components via factories and runs the bot loop."""
    try:
        listener = build_listener(config.asr, hotkeys)
        ctx.set_listener(listener)

        tts = build_tts(config.tts)
        history = build_history(config.history)
        ai = build_ai(config.ai, history)

        bot = SakuyaBot(ai, ctx.stop, listener, tts, signals)
        bot.run()
    except Exception:  # noqa: BLE001
        logger.exception("Bot thread failed")


# ---------------------------------------------------------------------
# Dialog trigger (cross-thread safe)
# ---------------------------------------------------------------------

class _DialogTrigger(QObject):
    """Emits a Qt signal from the pynput thread to open the dialog.

    The `QueuedConnection` guarantees the slot runs on the Qt main
    thread even though `emit()` is called from the pynput listener.
    """

    open_settings = Signal()

    def __init__(
        self,
        on_trigger: Callable[[], None],
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._on_trigger = on_trigger
        self.open_settings.connect(
            self._dispatch,
            Qt.ConnectionType.QueuedConnection,
        )

    def _dispatch(self) -> None:
        self._on_trigger()


# ---------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------

class AppState:
    """Holds the running components and knows how to restart them."""

    def __init__(self, config: Config, config_path: str) -> None:
        self.config = config
        self.config_path = config_path

        self.app: Optional[QApplication] = None
        self.viewer: Optional[Live2DViewer] = None
        self.hotkeys: Optional[HotkeyController] = None
        self.signals: Optional[BotSignals] = None
        self.ctx: Optional[BotContext] = None
        self.worker: Optional[threading.Thread] = None
        self._trigger: Optional[_DialogTrigger] = None

    # ---------- Lifecycle ----------

    def start(self, app: QApplication) -> None:
        self.app = app
        self._trigger = _DialogTrigger(self._open_settings_dialog)

        self._create_viewer()
        self._create_signals()
        self._create_hotkeys()
        self._create_worker()

    def request_stop(self) -> None:
        if self.ctx is not None:
            self.ctx.request_stop()

    def shutdown(self) -> None:
        if self.hotkeys is not None:
            self.hotkeys.stop()
        if self.ctx is not None:
            self.ctx.request_stop()
        if self.worker is not None:
            self.worker.join(timeout=2.0)

    # ---------- Component construction ----------

    def _create_viewer(self) -> None:
        self.viewer = Live2DViewer(self.config.viewer)
        self.viewer.show()

    def _create_signals(self) -> None:
        self.signals = BotSignals()
        if self.viewer is not None:
            self.signals.play_audio.connect(self.viewer.play_audio)

    def _create_hotkeys(self) -> None:
        self.hotkeys = HotkeyController(
            self.config.hotkeys,
            on_quit=self._on_quit_hotkey,
            on_settings=lambda: (
                self._trigger.open_settings.emit()
                if self._trigger is not None
                else None
            ),
        )
        self.hotkeys.start()

    def _create_worker(self) -> None:
        assert self.hotkeys is not None
        assert self.signals is not None

        self.ctx = BotContext()
        self.worker = threading.Thread(
            target=self._worker_target,
            name="sakuya-bot",
            daemon=True,
        )
        self.worker.start()

    def _worker_target(self) -> None:
        # Snapshot references so the finally clause cannot race with a
        # concurrent restart that replaces self.ctx.
        config = self.config
        hotkeys = self.hotkeys
        ctx = self.ctx
        signals = self.signals
        try:
            run_bot_worker(config, hotkeys, ctx, signals)
        finally:
            # Only quit the app if the worker exited without a stop being
            # requested — i.e. the user said "exit" or the worker failed.
            # On restart (option A), `ctx.stop` is set so we stay alive.
            if ctx is not None and not ctx.stop.is_set():
                if self.app is not None:
                    self.app.quit()

    # ---------- Hotkeys ----------

    def _on_quit_hotkey(self) -> None:
        logger.info("Quit hotkey detected. Shutting down...")
        sd.stop()
        if self.ctx is not None:
            self.ctx.request_stop()
        if self.app is not None:
            self.app.quit()

    # ---------- Settings dialog ----------

    def _open_settings_dialog(self) -> None:
        parent = self.viewer if isinstance(self.viewer, Live2DViewer) else None
        dialog = SettingsDialog(self.config, parent=parent)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_config = dialog.get_config()
            if new_config != self.config:
                self._apply_config(new_config)

    def _apply_config(self, new_config: Config) -> None:
        """Apply new config: validate, save, restart changed components.

        Option A: any change that touches the worker (AI / ASR / TTS /
        history) restarts the worker. Viewer and hotkeys are only
        recreated if their sub-config actually changed, so the window
        does not flicker for AI-only edits.
        """
        try:
            validate_startup(new_config)
        except FileNotFoundError as exc:
            QMessageBox.warning(
                self.viewer,
                "Invalid configuration",
                str(exc),
            )
            return

        logger.info("Applying new configuration...")

        from pathlib import Path
        new_config.save(Path(self.config_path))

        # Stop the current worker.
        if self.ctx is not None:
            self.ctx.request_stop()
        if self.worker is not None:
            self.worker.join(timeout=10.0)
            if self.worker.is_alive():
                logger.warning(
                    "Worker did not stop within timeout; proceeding anyway."
                )

        viewer_changed = new_config.viewer != self.config.viewer
        hotkeys_changed = new_config.hotkeys != self.config.hotkeys
        logging_changed = new_config.logging != self.config.logging

        if hotkeys_changed and self.hotkeys is not None:
            self.hotkeys.stop()
            self.hotkeys = None

        if viewer_changed and self.viewer is not None:
            old = self.viewer
            self.viewer = None
            old.close()
            old.deleteLater()

        self.config = new_config

        if logging_changed:
            setup_logging(
                level=new_config.logging.level,
                file=new_config.logging.file,
                force=True,
            )

        if self.viewer is None:
            self._create_viewer()

        self._create_signals()

        if self.hotkeys is None:
            self._create_hotkeys()

        self._create_worker()

        logger.info("Configuration applied.")


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

def run_app(config: Config, config_path: str) -> None:
    validate_startup(config)
    app = QApplication(sys.argv)

    # The Live2D viewer is a Qt.Tool window, so it does not carry the
    # WA_QuitOnClose attribute. The settings dialog *does*. Without this,
    # closing the dialog triggers Qt's default "last primary window
    # closed → quit" behaviour and kills the whole app even though the
    # viewer is still on screen. Quitting is handled explicitly by
    # `app.quit()` in the F10 hotkey handler, the worker's exit path,
    # and the Ctrl+C handler — so disabling the default here is safe.
    app.setQuitOnLastWindowClosed(False)

    state = AppState(config, config_path)
    state.start(app)

    def _shutdown(*_args) -> None:
        logger.info("Ctrl+C detected. Shutting down...")
        sd.stop()
        state.request_stop()
        app.quit()

    signal.signal(signal.SIGINT, _shutdown)
    timer = QTimer()
    timer.timeout.connect(lambda: None)
    timer.start(200)

    try:
        app.exec()
    finally:
        state.shutdown()

    logger.info("Bot stopped. History saved.")