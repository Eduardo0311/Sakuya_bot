"""Live2D viewer using PySide6 + live2d-py 1.1.1 (unified API).

Phase 3: frameless, transparent, always-on-top window that loads a
Cubism 3.0+ model (.model3.json) and renders it with OpenGL.

In live2d-py 1.1.1 there is no `live2d.v3` submodule and no `LAppModel`;
the unified entry point is `live2d.Model`, which handles Cubism 2.x
and 3.x models with the same API.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, QPoint
from PySide6.QtGui import QMouseEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication

import live2d
from live2d.utils.lipsync import WavHandler

from config import ViewerConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_FPS = 60
MOUTH_OPEN_GAIN = 3.0


# ---------------------------------------------------------------------
# Platform init (must happen once, before glInit / Model creation)
# ---------------------------------------------------------------------

_live2d_platform_ready = False


def _ensure_live2d_platform() -> None:
    """Calls live2d.init() exactly once."""
    global _live2d_platform_ready
    if not _live2d_platform_ready:
        live2d.init()
        _live2d_platform_ready = True


# ---------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------


class Live2DViewer(QOpenGLWidget):
    """Frameless transparent window that renders a Live2D model."""

    def __init__(self, config: ViewerConfig) -> None:
        super().__init__()
        _ensure_live2d_platform()

        self.config = config
        self.model_json_path = os.path.normpath(str(config.model_path))
        self.model: Optional[live2d.Model] = None
        self.wav_handler = WavHandler()
        self._drag_pos: QPoint | None = None

        # --- Window flags: frameless, transparent, always on top, no taskbar ---
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)

        # --- Size and initial position (bottom-right corner by default) ---
        self.resize(config.width, config.height)
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(
            screen.right() - config.width - 20,
            screen.bottom() - config.height - 20,
        )

        # --- 60 FPS timer ---
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(int(1000 / DEFAULT_FPS))

    # ------------------------------------------------------------------
    # OpenGL lifecycle
    # ------------------------------------------------------------------

    def initializeGL(self) -> None:
        self.makeCurrent()
        live2d.glInit()  # platform was initialized in __init__

        try:
            self.model = live2d.Model()
            self.model.LoadModelJson(self.model_json_path)
            self.model.Resize(self.width(), self.height())
        except Exception:  # noqa: BLE001
            logger.exception("Could not load Live2D model")
            QApplication.instance().quit()

    def paintGL(self) -> None:
        # Clear with alpha 0 so the Qt window stays transparent.
        live2d.clearBuffer(0.0, 0.0, 0.0, 0.0)

        if self.model is None:
            return

        # Update resets parameters, so set the mouth AFTER Update().
        self.model.Update()

        # Lip-sync: drive the mouth from WAV RMS while audio is playing.
        if self.wav_handler.Update():
            mouth_open = self.wav_handler.GetRms() * MOUTH_OPEN_GAIN
            self.model.SetParamById(
                live2d.StandardParamsV3.ParamMouthOpenY,
                mouth_open,
                1.0,
            )
        else:
            # Reset the mouth when the WAV finishes.
            self.model.SetParamById(
                live2d.StandardParamsV3.ParamMouthOpenY,
                0.0,
                1.0,
            )

        self.model.Draw()

    def resizeGL(self, w: int, h: int) -> None:
        if self.model is not None:
            self.model.Resize(w, h)

    # ------------------------------------------------------------------
    # Audio / lip-sync
    # ------------------------------------------------------------------

    def play_audio(self, wav_path: str) -> None:
        """Starts lip-sync for a WAV file. Call from the Qt thread."""
        self.wav_handler.Start(wav_path)

    # ------------------------------------------------------------------
    # Window dragging (frameless window has no title bar)
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = (
                event.globalPosition().toPoint()
                - self.frameGeometry().topLeft()
            )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_pos is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_pos = None


# ---------------------------------------------------------------------
# Standalone test entrypoint
# ---------------------------------------------------------------------


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python viewer.py <path/to/model.model3.json>")
        sys.exit(1)

    app = QApplication(sys.argv)
    viewer = Live2DViewer(ViewerConfig(model_path=Path(sys.argv[1])))
    viewer.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()