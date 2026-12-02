"""
Transparent chalkboard / whiteboard annotation overlay for the 3D MoleculeViewer.

Designed for teaching with a Wacom tablet & stylus (or mouse/trackpad):
- Supports Qt6 QTabletEvent sub-pixel positioning, stylus pressure sensitivity,
  and automatic eraser detection when flipping the Wacom stylus.
- Passes 100% of mouse/wheel/touch events through to the 3D OpenGL viewer when
  Annotate mode is turned off, while optionally keeping annotations visible.
- Includes a compact floating mini-toolbar (Pen, Highlighter, Eraser, colors,
  width, Undo, Clear, Save PNG with 3D molecule composite).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets


@dataclass
class AnnotationStroke:
    """Single freehand stroke (pen, highlighter, or eraser)."""
    tool: str  # "pen" | "highlighter" | "eraser"
    color: QtGui.QColor
    base_width: float
    points: List[Tuple[QtCore.QPointF, float]] = field(default_factory=list)  # (pos, pressure)


class AnnotationOverlay(QtWidgets.QWidget):
    """Transparent drawing layer overlaid directly on top of MoleculeViewer."""

    drawing_mode_changed = QtCore.pyqtSignal(bool)

    PALETTE = [
        ("Red", "#ef4444"),
        ("Yellow", "#facc15"),
        ("Cyan", "#38bdf8"),
        ("Green", "#22c55e"),
        ("White", "#ffffff"),
        ("Black", "#111827"),
    ]

    def __init__(self, target_viewer: QtWidgets.QWidget):
        super().__init__(target_viewer)
        self._viewer = target_viewer
        self._drawing_enabled: bool = False
        self._tool: str = "pen"
        self._color: QtGui.QColor = QtGui.QColor("#ef4444")
        self._base_width: float = 3.5

        self._strokes: List[AnnotationStroke] = []
        self._active_stroke: Optional[AnnotationStroke] = None
        self._tablet_down: bool = False

        # Transparent overlay attributes
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TabletTracking, False)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(False)

        # Keep geometry synced with the 3D viewer
        self._viewer.installEventFilter(self)
        self.setGeometry(self._viewer.rect())

        # Compact floating mini-toolbar (child of viewer so it stays interactive)
        self.toolbar = self._build_floating_toolbar(target_viewer)
        self.toolbar.hide()
        self.hide()

    # ------------------------------------------------------------------
    # Floating Mini-Toolbar
    # ------------------------------------------------------------------
    def _build_floating_toolbar(self, parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame(parent)
        bar.setObjectName("AnnotationMiniBar")
        bar.setStyleSheet(
            "QFrame#AnnotationMiniBar {"
            "  background-color: rgba(15, 23, 42, 225);"
            "  border: 1px solid #475569;"
            "  border-radius: 8px;"
            "}"
            "QFrame#AnnotationMiniBar QPushButton {"
            "  color: #f8fafc; background-color: #1e293b; border: 1px solid #475569;"
            "  border-radius: 4px; padding: 3px 7px; font-size: 11px; font-weight: bold;"
            "}"
            "QFrame#AnnotationMiniBar QPushButton:checked {"
            "  background-color: #0284c7; border: 1px solid #38bdf8;"
            "}"
            "QFrame#AnnotationMiniBar QPushButton:hover {"
            "  background-color: #334155;"
            "}"
        )

        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)

        self._tool_group = QtWidgets.QButtonGroup(bar)
        self._tool_group.setExclusive(True)

        self.btn_pen = QtWidgets.QPushButton("✏️ Pen")
        self.btn_pen.setCheckable(True)
        self.btn_pen.setChecked(True)
        self.btn_pen.setToolTip("Freehand pen (supports Wacom stylus pressure)")
        self.btn_pen.clicked.connect(lambda: self.set_tool("pen"))
        self._tool_group.addButton(self.btn_pen)
        lay.addWidget(self.btn_pen)

        self.btn_highlighter = QtWidgets.QPushButton("🖍 Highlight")
        self.btn_highlighter.setCheckable(True)
        self.btn_highlighter.setToolTip("Semi-transparent highlighter")
        self.btn_highlighter.clicked.connect(lambda: self.set_tool("highlighter"))
        self._tool_group.addButton(self.btn_highlighter)
        lay.addWidget(self.btn_highlighter)

        self.btn_eraser = QtWidgets.QPushButton("🧽 Eraser")
        self.btn_eraser.setCheckable(True)
        self.btn_eraser.setToolTip("Erase strokes (or flip your Wacom stylus to the eraser tip)")
        self.btn_eraser.clicked.connect(lambda: self.set_tool("eraser"))
        self._tool_group.addButton(self.btn_eraser)
        lay.addWidget(self.btn_eraser)

        # Color swatches (rendered as QIcon circles so theme QSS checks never flag ink colors)
        self._color_buttons: List[QtWidgets.QPushButton] = []
        for name, hex_col in self.PALETTE:
            btn_c = QtWidgets.QPushButton("")
            btn_c.setFixedSize(22, 22)
            btn_c.setToolTip(f"Ink color: {name}")
            pix = QtGui.QPixmap(14, 14)
            pix.fill(QtCore.Qt.GlobalColor.transparent)
            p = QtGui.QPainter(pix)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            p.setBrush(QtGui.QColor(hex_col))
            p.setPen(QtGui.QPen(QtGui.QColor("#94a3b8"), 1.5))
            p.drawEllipse(1, 1, 12, 12)
            p.end()
            btn_c.setIcon(QtGui.QIcon(pix))
            btn_c.setIconSize(QtCore.QSize(14, 14))
            btn_c.clicked.connect(lambda _checked=False, c=hex_col: self.set_color(c))
            lay.addWidget(btn_c)
            self._color_buttons.append(btn_c)

        # Stroke width selector
        self.combo_width = QtWidgets.QComboBox()
        self.combo_width.addItem("Fine", 2.0)
        self.combo_width.addItem("Med", 3.5)
        self.combo_width.addItem("Bold", 6.5)
        self.combo_width.setCurrentIndex(1)
        self.combo_width.setToolTip("Base pen width (modulated by Wacom stylus pressure)")
        self.combo_width.setFixedWidth(64)
        self.combo_width.currentIndexChanged.connect(
            lambda _i: self.set_base_width(float(self.combo_width.currentData() or 3.5))
        )
        lay.addWidget(self.combo_width)

        self.btn_undo = QtWidgets.QPushButton("↩ Undo")
        self.btn_undo.setToolTip("Undo last stroke")
        self.btn_undo.clicked.connect(self.undo_stroke)
        lay.addWidget(self.btn_undo)

        self.btn_clear = QtWidgets.QPushButton("🗑 Clear")
        self.btn_clear.setToolTip("Clear all annotations")
        self.btn_clear.clicked.connect(self.clear_annotations)
        lay.addWidget(self.btn_clear)

        self.btn_save = QtWidgets.QPushButton("📷 Save")
        self.btn_save.setToolTip("Save 3D view + annotations as PNG image")
        self.btn_save.clicked.connect(self.save_annotated_png)
        lay.addWidget(self.btn_save)

        self.btn_done = QtWidgets.QPushButton("✕")
        self.btn_done.setFixedWidth(26)
        self.btn_done.setToolTip("Exit Annotate mode (your drawings stay visible until cleared)")
        self.btn_done.clicked.connect(lambda: self.set_drawing_enabled(False))
        lay.addWidget(self.btn_done)

        bar.adjustSize()
        return bar

    def _reposition_toolbar(self):
        if not self.toolbar:
            return
        self.toolbar.adjustSize()
        vw = max(1, self._viewer.width())
        bw = self.toolbar.width()
        x = max(6, (vw - bw) // 2)
        self.toolbar.move(x, 8)
        if self.toolbar.isVisible():
            self.toolbar.raise_()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_drawing_enabled(self) -> bool:
        return self._drawing_enabled

    def set_drawing_enabled(self, enabled: bool):
        enabled = bool(enabled)
        if self._drawing_enabled == enabled:
            return
        self._drawing_enabled = enabled
        self._active_stroke = None
        self._tablet_down = False

        # Hide before flipping WA_TransparentForMouseEvents so Qt6/X11 cleanly
        # updates input pass-through and never leaves the overlay swallowing mouse events.
        self.releaseMouse()
        self.hide()
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, not enabled)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TabletTracking, enabled)
        if enabled:
            self.setGeometry(self._viewer.rect())
            self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
            self.show()
            self.raise_()
            self.toolbar.show()
            self._reposition_toolbar()
        else:
            self.unsetCursor()
            self.toolbar.hide()
            if self._strokes:
                self.show()
                self.raise_()
        self.drawing_mode_changed.emit(enabled)

    def set_tool(self, tool: str):
        if tool in ("pen", "highlighter", "eraser"):
            self._tool = tool
            if tool == "pen":
                self.btn_pen.setChecked(True)
            elif tool == "highlighter":
                self.btn_highlighter.setChecked(True)
            elif tool == "eraser":
                self.btn_eraser.setChecked(True)

    def set_color(self, hex_color: str):
        self._color = QtGui.QColor(hex_color)
        if self._tool == "eraser":
            self.set_tool("pen")

    def set_base_width(self, width: float):
        self._base_width = max(1.0, min(24.0, float(width)))

    def stroke_count(self) -> int:
        return len(self._strokes)

    def undo_stroke(self):
        if self._strokes:
            self._strokes.pop()
            self.update()
            if not self._strokes and not self._drawing_enabled:
                self.hide()

    def clear_annotations(self):
        self._strokes.clear()
        self._active_stroke = None
        self.update()
        if not self._drawing_enabled:
            self.hide()

    def render_composite_pixmap(self) -> QtGui.QPixmap:
        """Render the 3D viewer framebuffer with annotations composited on top."""
        if hasattr(self._viewer, "grabFramebuffer"):
            try:
                img = self._viewer.grabFramebuffer()
                if not img.isNull():
                    pix = QtGui.QPixmap.fromImage(img)
                else:
                    pix = self._viewer.grab()
            except Exception:
                pix = self._viewer.grab()
        else:
            pix = self._viewer.grab()

        if pix.isNull():
            pix = QtGui.QPixmap(max(1, self.width()), max(1, self.height()))
            pix.fill(QtCore.Qt.GlobalColor.transparent)

        if self._strokes and self.width() > 0 and self.height() > 0:
            buf = QtGui.QImage(self.size(), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
            buf.fill(QtCore.Qt.GlobalColor.transparent)
            bp = QtGui.QPainter(buf)
            bp.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            self._paint_strokes(bp)
            bp.end()

            painter = QtGui.QPainter(pix)
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(pix.rect(), buf)
            painter.end()
        return pix

    def save_annotated_png(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self._viewer,
            "Save Annotated View",
            "agymol_annotated.png",
            "PNG Image (*.png)",
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        pix = self.render_composite_pixmap()
        pix.save(path, "PNG")

    # ------------------------------------------------------------------
    # Event Filter (Resize sync + XWayland tablet routing fallback)
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        if obj is self._viewer:
            etype = event.type()
            if etype == QtCore.QEvent.Type.Resize:
                self.setGeometry(self._viewer.rect())
                self._reposition_toolbar()
            elif self._drawing_enabled and etype in (
                QtCore.QEvent.Type.TabletPress,
                QtCore.QEvent.Type.TabletMove,
                QtCore.QEvent.Type.TabletRelease,
            ):
                # Never steal stylus taps aimed at the floating mini-toolbar
                if self.toolbar.isVisible() and self.toolbar.geometry().contains(event.position().toPoint()):
                    return False
                self._handle_tablet_event(event)
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------
    # Stroke Lifecycle
    # ------------------------------------------------------------------
    def _begin_stroke(self, pos: QtCore.QPointF, pressure: float = 0.6, force_eraser: bool = False):
        tool = "eraser" if force_eraser else self._tool
        stroke = AnnotationStroke(
            tool=tool,
            color=QtGui.QColor(self._color),
            base_width=self._base_width,
            points=[(QtCore.QPointF(pos), max(0.05, min(1.0, float(pressure))))],
        )
        self._active_stroke = stroke
        self._strokes.append(stroke)
        self.update()

    def _extend_stroke(self, pos: QtCore.QPointF, pressure: float = 0.6):
        if self._active_stroke is None:
            return
        pts = self._active_stroke.points
        if pts:
            prev = pts[-1][0]
            if (pos.x() - prev.x()) ** 2 + (pos.y() - prev.y()) ** 2 < 0.75:
                return
        pts.append((QtCore.QPointF(pos), max(0.05, min(1.0, float(pressure)))))
        self.update()

    def _end_stroke(self):
        self._active_stroke = None
        self.update()

    # ------------------------------------------------------------------
    # Wacom Tablet / Stylus Events (Qt6 QTabletEvent — X11, XWayland & Wayland)
    # ------------------------------------------------------------------
    def _is_stylus_eraser_event(self, event) -> bool:
        if isinstance(event, QtGui.QTabletEvent):
            if event.pointerType() == QtGui.QPointingDevice.PointerType.Eraser:
                return True
        btns = event.buttons() | event.button()
        return bool(
            btns & (QtCore.Qt.MouseButton.RightButton | QtCore.Qt.MouseButton.MiddleButton)
        )

    def _handle_tablet_event(self, event: QtGui.QTabletEvent):
        etype = event.type()
        pos = event.position()
        # Let stylus taps on the floating toolbar click buttons normally
        if self.toolbar.isVisible() and self.toolbar.geometry().contains(pos.toPoint()):
            event.ignore()
            return

        raw_pressure = float(event.pressure())
        is_eraser = self._is_stylus_eraser_event(event)
        has_contact = raw_pressure > 0.0 or bool(
            event.buttons() & (
                QtCore.Qt.MouseButton.LeftButton
                | QtCore.Qt.MouseButton.RightButton
                | QtCore.Qt.MouseButton.MiddleButton
            )
        )
        pressure = raw_pressure if raw_pressure > 0.0 else 0.6

        if etype == QtCore.QEvent.Type.TabletPress:
            self._tablet_down = True
            self._begin_stroke(pos, pressure=pressure, force_eraser=is_eraser)
            event.accept()
        elif etype == QtCore.QEvent.Type.TabletMove:
            if self._tablet_down or has_contact:
                if self._active_stroke is None:
                    self._tablet_down = True
                    self._begin_stroke(pos, pressure=pressure, force_eraser=is_eraser)
                else:
                    self._extend_stroke(pos, pressure=pressure)
            elif self._active_stroke is not None:
                self._tablet_down = False
                self._end_stroke()
            event.accept()
        elif etype == QtCore.QEvent.Type.TabletRelease:
            self._tablet_down = False
            self._end_stroke()
            event.accept()
        else:
            event.ignore()

    def tabletEvent(self, event: QtGui.QTabletEvent):
        if not self._drawing_enabled:
            event.ignore()
            return
        self._handle_tablet_event(event)

    # ------------------------------------------------------------------
    # Mouse & System-Synthesized Stylus Fallback (XWayland / libinput)
    # ------------------------------------------------------------------
    def _is_qt_synthesized_duplicate(self, event: QtGui.QMouseEvent) -> bool:
        return (
            self._tablet_down
            and event.source() == QtCore.Qt.MouseEventSource.MouseEventSynthesizedByQt
        )

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if not self._drawing_enabled or self._is_qt_synthesized_duplicate(event):
            event.ignore()
            return
        if self.toolbar.isVisible() and self.toolbar.geometry().contains(event.position().toPoint()):
            event.ignore()
            return
        is_eraser = self._is_stylus_eraser_event(event)
        if event.button() == QtCore.Qt.MouseButton.LeftButton or is_eraser:
            self._begin_stroke(event.position(), pressure=0.6, force_eraser=is_eraser)
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        if not self._drawing_enabled or self._is_qt_synthesized_duplicate(event):
            event.ignore()
            return
        is_eraser = self._is_stylus_eraser_event(event)
        if (event.buttons() & QtCore.Qt.MouseButton.LeftButton) or is_eraser:
            if self._active_stroke is None:
                self._begin_stroke(event.position(), pressure=0.6, force_eraser=is_eraser)
            else:
                self._extend_stroke(event.position(), pressure=0.6)
            event.accept()
        else:
            event.ignore()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        if not self._drawing_enabled or self._is_qt_synthesized_duplicate(event):
            event.ignore()
            return
        if event.button() in (
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.MiddleButton,
        ):
            self._tablet_down = False
            self._end_stroke()
            event.accept()
        else:
            event.ignore()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def _paint_strokes(self, painter: QtGui.QPainter):
        if not self._strokes:
            return
        for stroke in self._strokes:
            pts = stroke.points
            if not pts:
                continue

            if stroke.tool == "eraser":
                painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Clear)
                col = QtGui.QColor(0, 0, 0, 255)
                width_mult = 4.0
            elif stroke.tool == "highlighter":
                painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
                col = QtGui.QColor(stroke.color)
                col.setAlpha(95)
                width_mult = 3.5
            else:
                painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
                col = QtGui.QColor(stroke.color)
                col.setAlpha(245)
                width_mult = 1.0

            if len(pts) == 1:
                p0, pr0 = pts[0]
                w = max(1.0, stroke.base_width * width_mult * (0.35 + 1.15 * pr0))
                pen = QtGui.QPen(col, w, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawPoint(p0)
                continue

            for idx in range(1, len(pts)):
                p0, pr0 = pts[idx - 1]
                p1, pr1 = pts[idx]
                pr = 0.5 * (pr0 + pr1)
                w = max(1.0, stroke.base_width * width_mult * (0.35 + 1.15 * pr))
                pen = QtGui.QPen(
                    col, w,
                    QtCore.Qt.PenStyle.SolidLine,
                    QtCore.Qt.PenCapStyle.RoundCap,
                    QtCore.Qt.PenJoinStyle.RoundJoin,
                )
                painter.setPen(pen)
                painter.drawLine(p0, p1)

        painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)

    def paintEvent(self, _event: QtGui.QPaintEvent):
        if not self._strokes:
            return
        # Render into an offscreen ARGB image first so CompositionMode_Clear (eraser)
        # only erases annotations and never punches holes in the underlying 3D OpenGL canvas.
        buf = QtGui.QImage(self.size(), QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        buf.fill(QtCore.Qt.GlobalColor.transparent)
        bp = QtGui.QPainter(buf)
        bp.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        self._paint_strokes(bp)
        bp.end()

        painter = QtGui.QPainter(self)
        painter.drawImage(0, 0, buf)
        painter.end()


def get_or_create_overlay(window: QtWidgets.QWidget) -> AnnotationOverlay:
    """Return the AnnotationOverlay attached to *window*, creating one lazily if needed."""
    existing = getattr(window, "annotation_overlay", None)
    if isinstance(existing, AnnotationOverlay):
        return existing
    target = window.centralWidget() if isinstance(window, QtWidgets.QMainWindow) and window.centralWidget() is not None else window
    overlay = AnnotationOverlay(target)
    setattr(window, "annotation_overlay", overlay)
    return overlay


class GlobalAnnotationShortcutFilter(QtCore.QObject):
    """App-wide F8 shortcut that toggles AnnotationOverlay on whichever agymol window is focused."""

    def eventFilter(self, obj, event):
        if (
            event.type() == QtCore.QEvent.Type.KeyPress
            and event.key() == QtCore.Qt.Key.Key_F8
            and event.modifiers() == QtCore.Qt.KeyboardModifier.NoModifier
        ):
            win = obj.window() if isinstance(obj, QtWidgets.QWidget) else QtWidgets.QApplication.activeWindow()
            if isinstance(win, QtWidgets.QWidget):
                overlay = get_or_create_overlay(win)
                overlay.set_drawing_enabled(not overlay.is_drawing_enabled())
                return True
        return super().eventFilter(obj, event)


def install_global_annotation_shortcut(app: Optional[QtWidgets.QApplication] = None) -> Optional[GlobalAnnotationShortcutFilter]:
    """Install the app-wide F8 annotation toggle once per QApplication."""
    app = app or QtWidgets.QApplication.instance()
    if app is None:
        return None
    existing = getattr(app, "_agymol_annotation_filter", None)
    if isinstance(existing, GlobalAnnotationShortcutFilter):
        return existing
    flt = GlobalAnnotationShortcutFilter(app)
    app.installEventFilter(flt)
    setattr(app, "_agymol_annotation_filter", flt)
    return flt

