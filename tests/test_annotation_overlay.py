"""Tests for the transparent Wacom/stylus AnnotationOverlay on top of MoleculeViewer."""

import os
from PyQt6 import QtCore, QtGui, QtWidgets
import pytest

from agymolden.annotation_overlay import AnnotationOverlay


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_annotation_overlay_passthrough_when_disabled(qapp):
    """When Annotate mode is off, overlay must be hidden and transparent to mouse events."""
    host = QtWidgets.QWidget()
    host.resize(600, 400)
    overlay = AnnotationOverlay(host)
    try:
        assert not overlay.is_drawing_enabled()
        assert overlay.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert not overlay.isVisible()
        assert not overlay.toolbar.isVisible()
    finally:
        host.close()


def test_annotation_overlay_mouse_drawing_undo_and_clear(qapp):
    """Real Qt mouse events draw strokes, undo removes them, and clear empties the canvas."""
    host = QtWidgets.QWidget()
    host.resize(600, 400)
    overlay = AnnotationOverlay(host)
    host.show()
    qapp.processEvents()

    try:
        overlay.set_drawing_enabled(True)
        qapp.processEvents()
        assert overlay.is_drawing_enabled()
        assert not overlay.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert overlay.isVisible()
        assert overlay.toolbar.isVisible()

        p1 = QtCore.QPointF(50.0, 60.0)
        p2 = QtCore.QPointF(120.0, 140.0)
        ev_press = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            p1, p1,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        ev_move = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove,
            p2, p2,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        ev_rel = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease,
            p2, p2,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(overlay, ev_press)
        QtWidgets.QApplication.sendEvent(overlay, ev_move)
        QtWidgets.QApplication.sendEvent(overlay, ev_rel)

        assert overlay.stroke_count() == 1
        assert len(overlay._strokes[0].points) == 2

        # Turning off Annotate mode keeps drawings visible but restores 3D mouse pass-through
        overlay.set_drawing_enabled(False)
        assert overlay.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert overlay.isVisible()
        assert not overlay.toolbar.isVisible()

        # Composite PNG rendering succeeds and produces a valid non-null pixmap
        pix = overlay.render_composite_pixmap()
        assert not pix.isNull()
        assert pix.width() > 0 and pix.height() > 0

        # Undo and clear
        overlay.undo_stroke()
        assert overlay.stroke_count() == 0
        assert not overlay.isVisible()

        overlay.set_drawing_enabled(True)
        overlay._begin_stroke(QtCore.QPointF(10, 10), pressure=0.8)
        overlay._end_stroke()
        assert overlay.stroke_count() == 1
        overlay.clear_annotations()
        assert overlay.stroke_count() == 0
    finally:
        host.close()


def test_annotation_overlay_wacom_tablet_pressure_and_eraser(qapp):
    """QTabletEvent must record stylus pressure and auto-switch to eraser on Eraser pointerType."""
    host = QtWidgets.QWidget()
    host.resize(600, 400)
    overlay = AnnotationOverlay(host)
    host.show()
    overlay.set_drawing_enabled(True)
    qapp.processEvents()

    try:
        pen_dev = QtGui.QPointingDevice(
            "WacomPen", 1,
            QtGui.QInputDevice.DeviceType.Stylus,
            QtGui.QPointingDevice.PointerType.Pen,
            QtGui.QInputDevice.Capability.Position | QtGui.QInputDevice.Capability.Pressure,
            1, 0,
        )
        eraser_dev = QtGui.QPointingDevice(
            "WacomEraser", 2,
            QtGui.QInputDevice.DeviceType.Stylus,
            QtGui.QPointingDevice.PointerType.Eraser,
            QtGui.QInputDevice.Capability.Position | QtGui.QInputDevice.Capability.Pressure,
            1, 0,
        )

        # Pen stroke with pressure 0.85
        t_press = QtGui.QTabletEvent(
            QtCore.QEvent.Type.TabletPress, pen_dev,
            QtCore.QPointF(80.0, 90.0), QtCore.QPointF(80.0, 90.0),
            0.85, 0.0, 0.0, 0.0, 0.0, 0.0,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
        )
        t_rel = QtGui.QTabletEvent(
            QtCore.QEvent.Type.TabletRelease, pen_dev,
            QtCore.QPointF(80.0, 90.0), QtCore.QPointF(80.0, 90.0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        )
        QtWidgets.QApplication.sendEvent(overlay, t_press)
        QtWidgets.QApplication.sendEvent(overlay, t_rel)

        assert overlay.stroke_count() == 1
        assert overlay._strokes[0].tool == "pen"
        assert abs(overlay._strokes[0].points[0][1] - 0.85) < 1e-3

        # Flipped Wacom stylus (Eraser tip) auto-creates an eraser stroke
        e_press = QtGui.QTabletEvent(
            QtCore.QEvent.Type.TabletPress, eraser_dev,
            QtCore.QPointF(80.0, 90.0), QtCore.QPointF(80.0, 90.0),
            0.70, 0.0, 0.0, 0.0, 0.0, 0.0,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton,
        )
        e_rel = QtGui.QTabletEvent(
            QtCore.QEvent.Type.TabletRelease, eraser_dev,
            QtCore.QPointF(80.0, 90.0), QtCore.QPointF(80.0, 90.0),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton,
        )
        QtWidgets.QApplication.sendEvent(overlay, e_press)
        QtWidgets.QApplication.sendEvent(overlay, e_rel)

        assert overlay.stroke_count() == 2
        assert overlay._strokes[1].tool == "eraser"

        # XWayland quirk: TabletMove with pressure > 0 arriving on parent viewer without TabletPress
        m_move = QtGui.QTabletEvent(
            QtCore.QEvent.Type.TabletMove, pen_dev,
            QtCore.QPointF(150.0, 120.0), QtCore.QPointF(150.0, 120.0),
            0.55, 0.0, 0.0, 0.0, 0.0, 0.0,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton,
        )
        m_move2 = QtGui.QTabletEvent(
            QtCore.QEvent.Type.TabletMove, pen_dev,
            QtCore.QPointF(180.0, 140.0), QtCore.QPointF(180.0, 140.0),
            0.65, 0.0, 0.0, 0.0, 0.0, 0.0,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton,
        )
        QtWidgets.QApplication.sendEvent(host, m_move)
        QtWidgets.QApplication.sendEvent(host, m_move2)
        assert overlay.stroke_count() == 3
        assert len(overlay._strokes[2].points) == 2
    finally:
        host.close()


def test_mainwindow_annotate_button_sync(qapp):
    """MainWindow's Annotate button must toggle the overlay and stay synced with the floating Done button."""
    from agymolden.main_window import MainWindow

    win = MainWindow()
    win.viewer.initializeGL = lambda: None
    win.viewer.paintGL = lambda: None
    win.viewer.resizeGL = lambda *a: None
    try:
        assert hasattr(win, "annotation_overlay")
        assert hasattr(win, "btn_annotate_overlay")
        assert not win.btn_annotate_overlay.isChecked()
        assert not win.annotation_overlay.is_drawing_enabled()

        win.btn_annotate_overlay.setChecked(True)
        assert win.annotation_overlay.is_drawing_enabled()

        # Clicking Done on the floating mini-bar unchecks the ribbon button
        win.annotation_overlay.btn_done.click()
        assert not win.annotation_overlay.is_drawing_enabled()
        assert not win.btn_annotate_overlay.isChecked()
    finally:
        win.close()


def test_global_f8_shortcut_works_on_detached_dialog(qapp):
    """Pressing F8 in any detached window/dialog (e.g. Output Viewer) must toggle an overlay on it."""
    from agymolden.annotation_overlay import install_global_annotation_shortcut

    install_global_annotation_shortcut(qapp)
    dlg = QtWidgets.QDialog()
    dlg.resize(500, 400)
    child_text = QtWidgets.QPlainTextEdit(dlg)
    dlg.show()
    qapp.processEvents()
    try:
        ev_f8 = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_F8,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(child_text, ev_f8)
        overlay = getattr(dlg, "annotation_overlay", None)
        assert isinstance(overlay, AnnotationOverlay)
        assert overlay.is_drawing_enabled()
        assert overlay.isVisible()

        # Pressing F8 again turns it off
        ev_f8_off = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            QtCore.Qt.Key.Key_F8,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(child_text, ev_f8_off)
        assert not overlay.is_drawing_enabled()
    finally:
        dlg.close()


def test_detached_dock_closes_on_esc_and_ctrl_w(qapp):
    """Detached WorkspaceDockWidget must close on Esc and Ctrl+W, without affecting docked state."""
    from agymolden.dock_panels import WorkspaceDockWidget

    mw = QtWidgets.QMainWindow()
    dock = WorkspaceDockWidget("Test Dock", mw)
    dock.setWidget(QtWidgets.QLabel("content"))
    mw.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
    mw.show()
    dock.show()
    qapp.processEvents()

    try:
        # While docked, Esc does not close it
        dock._on_escape_detached()
        assert dock.isVisible()

        # When floating, Esc closes it
        dock.setFloating(True)
        qapp.processEvents()
        dock._on_escape_detached()
        assert not dock.isVisible()

        # When floating again, Ctrl+W closes it
        dock.show()
        dock.setFloating(True)
        qapp.processEvents()
        dock._on_ctrlw_detached()
        assert not dock.isVisible()
    finally:
        mw.close()
