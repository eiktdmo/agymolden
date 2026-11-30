"""Regression tests for companion subprocess environment isolation."""

from agymolden.companion import _clean_subprocess_env


def test_clean_subprocess_env_strips_qt_and_hidpi_overrides(monkeypatch):
    """Ensure Qt, OpenGL, and HiDPI env vars do not leak into agemacs."""
    leaked_vars = {
        "QT_QPA_PLATFORM": "xcb",
        "PYOPENGL_PLATFORM": "glx",
        "QT_SCALE_FACTOR": "1.5",
        "QT_SCREEN_SCALE_FACTORS": "1.5;1.5",
        "QT_AUTO_SCREEN_SCALE_FACTOR": "1",
        "QT_ENABLE_HIGHDPI_SCALING": "1",
        "QT_SCALE_FACTOR_ROUNDING_POLICY": "PassThrough",
        "APPIMAGE": "/tmp/AgyMolden.AppImage",
        "_MEIPASS": "/tmp/_MEI123",
    }
    for key, val in leaked_vars.items():
        monkeypatch.setenv(key, val)

    cleaned = _clean_subprocess_env()
    for key in leaked_vars:
        assert key not in cleaned


def test_release_active_qt_grabs_closes_popups_and_releases_grabs(qapp, monkeypatch):
    """Ensure active popups and mouse/keyboard grabs are released before launching agemacs."""
    from PyQt6 import QtWidgets

    from agymolden.companion import _release_active_qt_grabs

    events = []

    class FakePopup:
        def close(self):
            events.append("popup_closed")

    class FakeGrabber:
        def releaseMouse(self):
            events.append("mouse_released")

        def releaseKeyboard(self):
            events.append("keyboard_released")

    popups = [FakePopup(), None]
    monkeypatch.setattr(qapp, "activePopupWidget", lambda: popups.pop(0) if popups else None)
    monkeypatch.setattr(QtWidgets.QWidget, "mouseGrabber", staticmethod(lambda: FakeGrabber()))
    monkeypatch.setattr(QtWidgets.QWidget, "keyboardGrabber", staticmethod(lambda: FakeGrabber()))

    _release_active_qt_grabs()
    assert events == ["popup_closed", "mouse_released", "keyboard_released"]


def test_linux_grab_guard_releases_grabs_and_drag_state_on_deactivate(qapp, monkeypatch):
    """_install_linux_grab_guard must release popups, grabs, and viewer drag flags on ApplicationDeactivate."""
    from PyQt6 import QtCore, QtWidgets

    from agymolden import _install_linux_grab_guard

    events = []

    class FakePopup:
        def close(self):
            events.append("popup_closed")

    class FakeGrabber:
        def releaseMouse(self):
            events.append("mouse_released")

        def releaseKeyboard(self):
            events.append("keyboard_released")

    class FakeViewer:
        atom_move_drag_active = True
        torsion_drag_active = True
        band_active = True
        right_dragged = True
        active_gizmo_axis = "X"

    class FakeTop:
        viewer = FakeViewer()

    popups = [FakePopup(), None]
    monkeypatch.setattr(qapp, "activePopupWidget", lambda: popups.pop(0) if popups else None)
    monkeypatch.setattr(QtWidgets.QWidget, "mouseGrabber", staticmethod(lambda: FakeGrabber()))
    monkeypatch.setattr(QtWidgets.QWidget, "keyboardGrabber", staticmethod(lambda: FakeGrabber()))
    monkeypatch.setattr(qapp, "topLevelWidgets", lambda: [FakeTop()])

    _install_linux_grab_guard(qapp, QtCore, QtWidgets)
    ev = QtCore.QEvent(QtCore.QEvent.Type.ApplicationDeactivate)
    QtWidgets.QApplication.sendEvent(qapp, ev)

    assert events == ["popup_closed", "mouse_released", "keyboard_released"]
    assert FakeTop.viewer.atom_move_drag_active is False
    assert FakeTop.viewer.torsion_drag_active is False
    assert FakeTop.viewer.band_active is False
    assert FakeTop.viewer.right_dragged is False
    assert FakeTop.viewer.active_gizmo_axis is None


