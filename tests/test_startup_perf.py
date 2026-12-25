"""Regression tests for Option 2A startup optimizations in AgyMolden."""

from __future__ import annotations

import sys

from PyQt6 import QtCore


def test_check_dependencies_does_not_import_scipy() -> None:
    import agymolden

    before = "scipy" in sys.modules
    agymolden._check_dependencies()
    after = "scipy" in sys.modules
    if not before:
        assert not after, "_check_dependencies() must use find_spec, not import scipy"


def test_annotation_overlay_filter_fast_returns_on_non_key_events(qapp) -> None:
    from agymolden.annotation_overlay import GlobalAnnotationShortcutFilter

    flt = GlobalAnnotationShortcutFilter()
    ev = QtCore.QEvent(QtCore.QEvent.Type.LayoutRequest)
    assert flt.eventFilter(qapp, ev) is False


def test_set_color_theme_avoids_duplicate_window_stylesheet(qapp) -> None:
    from agymolden.main_window import MainWindow

    win = MainWindow()
    try:
        win.set_color_theme("white")
        assert qapp.styleSheet() != ""
        assert win.styleSheet() == ""
        win.set_color_theme("dark")
        assert qapp.styleSheet() != ""
        assert win.styleSheet() == ""
    finally:
        win.close()


def test_try_reuse_running_instance_sends_open_and_focus() -> None:
    import types
    from pathlib import Path
    from unittest.mock import patch

    import agymolden

    with patch("agymolden.companion._send_local_ipc", return_value=True) as mock_send:
        ns_file = types.SimpleNamespace(file="/tmp/mol.xyz")
        assert agymolden._try_reuse_running_instance(ns_file) is True
        mock_send.assert_called_once_with(
            "agymolden_companion_ipc",
            {"action": "open", "file": str(Path("/tmp/mol.xyz").resolve())},
        )

    with patch("agymolden.companion._send_local_ipc", return_value=True) as mock_send:
        ns_empty = types.SimpleNamespace(file=None)
        assert agymolden._try_reuse_running_instance(ns_empty) is True
        mock_send.assert_called_once_with("agymolden_companion_ipc", {"action": "focus"})
