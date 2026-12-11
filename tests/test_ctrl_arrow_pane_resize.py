"""Regression tests for Agemacs-style Ctrl+Arrow pane width/height resizing in AgyMolden."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets

from agymolden.main_window import MainWindow


def test_ctrl_arrow_shortcuts_registered_and_resize_panes(monkeypatch):
    """Verify Ctrl+Left/Right/Up/Down QShortcuts resize main_splitter, zmat_splitter, and inner QSplitters."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    try:
        win.resize(1280, 800)

        # 1. Verify Window-wide QShortcuts exist for all 4 directions
        shortcuts = getattr(win, "_pane_resize_shortcuts", [])
        seqs = {sc.key().toString() for sc in shortcuts}
        assert {"Ctrl+Left", "Ctrl+Right", "Ctrl+Up", "Ctrl+Down"}.issubset(seqs)
        assert all(
            sc.context() == QtCore.Qt.ShortcutContext.ApplicationShortcut for sc in shortcuts
        )

        sc_map = {sc.key().toString(): sc for sc in shortcuts}

        # 2. Horizontal resizing via Ctrl+Right / Ctrl+Left QShortcuts
        win.main_splitter.setSizes([700, 560])
        app.processEvents()
        before_h = win.main_splitter.sizes()

        sc_map["Ctrl+Right"].activated.emit()
        after_right = win.main_splitter.sizes()
        assert after_right[0] > before_h[0]

        sc_map["Ctrl+Left"].activated.emit()
        after_left = win.main_splitter.sizes()
        assert after_left[0] < after_right[0] and after_left[1] > after_right[1]

        # 3. Vertical resizing of zmat_splitter via Ctrl+Up / Ctrl+Down QShortcuts
        win.tabs.setCurrentWidget(win.tab_zmat)
        win.zmat_splitter.setSizes([350, 350])
        app.processEvents()
        before_v = win.zmat_splitter.sizes()

        sc_map["Ctrl+Up"].activated.emit()
        after_up = win.zmat_splitter.sizes()
        assert after_up[0] < before_v[0] and after_up[1] > before_v[1]

        sc_map["Ctrl+Down"].activated.emit()
        after_down = win.zmat_splitter.sizes()
        assert after_down[0] > after_up[0]

        # 4. Inner QSplitter resizing (Agemacs-style) when a child widget inside it has focus
        inner_sp = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, win)
        left_pane = QtWidgets.QWidget()
        right_pane = QtWidgets.QWidget()
        inner_sp.addWidget(left_pane)
        inner_sp.addWidget(right_pane)
        inner_sp.resize(800, 400)
        inner_sp.setSizes([400, 400])
        monkeypatch.setattr(QtWidgets.QApplication, "focusWidget", staticmethod(lambda: left_pane))

        before_inner = inner_sp.sizes()
        assert win._resize_active_pane("right", step=50) is True
        after_inner = inner_sp.sizes()
        assert after_inner[0] > before_inner[0]
        assert abs(after_inner[0] - (before_inner[0] + 50)) <= 2
        assert after_inner[1] < before_inner[1]

        # 5. Equalize panes restores balanced sizes
        win.equalize_panes()
        eq_sizes = win.main_splitter.sizes()
        assert abs(eq_sizes[0] - eq_sizes[1]) <= 20
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
