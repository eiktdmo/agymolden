"""Regression test ensuring QMCalculationDialog has a single Run Calculation button."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6 import QtWidgets

from agymolden.dialog_qm_input import QMCalculationDialog


def test_single_run_calculation_button_and_no_redundant_run_orca():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    parent = QtWidgets.QMainWindow()
    parent._on_quick_run_orca = lambda: None
    dlg = QMCalculationDialog(parent, ["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]))

    buttons = [b.text() for b in dlg.findChildren(QtWidgets.QPushButton)]
    assert any("Run Calculation" in t for t in buttons)
    assert not any("Run ORCA" in t for t in buttons)
    app.processEvents()
