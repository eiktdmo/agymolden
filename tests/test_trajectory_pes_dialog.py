"""Regression test for the non-modal Trajectory / Scan PES Energy Profile window."""

import numpy as np
from PyQt6 import QtWidgets


def test_trajectory_pes_dialog_opens_and_syncs(qapp):
    from agymolden.dialog_trajectory_pes import TrajectoryPESDialog

    coords = [
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    ]
    dlg = TrajectoryPESDialog(
        None,
        energies_ev=[-100.0, -99.95, -100.02],
        active_step=1,
        coords_list=coords,
        selected_atoms=[0, 1, 2],
    )
    dlg.show()
    QtWidgets.QApplication.processEvents()

    assert dlg.isVisible()
    assert dlg.combo_xaxis.currentIndex() == 2  # Auto-selected Angle (°)
    assert "Angle 1-2-3 (°)" in dlg.ax.get_xlabel()
    assert "X = 180.000" in dlg.lbl_info.text()

    dlg.combo_unit.setCurrentIndex(3)  # Absolute (Hartree)
    QtWidgets.QApplication.processEvents()
    assert "Hartree" in dlg.lbl_info.text()

    dlg.set_active_step(2)
    assert "Step 3/3" in dlg.lbl_info.text()
    dlg.close()
