"""Regression test for Orbital Snapshot Gallery launcher (QtCore NameError fix)."""

import sys

import numpy as np
from PyQt6 import QtCore, QtWidgets

from agymolden.controllers.orbital_controller import OrbitalController
from agymolden.volumetric import MoldenFileData, MoldenMO


def test_open_orbital_snapshot_gallery_no_qtcore_nameerror(tmp_path):
    """Ensure OrbitalController.open_orbital_snapshot_gallery opens non-modally without NameError."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

    mw = QtWidgets.QMainWindow()
    molden_path = tmp_path / "dummy.molden"
    molden_path.write_text("[Molden Format]\n", encoding="utf-8")

    orbitals = [
        MoldenMO(sym="1a", energy=-0.5, spin="Alpha", occupancy=2.0, coefficients={1: 1.0}),
        MoldenMO(sym="2a", energy=0.2, spin="Alpha", occupancy=0.0, coefficients={1: 0.5}),
    ]
    mw._active_molden_path = str(molden_path)
    mw._active_molden_data = MoldenFileData(
        title="Dummy",
        symbols=["H"],
        coords=np.zeros((1, 3), dtype=np.float64),
        orbitals=orbitals,
    )

    ctrl = OrbitalController(mw)
    ctrl.open_orbital_snapshot_gallery()

    dlg = getattr(mw, "_orbital_gallery_dlg", None)
    assert dlg is not None
    assert dlg.windowModality() == QtCore.Qt.WindowModality.NonModal
    dlg.close()
    mw.close()
