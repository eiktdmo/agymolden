"""Point-group symmetry analyzer and symmetrization dialog (F7)."""
from __future__ import annotations

import numpy as np
from PyQt6 import QtWidgets

from .symmetry_tools import detect_point_group, symmetrize_inversion


class SymmetryDialog(QtWidgets.QDialog):
    def __init__(self, symbols: list[str], coords: np.ndarray, parent=None, viewer=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Point-Group Symmetry Analyzer")
        self._symbols = list(symbols)
        self._coords = np.asarray(coords, dtype=float)
        self.viewer = viewer if viewer is not None else getattr(parent, "viewer", None)
        self.symmetrized_coords: np.ndarray | None = None
        self._sym_res = None

        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Tolerance (A):"))
        self.spin_tol = QtWidgets.QDoubleSpinBox()
        self.spin_tol.setRange(0.01, 1.0)
        self.spin_tol.setSingleStep(0.05)
        self.spin_tol.setValue(0.20)
        row.addWidget(self.spin_tol)
        btn_detect = QtWidgets.QPushButton("Detect")
        btn_detect.clicked.connect(self._on_detect)
        row.addWidget(btn_detect)
        lay.addLayout(row)

        self.lbl_group = QtWidgets.QLabel("Point Group: --")
        lay.addWidget(self.lbl_group)

        self.chk_3d_sym = QtWidgets.QCheckBox(
            "Show 3D Symmetry Elements (C_n axes, σ planes, i)"
        )
        self.chk_3d_sym.setChecked(
            bool(getattr(self.viewer, "show_symmetry_elements", False))
            if self.viewer is not None
            else False
        )
        self.chk_3d_sym.toggled.connect(self._on_toggle_3d_sym)
        lay.addWidget(self.chk_3d_sym)

        btn_sym = QtWidgets.QPushButton("Symmetrize Inversion")
        btn_sym.clicked.connect(self._on_symmetrize)
        lay.addWidget(btn_sym)
        self._on_detect()

    def _on_detect(self) -> None:
        pg = detect_point_group(self._symbols, self._coords, tol=self.spin_tol.value())
        try:
            from .symmetry import find_symmetry_operations

            self._sym_res = find_symmetry_operations(
                self._symbols, self._coords, tolerance=float(self.spin_tol.value())
            )
            if self._sym_res is not None:
                pg = self._sym_res.symbol
        except Exception:
            self._sym_res = None
        self.lbl_group.setText(f"Point Group: {pg}")
        if self.chk_3d_sym.isChecked():
            self._on_toggle_3d_sym(True)

    def _on_toggle_3d_sym(self, checked: bool) -> None:
        if self.viewer is None or not hasattr(self.viewer, "set_symmetry_overlay"):
            return
        if not checked:
            self.viewer.set_symmetry_overlay(None, show=False)
            return
        try:
            from .symmetry import extract_symmetry_elements_3d

            overlay = extract_symmetry_elements_3d(
                self._symbols,
                self._coords,
                sym_res=self._sym_res,
                tolerance=float(self.spin_tol.value()),
            )
            self.viewer.set_symmetry_overlay(overlay, show=True)
        except Exception:
            pass

    def _on_symmetrize(self) -> None:
        self.symmetrized_coords = symmetrize_inversion(
            self._symbols, self._coords, tol=self.spin_tol.value()
        )
        self.accept()
