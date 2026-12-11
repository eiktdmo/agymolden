"""Interactive non-modal window for plotting QM scan / optimization / trajectory PES curves."""

from typing import List, Optional

import numpy as np
from PyQt6 import QtCore, QtWidgets

_EV_TO_KCAL = 23.06054783061903
_EV_TO_KJ = 96.48533212331002
_EV_TO_HARTREE = 1.0 / 27.211386245988


def _compute_bond(c: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(c[i] - c[j]))


def _compute_angle(c: np.ndarray, i: int, j: int, k: int) -> float:
    v1 = c[i] - c[j]
    v2 = c[k] - c[j]
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def _compute_dihedral(c: np.ndarray, i: int, j: int, k: int, l_idx: int) -> float:
    b0 = -1.0 * (c[j] - c[i])
    b1 = c[k] - c[j]
    b2 = c[l_idx] - c[k]
    n1 = np.linalg.norm(b1)
    if n1 < 1e-12:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


class TrajectoryPESDialog(QtWidgets.QDialog):
    """Non-modal PES / Energy Profile window synced with MainWindow's trajectory player."""

    step_selected = QtCore.pyqtSignal(int)

    def __init__(
        self,
        parent=None,
        energies_ev: Optional[List[float]] = None,
        active_step: int = 0,
        coords_list: Optional[List[np.ndarray]] = None,
        selected_atoms: Optional[List[int]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Scan / Trajectory Energy Profile (PES)")
        self.setModal(False)
        self.resize(720, 470)
        self._energies_ev: List[float] = list(energies_ev or [])
        self._coords_list: List[np.ndarray] = [
            np.asarray(c, dtype=float) for c in (coords_list or [])
        ]
        self._active_step: int = int(active_step)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        ctrl = QtWidgets.QHBoxLayout()
        ctrl.addWidget(QtWidgets.QLabel("Y-Axis:"))
        self.combo_unit = QtWidgets.QComboBox()
        self.combo_unit.addItems(["ΔE (kcal/mol)", "ΔE (kJ/mol)", "ΔE (eV)", "Absolute (Hartree)"])
        self.combo_unit.currentIndexChanged.connect(self._replot)
        ctrl.addWidget(self.combo_unit)

        ctrl.addWidget(QtWidgets.QLabel("X-Axis:"))
        self.combo_xaxis = QtWidgets.QComboBox()
        self.combo_xaxis.addItems(["Step / Frame", "Bond (Å)", "Angle (°)", "Dihedral (°)"])
        self.combo_xaxis.currentIndexChanged.connect(self._on_xaxis_changed)
        ctrl.addWidget(self.combo_xaxis)

        ctrl.addWidget(QtWidgets.QLabel("Atoms (1-based):"))
        self.edit_atoms = QtWidgets.QLineEdit()
        self.edit_atoms.setPlaceholderText("e.g. 1 2 or 1 2 3 or 1 2 3 4")
        self.edit_atoms.setFixedWidth(130)
        self.edit_atoms.returnPressed.connect(self._replot)
        ctrl.addWidget(self.edit_atoms)

        self.btn_apply_x = QtWidgets.QPushButton("Apply")
        self.btn_apply_x.clicked.connect(self._replot)
        ctrl.addWidget(self.btn_apply_x)

        self.btn_use_3d_sel = QtWidgets.QPushButton("Use 3D Selection")
        self.btn_use_3d_sel.setToolTip(
            "Populate atom indices from the currently selected atoms in the 3D viewport"
        )
        self.btn_use_3d_sel.clicked.connect(self._on_use_3d_selection)
        ctrl.addWidget(self.btn_use_3d_sel)

        self.chk_final_only = QtWidgets.QCheckBox("Final scan points only")
        self.chk_final_only.setToolTip(
            "Show only the final converged geometry/energy at each scan step"
        )
        self.chk_final_only.toggled.connect(self._replot)
        ctrl.addWidget(self.chk_final_only)

        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        self.lbl_info = QtWidgets.QLabel("Click any point to jump to that frame in 3D")
        layout.addWidget(self.lbl_info)

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(6.4, 3.6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

        if selected_atoms:
            self.edit_atoms.setText(" ".join(str(a + 1) for a in selected_atoms[:4]))
            if len(selected_atoms) == 2:
                self.combo_xaxis.setCurrentIndex(1)
            elif len(selected_atoms) == 3:
                self.combo_xaxis.setCurrentIndex(2)
            elif len(selected_atoms) >= 4:
                self.combo_xaxis.setCurrentIndex(3)

        self._on_xaxis_changed()
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._replot()

    def _on_use_3d_selection(self):
        parent = self.parent()
        viewer = getattr(parent, "viewer", None) if parent is not None else None
        sel = list(getattr(viewer, "multi_selected", []) or [])
        if (
            not sel
            and viewer is not None
            and getattr(viewer, "selected_atom_idx", None) is not None
        ):
            sel = [viewer.selected_atom_idx]
        if len(sel) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "3D Selection",
                "Select 2 (Bond), 3 (Angle), or 4 (Dihedral) atoms in the 3D viewport first.",
            )
            return
        self.edit_atoms.setText(" ".join(str(a + 1) for a in sel[:4]))
        if len(sel) == 2:
            self.combo_xaxis.setCurrentIndex(1)
        elif len(sel) == 3:
            self.combo_xaxis.setCurrentIndex(2)
        else:
            self.combo_xaxis.setCurrentIndex(3)
        self._replot()

    def _on_xaxis_changed(self):
        is_step = self.combo_xaxis.currentIndex() == 0
        self.edit_atoms.setEnabled(not is_step)
        self.btn_apply_x.setEnabled(not is_step)
        self._replot()

    def set_data(
        self,
        energies_ev: List[float],
        active_step: int = 0,
        coords_list: Optional[List[np.ndarray]] = None,
    ):
        self._energies_ev = list(energies_ev or [])
        if coords_list is not None:
            self._coords_list = [np.asarray(c, dtype=float) for c in coords_list]
        self._active_step = int(active_step)
        self._replot()

    def set_active_step(self, step: int):
        self._active_step = int(step)
        self._replot()

    def _converted_energies(self) -> tuple[list[float], str]:
        if not self._energies_ev:
            return [], "Energy"
        unit = self.combo_unit.currentText()
        e0 = min(self._energies_ev)
        if "kcal/mol" in unit:
            return [(e - e0) * _EV_TO_KCAL for e in self._energies_ev], "ΔE (kcal/mol)"
        if "kJ/mol" in unit:
            return [(e - e0) * _EV_TO_KJ for e in self._energies_ev], "ΔE (kJ/mol)"
        if "eV" in unit:
            return [e - e0 for e in self._energies_ev], "ΔE (eV)"
        return [e * _EV_TO_HARTREE for e in self._energies_ev], "Energy (Hartree)"

    def _compute_x_values(self, n_pts: int) -> tuple[list[float], str]:
        mode = self.combo_xaxis.currentIndex()
        if mode == 0 or not self._coords_list or len(self._coords_list) < n_pts:
            return list(range(n_pts)), "Scan / Trajectory Step (0-indexed)"

        raw = self.edit_atoms.text().replace(",", " ").replace("-", " ").split()
        try:
            idxs = [int(x) - 1 for x in raw]
        except ValueError:
            return list(range(n_pts)), "Scan / Trajectory Step (invalid atom indices)"

        n_atoms = len(self._coords_list[0])
        if any(i < 0 or i >= n_atoms for i in idxs):
            return list(range(n_pts)), "Scan / Trajectory Step (atom index out of range)"

        if mode == 1 and len(idxs) >= 2:
            xs = [_compute_bond(self._coords_list[k], idxs[0], idxs[1]) for k in range(n_pts)]
            return xs, f"Bond {idxs[0] + 1}-{idxs[1] + 1} (Å)"
        if mode == 2 and len(idxs) >= 3:
            xs = [
                _compute_angle(self._coords_list[k], idxs[0], idxs[1], idxs[2])
                for k in range(n_pts)
            ]
            return xs, f"Angle {idxs[0] + 1}-{idxs[1] + 1}-{idxs[2] + 1} (°)"
        if mode == 3 and len(idxs) >= 4:
            xs = [
                _compute_dihedral(self._coords_list[k], idxs[0], idxs[1], idxs[2], idxs[3])
                for k in range(n_pts)
            ]
            xs = list(np.degrees(np.unwrap(np.radians(xs))))
            return xs, f"Dihedral {idxs[0] + 1}-{idxs[1] + 1}-{idxs[2] + 1}-{idxs[3] + 1} (°)"

        return list(range(n_pts)), "Scan / Trajectory Step (enter 2, 3, or 4 atom indices)"

    def _replot(self):
        self.ax.clear()
        if not self._energies_ev:
            self.ax.text(0.5, 0.5, "No trajectory energies loaded", ha="center", va="center")
            self.canvas.draw_idle()
            return
        vals, ylabel = self._converted_energies()
        xs, xlabel = self._compute_x_values(len(vals))

        # Optionally filter to only the final converged frame of each scan step
        frame_indices = list(range(len(vals)))
        if self.chk_final_only.isChecked() and self.combo_xaxis.currentIndex() != 0 and len(xs) > 1:
            tol = 0.02 if self.combo_xaxis.currentIndex() == 1 else 0.5
            filtered_idx = []
            for k in range(len(xs) - 1):
                if abs(xs[k + 1] - xs[k]) > tol:
                    filtered_idx.append(k)
            filtered_idx.append(len(xs) - 1)
            frame_indices = filtered_idx
            xs = [xs[k] for k in frame_indices]
            vals = [vals[k] for k in frame_indices]

        self._last_xs = xs
        self._last_frame_indices = frame_indices

        self.ax.plot(xs, vals, "-o", color="#38bdf8", markersize=5, linewidth=1.8)
        if 0 <= self._active_step < len(self._energies_ev):
            all_xs, _ = self._compute_x_values(len(self._energies_ev))
            all_vals, _ = self._converted_energies()
            x_cur = all_xs[self._active_step]
            y_cur = all_vals[self._active_step]
            self.ax.axvline(x_cur, color="#f59e0b", linestyle="--", linewidth=1.2)
            self.ax.plot(
                [x_cur],
                [y_cur],
                "o",
                color="#f59e0b",
                markersize=8,
                zorder=5,
            )
            self.lbl_info.setText(
                f"Step {self._active_step + 1}/{len(self._energies_ev)}  |  X = {x_cur:.3f}  |  {y_cur:.4f} {ylabel}"
            )
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        self.ax.grid(True, alpha=0.25)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _on_click(self, event):
        if event.inaxes != self.ax or event.xdata is None or not self._energies_ev:
            return
        xs = getattr(self, "_last_xs", list(range(len(self._energies_ev))))
        frame_indices = getattr(self, "_last_frame_indices", list(range(len(self._energies_ev))))
        pos = int(np.argmin([abs(x - event.xdata) for x in xs]))
        idx = frame_indices[pos]
        self.set_active_step(idx)
        self.step_selected.emit(idx)
