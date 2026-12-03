"""
Interactive Hückel Molecular Orbital (HMO) Theory Teaching Studio.

Pure-NumPy solver & interactive visualizer for conjugated pi-systems with
heteroatoms (alpha_X = alpha + h_X * beta, beta_CX = k_CX * beta):
- Presets: Ethylene, Allyl, Butadiene, Benzene, Naphthalene, Pyridine, Pyrrole, Furan, Acrolein, Formaldehyde
- Editable heteroatom h_X and bond k_ij parameters (Streitwieser defaults)
- Exact eigenvalues E_i = alpha + x_i * beta, electron filling, HOMO-LUMO gap, E_pi, and Delocalization Energy (DE)
- Interactive 2D LCAO pi-orbital lobe diagram (+ / - phases scaled by |c_{i,mu}|)
- Pi-electron densities (q_mu), pi-bond orders (p_mu_nu), free valence (F_mu), and secular matrix H
- Non-modal window with F8 Wacom annotation support.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets


# Preset conjugated pi-systems:
#   name -> (atoms: [(label, elem, h_X, n_pi_e, x, y)], bonds: [(i, j, k_ij)], n_double_bonds_ref)
HUCKEL_PRESETS: Dict[str, Tuple[List[Tuple[str, str, float, int, float, float]], List[Tuple[int, int, float]], int]] = {
    "Ethylene (C2H4)": (
        [("C1", "C", 0.0, 1, -0.7, 0.0), ("C2", "C", 0.0, 1, 0.7, 0.0)],
        [(0, 1, 1.0)],
        1,
    ),
    "Allyl (C3H5)": (
        [("C1", "C", 0.0, 1, -1.2, 0.35), ("C2", "C", 0.0, 1, 0.0, -0.35), ("C3", "C", 0.0, 1, 1.2, 0.35)],
        [(0, 1, 1.0), (1, 2, 1.0)],
        1,
    ),
    "1,3-Butadiene (C4H6)": (
        [
            ("C1", "C", 0.0, 1, -1.8, 0.4),
            ("C2", "C", 0.0, 1, -0.6, -0.4),
            ("C3", "C", 0.0, 1, 0.6, 0.4),
            ("C4", "C", 0.0, 1, 1.8, -0.4),
        ],
        [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)],
        2,
    ),
    "Benzene (C6H6)": (
        [
            (f"C{i+1}", "C", 0.0, 1, 1.2 * math.cos(math.pi / 2 + i * math.pi / 3), -1.2 * math.sin(math.pi / 2 + i * math.pi / 3))
            for i in range(6)
        ],
        [(i, (i + 1) % 6, 1.0) for i in range(6)],
        3,
    ),
    "Pyridine (C5H5N)": (
        [
            ("N1", "N", 0.5, 1, 0.0, -1.2),
            ("C2", "C", 0.0, 1, 1.04, -0.6),
            ("C3", "C", 0.0, 1, 1.04, 0.6),
            ("C4", "C", 0.0, 1, 0.0, 1.2),
            ("C5", "C", 0.0, 1, -1.04, 0.6),
            ("C6", "C", 0.0, 1, -1.04, -0.6),
        ],
        [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 0, 0.8)],
        3,
    ),
    "Pyrrole (C4H5N)": (
        [
            ("N1 (2e)", "N", 1.5, 2, 0.0, 1.15),
            ("C2", "C", 0.0, 1, 1.09, 0.35),
            ("C3", "C", 0.0, 1, 0.68, -0.93),
            ("C4", "C", 0.0, 1, -0.68, -0.93),
            ("C5", "C", 0.0, 1, -1.09, 0.35),
        ],
        [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 0.8)],
        2,
    ),
    "Furan (C4H4O)": (
        [
            ("O1 (2e)", "O", 2.0, 2, 0.0, 1.15),
            ("C2", "C", 0.0, 1, 1.09, 0.35),
            ("C3", "C", 0.0, 1, 0.68, -0.93),
            ("C4", "C", 0.0, 1, -0.68, -0.93),
            ("C5", "C", 0.0, 1, -1.09, 0.35),
        ],
        [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 0.8)],
        2,
    ),
    "Formaldehyde (H2CO)": (
        [("C1", "C", 0.0, 1, -0.65, 0.0), ("O2", "O", 1.0, 1, 0.65, 0.0)],
        [(0, 1, 1.0)],
        1,
    ),
    "Acrolein (C3H4O)": (
        [
            ("C1", "C", 0.0, 1, -1.8, 0.35),
            ("C2", "C", 0.0, 1, -0.6, -0.35),
            ("C3", "C", 0.0, 1, 0.6, 0.35),
            ("O4", "O", 1.0, 1, 1.8, -0.35),
        ],
        [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)],
        2,
    ),
}


def solve_huckel(
    h_params: List[float],
    bonds: List[Tuple[int, int, float]],
    n_electrons: int,
) -> Dict[str, object]:
    """Solve the Hückel secular equations H c = E c in units of (E - alpha) / beta."""
    n = len(h_params)
    H = np.zeros((n, n), dtype=float)
    for i, h in enumerate(h_params):
        H[i, i] = float(h)
    for i, j, k in bonds:
        if 0 <= i < n and 0 <= j < n and i != j:
            H[i, j] = float(k)
            H[j, i] = float(k)

    # Note: beta < 0, so largest x_i = (E_i - alpha)/beta corresponds to lowest energy!
    evals_desc, evecs = np.linalg.eigh(H)
    order = np.argsort(evals_desc)[::-1]
    x_vals = evals_desc[order]  # bonding (x > 0) first, antibonding (x < 0) last
    coeffs = evecs[:, order]    # coeffs[mu, mo_idx]

    # Aufbau electron filling (2 electrons per MO)
    occs = []
    rem = int(n_electrons)
    for _ in range(n):
        occ = min(2, max(0, rem))
        occs.append(occ)
        rem -= occ

    e_pi_beta = float(sum(occ * x for occ, x in zip(occs, x_vals)))

    homo_idx = max((m for m, occ in enumerate(occs) if occ > 0), default=None)
    lumo_idx = (homo_idx + 1) if (homo_idx is not None and homo_idx + 1 < n) else None
    gap_beta = float(x_vals[homo_idx] - x_vals[lumo_idx]) if (homo_idx is not None and lumo_idx is not None) else 0.0

    # Pi-electron density q_mu and pi-bond order p_mu_nu
    q = np.zeros(n, dtype=float)
    for mu in range(n):
        q[mu] = sum(occs[m] * (coeffs[mu, m] ** 2) for m in range(n))

    bond_orders: Dict[Tuple[int, int], float] = {}
    free_valence = np.zeros(n, dtype=float)
    sqrt3 = math.sqrt(3.0)
    for i, j, _k in bonds:
        p_ij = sum(occs[m] * coeffs[i, m] * coeffs[j, m] for m in range(n))
        bond_orders[(i, j)] = float(p_ij)
        free_valence[i] += p_ij
        free_valence[j] += p_ij
    for mu in range(n):
        free_valence[mu] = max(0.0, sqrt3 - free_valence[mu])

    return {
        "H": H,
        "x": x_vals,
        "coeffs": coeffs,
        "occs": occs,
        "e_pi_beta": e_pi_beta,
        "homo_idx": homo_idx,
        "lumo_idx": lumo_idx,
        "gap_beta": gap_beta,
        "q": q,
        "bond_orders": bond_orders,
        "free_valence": free_valence,
    }


class HuckelOrbitalCanvas(QtWidgets.QWidget):
    """2D LCAO pi-orbital lobe & pi-bond-order visualizer."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(300, 240)
        self._atoms: List[Tuple[str, str, float, int, float, float]] = []
        self._bonds: List[Tuple[int, int, float]] = []
        self._coeffs: Optional[np.ndarray] = None
        self._q: Optional[np.ndarray] = None
        self._bond_orders: Dict[Tuple[int, int], float] = {}
        self._mo_idx: int = 0
        self._x_val: float = 0.0

    def set_state(self, atoms, bonds, result: Dict[str, object], mo_idx: int):
        self._atoms = atoms
        self._bonds = bonds
        self._coeffs = result["coeffs"]
        self._q = result["q"]
        self._bond_orders = result["bond_orders"]
        self._mo_idx = max(0, min(len(atoms) - 1, mo_idx))
        self._x_val = float(result["x"][self._mo_idx]) if len(atoms) else 0.0
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor("#0f172a"))

        if not self._atoms or self._coeffs is None:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, "Select a Hückel system")
            return

        xs = [a[4] for a in self._atoms]
        ys = [a[5] for a in self._atoms]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(1.5, max(max(xs) - min(xs), max(ys) - min(ys)))
        scale = min(rect.width() - 90, rect.height() - 90) / span

        def _pt(x: float, y: float) -> QtCore.QPointF:
            return QtCore.QPointF(
                rect.center().x() + (x - cx) * scale,
                rect.center().y() + (y - cy) * scale,
            )

        # Draw bonds + pi-bond orders
        painter.setFont(QtGui.QFont("Monospace", 8))
        for i, j, _k in self._bonds:
            p1 = _pt(self._atoms[i][4], self._atoms[i][5])
            p2 = _pt(self._atoms[j][4], self._atoms[j][5])
            painter.setPen(QtGui.QPen(QtGui.QColor("#64748b"), 2.2))
            painter.drawLine(p1, p2)
            p_bo = self._bond_orders.get((i, j), 0.0)
            mid = QtCore.QPointF(0.5 * (p1.x() + p2.x()), 0.5 * (p1.y() + p2.y()))
            bo_rect = QtCore.QRectF(mid.x() - 25, mid.y() - 10, 50, 20)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(15, 23, 42, 215))
            painter.drawRoundedRect(bo_rect, 4, 4)
            painter.setPen(QtGui.QColor("#cbd5e1"))
            painter.drawText(bo_rect, QtCore.Qt.AlignmentFlag.AlignCenter, f"p={p_bo:.2f}")

        # Draw LCAO pi-orbital circles (+ = blue, - = red) scaled by |c_{i,mu}|
        max_r = max(18.0, min(40.0, scale * 0.36))
        for mu, (label, _el, _h, _ne, x, y) in enumerate(self._atoms):
            p = _pt(x, y)
            c_val = float(self._coeffs[mu, self._mo_idx])
            r = max(5.0, abs(c_val) * max_r)
            col = QtGui.QColor(59, 130, 246, 155) if c_val >= 0 else QtGui.QColor(239, 68, 68, 155)
            border = QtGui.QColor("#93c5fd") if c_val >= 0 else QtGui.QColor("#fca5a5")
            painter.setPen(QtGui.QPen(border, 1.8))
            painter.setBrush(col)
            painter.drawEllipse(p, r, r)

            q_val = float(self._q[mu]) if self._q is not None else 1.0
            # High-contrast dark pill badge so text is always crisp over lobes/bonds
            badge = QtCore.QRectF(p.x() - 48, p.y() - 19, 96, 36)
            painter.setPen(QtGui.QPen(QtGui.QColor(148, 163, 184, 120), 1.0))
            painter.setBrush(QtGui.QColor(15, 23, 42, 225))
            painter.drawRoundedRect(badge, 6, 6)

            painter.setPen(QtGui.QColor("#f8fafc"))
            painter.setFont(QtGui.QFont("Sans", 10, QtGui.QFont.Weight.Bold))
            painter.drawText(QtCore.QRectF(p.x() - 46, p.y() - 18, 92, 17), QtCore.Qt.AlignmentFlag.AlignCenter, label)
            painter.setFont(QtGui.QFont("Monospace", 9))
            painter.setPen(QtGui.QColor("#38bdf8"))
            painter.drawText(
                QtCore.QRectF(p.x() - 46, p.y() - 1, 92, 17),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                f"c={c_val:+.2f} q={q_val:.2f}",
            )

        # Header summary
        painter.setPen(QtGui.QColor("#38bdf8"))
        painter.setFont(QtGui.QFont("Sans", 10, QtGui.QFont.Weight.Bold))
        sign = "+" if self._x_val >= 0 else "−"
        painter.drawText(
            QtCore.QRectF(10, 8, rect.width() - 20, 22),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            f"MO ψ{self._mo_idx + 1}:  E = α {sign} {abs(self._x_val):.4f} β",
        )


class HuckelTeachingDialog(QtWidgets.QDialog):
    """Non-modal Hückel MO Theory (HMO) Teaching Studio with Heteroatoms."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Hückel Molecular Orbital (HMO) Teaching Studio")
        self.setModal(False)
        self.resize(920, 620)

        self._atoms: List[Tuple[str, str, float, int, float, float]] = []
        self._bonds: List[Tuple[int, int, float]] = []
        self._n_double_ref: int = 1
        self._last_result: Optional[Dict[str, object]] = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Top Bar: Preset + Electron count + Summary
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("<b>Conjugated System:</b>"))
        self.combo_preset = QtWidgets.QComboBox()
        for name in HUCKEL_PRESETS:
            self.combo_preset.addItem(name, name)
        self.combo_preset.currentTextChanged.connect(self._load_preset)
        top.addWidget(self.combo_preset)

        self.btn_load_mol = QtWidgets.QPushButton("📥 From 2D/3D Molecule")
        self.btn_load_mol.setToolTip("Import the conjugated pi-system from the current molecule in agymol (2D Sketcher or 3D Viewport)")
        self.btn_load_mol.clicked.connect(self.load_from_main_window)
        top.addWidget(self.btn_load_mol)

        top.addWidget(QtWidgets.QLabel("π Electrons:"))
        self.spin_nelec = QtWidgets.QSpinBox()
        self.spin_nelec.setRange(0, 40)
        self.spin_nelec.valueChanged.connect(self._solve_and_refresh)
        top.addWidget(self.spin_nelec)

        self.lbl_summary = QtWidgets.QLabel("")
        self.lbl_summary.setStyleSheet("color: #38bdf8; font-weight: bold;")
        top.addWidget(self.lbl_summary, stretch=1)

        lbl_tip = QtWidgets.QLabel("F8 Annotate · Esc Close")
        lbl_tip.setStyleSheet("color: #94a3b8; font-size: 11px;")
        top.addWidget(lbl_tip)
        layout.addLayout(top)

        # Main Splitter: Left (MO Energy Table + Heteroatom h_X/k_ij Table), Right (2D LCAO Diagram)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)

        left_w = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)

        left_lay.addWidget(QtWidgets.QLabel("<b>Hückel MO Levels (Click row to view LCAO lobes):</b>"))
        self.table_mos = QtWidgets.QTableWidget()
        self.table_mos.setColumnCount(4)
        self.table_mos.setHorizontalHeaderLabels(["MO", "E = α + x·β", "Occ.", "Character"])
        self.table_mos.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table_mos.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_mos.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table_mos.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_mos.verticalHeader().setVisible(False)
        self.table_mos.itemSelectionChanged.connect(self._on_mo_selected)
        left_lay.addWidget(self.table_mos, stretch=1)

        left_lay.addWidget(QtWidgets.QLabel("<b>Heteroatom Parameters (α_X = α + h_X·β):</b>"))
        self.table_atoms = QtWidgets.QTableWidget()
        self.table_atoms.setColumnCount(4)
        self.table_atoms.setHorizontalHeaderLabels(["Atom", "h_X", "q_μ (π-density)", "Free Val. F_μ"])
        self.table_atoms.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table_atoms.verticalHeader().setVisible(False)
        self.table_atoms.itemChanged.connect(self._on_h_param_edited)
        left_lay.addWidget(self.table_atoms, stretch=1)

        splitter.addWidget(left_w)

        self.canvas = HuckelOrbitalCanvas(self)
        splitter.addWidget(self.canvas)
        splitter.setSizes([430, 470])
        layout.addWidget(splitter, stretch=1)

        self._load_preset("Benzene (C6H6)")

    def _load_preset(self, name: str):
        if name not in HUCKEL_PRESETS:
            return
        atoms, bonds, n_ref = HUCKEL_PRESETS[name]
        self._atoms = list(atoms)
        self._bonds = list(bonds)
        self._n_double_ref = n_ref
        n_elec = sum(a[3] for a in self._atoms)
        self.spin_nelec.blockSignals(True)
        self.spin_nelec.setValue(n_elec)
        self.spin_nelec.blockSignals(False)

        self.table_atoms.blockSignals(True)
        self.table_atoms.setRowCount(len(self._atoms))
        for r, (lbl, _el, h_val, _ne, _x, _y) in enumerate(self._atoms):
            it_lbl = QtWidgets.QTableWidgetItem(lbl)
            it_lbl.setFlags(it_lbl.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            it_h = QtWidgets.QTableWidgetItem(f"{h_val:.2f}")
            it_q = QtWidgets.QTableWidgetItem("1.00")
            it_q.setFlags(it_q.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            it_f = QtWidgets.QTableWidgetItem("0.00")
            it_f.setFlags(it_f.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table_atoms.setItem(r, 0, it_lbl)
            self.table_atoms.setItem(r, 1, it_h)
            self.table_atoms.setItem(r, 2, it_q)
            self.table_atoms.setItem(r, 3, it_f)
        self.table_atoms.blockSignals(False)

        self._solve_and_refresh()

    def load_from_main_window(self):
        """Extract conjugated heavy-atom pi-system from the parent MainWindow's current molecule."""
        mw = self.parent()
        zatoms = getattr(mw, "zatoms", None)
        coords = getattr(mw, "coords", None)
        if not zatoms or coords is None or len(coords) == 0:
            QtWidgets.QMessageBox.information(self, "Hückel MO", "No molecule is currently loaded in agymol.")
            return

        # Keep non-hydrogen heavy atoms (C, N, O, S, B, P, etc.)
        heavy_indices = [i for i, a in enumerate(zatoms) if getattr(a, "symbol", "H") != "H"]
        if len(heavy_indices) < 2:
            QtWidgets.QMessageBox.information(self, "Hückel MO", "At least 2 heavy (non-H) atoms are required.")
            return

        idx_map = {orig_i: new_i for new_i, orig_i in enumerate(heavy_indices)}
        # Build bonds by covalent distance (< 1.90 Å)
        bonds: List[Tuple[int, int, float]] = []
        deg = [0] * len(heavy_indices)
        for a_i in range(len(heavy_indices)):
            for b_i in range(a_i + 1, len(heavy_indices)):
                d = float(np.linalg.norm(coords[heavy_indices[a_i]] - coords[heavy_indices[b_i]]))
                if 0.8 < d < 1.90:
                    el_a = getattr(zatoms[heavy_indices[a_i]], "symbol", "C")
                    el_b = getattr(zatoms[heavy_indices[b_i]], "symbol", "C")
                    k_ij = 0.8 if (el_a != "C" or el_b != "C") else 1.0
                    bonds.append((a_i, b_i, k_ij))
                    deg[a_i] += 1
                    deg[b_i] += 1

        # Streitwieser heteroatom defaults (h_X, default_n_pi_e)
        het_defaults = {"C": (0.0, 1), "N": (0.5, 1), "O": (1.0, 1), "S": (1.0, 2), "B": (-0.5, 0), "F": (3.0, 2), "Cl": (2.0, 2)}
        atoms: List[Tuple[str, str, float, int, float, float]] = []
        for new_i, orig_i in enumerate(heavy_indices):
            el = getattr(zatoms[orig_i], "symbol", "C")
            h_val, ne = het_defaults.get(el, (0.0, 1))
            if el == "N" and deg[new_i] >= 3:
                h_val, ne = 1.5, 2  # pyrrole-like N
            x, y = float(coords[orig_i][0]), float(coords[orig_i][1])
            atoms.append((f"{el}{new_i + 1}", el, h_val, ne, x, y))

        self._atoms = atoms
        self._bonds = bonds
        self._n_double_ref = max(1, len(atoms) // 2)
        n_elec = sum(a[3] for a in self._atoms)
        self.spin_nelec.blockSignals(True)
        self.spin_nelec.setValue(n_elec)
        self.spin_nelec.blockSignals(False)

        self.table_atoms.blockSignals(True)
        self.table_atoms.setRowCount(len(self._atoms))
        for r, (lbl, _el, h_val, _ne, _x, _y) in enumerate(self._atoms):
            it_lbl = QtWidgets.QTableWidgetItem(lbl)
            it_lbl.setFlags(it_lbl.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            it_h = QtWidgets.QTableWidgetItem(f"{h_val:.2f}")
            it_q = QtWidgets.QTableWidgetItem("1.00")
            it_q.setFlags(it_q.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            it_f = QtWidgets.QTableWidgetItem("0.00")
            it_f.setFlags(it_f.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table_atoms.setItem(r, 0, it_lbl)
            self.table_atoms.setItem(r, 1, it_h)
            self.table_atoms.setItem(r, 2, it_q)
            self.table_atoms.setItem(r, 3, it_f)
        self.table_atoms.blockSignals(False)
        self._solve_and_refresh()

    def _on_h_param_edited(self, item: QtWidgets.QTableWidgetItem):
        if item.column() != 1:
            return
        r = item.row()
        try:
            new_h = float(item.text())
        except ValueError:
            return
        lbl, el, _old_h, ne, x, y = self._atoms[r]
        self._atoms[r] = (lbl, el, new_h, ne, x, y)
        self._solve_and_refresh()

    def _solve_and_refresh(self):
        if not self._atoms:
            return
        h_params = [a[2] for a in self._atoms]
        res = solve_huckel(h_params, self._bonds, self.spin_nelec.value())
        self._last_result = res

        x_vals = res["x"]
        occs = res["occs"]
        n_alpha_ref = sum(a[2] * a[3] for a in self._atoms)
        de_beta = res["e_pi_beta"] - (2.0 * self._n_double_ref + n_alpha_ref)
        gap_beta = res["gap_beta"]
        self.lbl_summary.setText(
            f"E_π = {self.spin_nelec.value()}α + {res['e_pi_beta']:.3f}β  |  "
            f"DE ≈ {de_beta:.3f}β  |  ΔE_gap = {gap_beta:.3f}|β|"
        )

        self.table_mos.blockSignals(True)
        self.table_mos.setRowCount(len(x_vals))
        homo_row = 0
        for m, (xv, occ) in enumerate(zip(x_vals, occs)):
            if occ > 0:
                homo_row = m
            sign = "+" if xv >= 0 else "−"
            kind = "Bonding" if xv > 1e-4 else ("Non-bonding" if abs(xv) <= 1e-4 else "Antibonding")
            self.table_mos.setItem(m, 0, QtWidgets.QTableWidgetItem(f"ψ{m + 1}"))
            self.table_mos.setItem(m, 1, QtWidgets.QTableWidgetItem(f"α {sign} {abs(xv):.4f}β"))
            self.table_mos.setItem(m, 2, QtWidgets.QTableWidgetItem("↑↓" if occ == 2 else ("↑" if occ == 1 else "—")))
            self.table_mos.setItem(m, 3, QtWidgets.QTableWidgetItem(kind))
        self.table_mos.blockSignals(False)

        self.table_atoms.blockSignals(True)
        for mu in range(len(self._atoms)):
            self.table_atoms.item(mu, 2).setText(f"{res['q'][mu]:.3f}")
            self.table_atoms.item(mu, 3).setText(f"{res['free_valence'][mu]:.3f}")
        self.table_atoms.blockSignals(False)

        self.table_mos.selectRow(homo_row)
        self.canvas.set_state(self._atoms, self._bonds, res, homo_row)

    def _on_mo_selected(self):
        row = self.table_mos.currentRow()
        if row >= 0 and self._last_result is not None:
            self.canvas.set_state(self._atoms, self._bonds, self._last_result, row)
