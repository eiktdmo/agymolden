"""
Interactive Point Group Character Table Dialog for LCAO-MO and Vibrational Analysis.

Displays the full character table for the molecule's detected point group (or any
selected group), including:
- Symmetry classes with Unicode formatting (C₂, σᵥ, S₄, etc.)
- Linear & Rotation basis functions (x, y, z; Rₓ, Rᵧ, R_z) — p-orbitals & IR activity
- Quadratic basis functions (x², y², z², xy, xz, yz) — d-orbitals & Raman activity
- IR / Raman selection rule badges
- Non-modal window with F11 full-screen, Esc to close, and F8 Wacom annotation support.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets

from .symmetry import CHARACTER_TABLES

# Standard Cotton / Atkins / Miessler-Tarr basis functions per point group & irrep:
#   irrep -> (linear_and_rot, quadratic, ir_active, raman_active)
BASIS_FUNCTIONS: Dict[str, Dict[str, Tuple[str, str, bool, bool]]] = {
    "C1": {
        "A": ("x, y, z; Rₓ, Rᵧ, R_z", "x², y², z², xy, xz, yz", True, True),
    },
    "Cs": {
        "A'": ("x, y; R_z", "x², y², z², xy", True, True),
        'A"': ("z; Rₓ, Rᵧ", "yz, xz", True, True),
    },
    "Ci": {
        "Ag": ("Rₓ, Rᵧ, R_z", "x², y², z², xy, xz, yz", False, True),
        "Au": ("x, y, z", "—", True, False),
    },
    "C2": {
        "A": ("z; R_z", "x², y², z², xy", True, True),
        "B": ("x, y; Rₓ, Rᵧ", "yz, xz", True, True),
    },
    "C2v": {
        "A1": ("z", "x², y², z²", True, True),
        "A2": ("R_z", "xy", False, True),
        "B1": ("x; Rᵧ", "xz", True, True),
        "B2": ("y; Rₓ", "yz", True, True),
    },
    "C2h": {
        "Ag": ("R_z", "x², y², z², xy", False, True),
        "Bg": ("Rₓ, Rᵧ", "xz, yz", False, True),
        "Au": ("z", "—", True, False),
        "Bu": ("x, y", "—", True, False),
    },
    "C3v": {
        "A1": ("z", "x²+y², z²", True, True),
        "A2": ("R_z", "—", False, False),
        "E": ("(x, y); (Rₓ, Rᵧ)", "(x²−y², xy), (xz, yz)", True, True),
    },
    "C4v": {
        "A1": ("z", "x²+y², z²", True, True),
        "A2": ("R_z", "—", False, False),
        "B1": ("—", "x²−y²", False, True),
        "B2": ("—", "xy", False, True),
        "E": ("(x, y); (Rₓ, Rᵧ)", "(xz, yz)", True, True),
    },
    "D2": {
        "A": ("—", "x², y², z²", False, True),
        "B1": ("z; R_z", "xy", True, True),
        "B2": ("y; Rᵧ", "xz", True, True),
        "B3": ("x; Rₓ", "yz", True, True),
    },
    "D2h": {
        "Ag": ("—", "x², y², z²", False, True),
        "B1g": ("R_z", "xy", False, True),
        "B2g": ("Rᵧ", "xz", False, True),
        "B3g": ("Rₓ", "yz", False, True),
        "Au": ("—", "—", False, False),
        "B1u": ("z", "—", True, False),
        "B2u": ("y", "—", True, False),
        "B3u": ("x", "—", True, False),
    },
    "D2d": {
        "A1": ("—", "x²+y², z²", False, True),
        "A2": ("R_z", "—", False, False),
        "B1": ("—", "x²−y²", False, True),
        "B2": ("z", "xy", True, True),
        "E": ("(x, y); (Rₓ, Rᵧ)", "(xz, yz)", True, True),
    },
    "D3h": {
        "A1'": ("—", "x²+y², z²", False, True),
        "A2'": ("R_z", "—", False, False),
        "E'": ("(x, y)", "(x²−y², xy)", True, True),
        'A1"': ("—", "—", False, False),
        'A2"': ("z", "—", True, False),
        'E"': ("(Rₓ, Rᵧ)", "(xz, yz)", False, True),
    },
    "D3d": {
        "A1g": ("—", "x²+y², z²", False, True),
        "A2g": ("R_z", "—", False, False),
        "Eg": ("(Rₓ, Rᵧ)", "(x²−y², xy), (xz, yz)", False, True),
        "A1u": ("—", "—", False, False),
        "A2u": ("z", "—", True, False),
        "Eu": ("(x, y)", "—", True, False),
    },
    "D4h": {
        "A1g": ("—", "x²+y², z²", False, True),
        "A2g": ("R_z", "—", False, False),
        "B1g": ("—", "x²−y²", False, True),
        "B2g": ("—", "xy", False, True),
        "Eg": ("(Rₓ, Rᵧ)", "(xz, yz)", False, True),
        "A1u": ("—", "—", False, False),
        "A2u": ("z", "—", True, False),
        "B1u": ("—", "—", False, False),
        "B2u": ("—", "—", False, False),
        "Eu": ("(x, y)", "—", True, False),
    },
    "D6h": {
        "A1g": ("—", "x²+y², z²", False, True),
        "A2g": ("R_z", "—", False, False),
        "B1g": ("—", "—", False, False),
        "B2g": ("—", "—", False, False),
        "E1g": ("(Rₓ, Rᵧ)", "(xz, yz)", False, True),
        "E2g": ("—", "(x²−y², xy)", False, True),
        "A1u": ("—", "—", False, False),
        "A2u": ("z", "—", True, False),
        "B1u": ("—", "—", False, False),
        "B2u": ("—", "—", False, False),
        "E1u": ("(x, y)", "—", True, False),
        "E2u": ("—", "—", False, False),
    },
    "Td": {
        "A1": ("—", "x²+y²+z²", False, True),
        "A2": ("—", "—", False, False),
        "E": ("—", "(2z²−x²−y², x²−y²)", False, True),
        "T1": ("(Rₓ, Rᵧ, R_z)", "—", False, False),
        "T2": ("(x, y, z)", "(xy, xz, yz)", True, True),
    },
    "Oh": {
        "A1g": ("—", "x²+y²+z²", False, True),
        "A2g": ("—", "—", False, False),
        "Eg": ("—", "(2z²−x²−y², x²−y²)", False, True),
        "T1g": ("(Rₓ, Rᵧ, R_z)", "—", False, False),
        "T2g": ("—", "(xy, xz, yz)", False, True),
        "A1u": ("—", "—", False, False),
        "A2u": ("—", "—", False, False),
        "Eu": ("—", "—", False, False),
        "T1u": ("(x, y, z)", "—", True, False),
        "T2u": ("—", "—", False, False),
    },
}

# Extra table for D4h (square planar / porphyrin / XeF4) if not already in CHARACTER_TABLES
_EXTRA_TABLES: Dict[str, Dict] = {
    "D4h": {
        "classes": [
            ("E", 1),
            ("2C4", 2),
            ("C2", 1),
            ("2C2'", 2),
            ("2C2''", 2),
            ("i", 1),
            ("2S4", 2),
            ("sigma_h", 1),
            ("2sigma_v", 2),
            ("2sigma_d", 2),
        ],
        "irreps": {
            "A1g": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "A2g": [1, 1, 1, -1, -1, 1, 1, 1, -1, -1],
            "B1g": [1, -1, 1, 1, -1, 1, -1, 1, 1, -1],
            "B2g": [1, -1, 1, -1, 1, 1, -1, 1, -1, 1],
            "Eg": [2, 0, -2, 0, 0, 2, 0, -2, 0, 0],
            "A1u": [1, 1, 1, 1, 1, -1, -1, -1, -1, -1],
            "A2u": [1, 1, 1, -1, -1, -1, -1, -1, 1, 1],
            "B1u": [1, -1, 1, 1, -1, -1, 1, -1, -1, 1],
            "B2u": [1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
            "Eu": [2, 0, -2, 0, 0, -2, 0, 2, 0, 0],
        },
    },
}


def get_all_character_tables() -> Dict[str, Dict]:
    """Return combined dictionary of all supported point group character tables."""
    merged = dict(CHARACTER_TABLES)
    for pg, tbl in _EXTRA_TABLES.items():
        if pg not in merged:
            merged[pg] = tbl
    return merged


def _pretty_class_name(raw: str) -> str:
    return (
        raw.replace("sigma_h", "σₕ")
        .replace("sigma_v", "σᵥ")
        .replace("sigma_d", "σ_d")
        .replace("sigma", "σ")
    )


def _format_char(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}"


class CharacterTableDialog(QtWidgets.QDialog):
    """Non-modal Character Table reference dialog for LCAO-MO and vibrational analysis."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None, initial_group: str = "C2v"):
        super().__init__(parent)
        self.setWindowTitle("Point Group Character Table (LCAO & Vibrations)")
        self.setModal(False)
        self.setWindowFlags(self.windowFlags() | QtCore.Qt.WindowType.WindowStaysOnTopHint)
        self.resize(860, 440)

        self._tables = get_all_character_tables()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Header bar: Point Group selector + order h + tip
        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(8)

        lbl_pg = QtWidgets.QLabel("Point Group:")
        lbl_pg.setStyleSheet("font-weight: bold;")
        top_row.addWidget(lbl_pg)

        self.combo_group = QtWidgets.QComboBox()
        for pg in self._tables.keys():
            self.combo_group.addItem(pg, pg)
        self.combo_group.currentTextChanged.connect(self._populate_table)
        top_row.addWidget(self.combo_group)

        self.lbl_order = QtWidgets.QLabel("")
        self.lbl_order.setStyleSheet("font-weight: bold; color: #38bdf8;")
        top_row.addWidget(self.lbl_order)

        top_row.addStretch(1)

        self.btn_pin_top = QtWidgets.QPushButton("📌 On Top")
        self.btn_pin_top.setCheckable(True)
        self.btn_pin_top.setChecked(True)
        self.btn_pin_top.setToolTip(
            "Keep Character Table floating on top of Output Viewer and other panes"
        )
        self.btn_pin_top.toggled.connect(self._on_toggle_pin_top)
        top_row.addWidget(self.btn_pin_top)

        lbl_hint = QtWidgets.QLabel("F8 Annotate · F11 Fullscreen · Esc Close")
        lbl_hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        top_row.addWidget(lbl_hint)

        layout.addLayout(top_row)

        # Main Character Table
        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        layout.addWidget(self.table, stretch=1)

        # Bottom readout for selected irrep (LCAO orbitals + IR/Raman activity)
        self.lbl_readout = QtWidgets.QLabel(
            "Click any irrep row to inspect its p/d orbital basis functions, rotations, and IR/Raman activity."
        )
        self.lbl_readout.setWordWrap(True)
        self.lbl_readout.setStyleSheet("font-size: 12px; padding: 4px; color: #38bdf8;")
        layout.addWidget(self.lbl_readout)

        # Select initial group (fallback to C2v)
        self.set_point_group(initial_group)

    def _on_toggle_pin_top(self, checked: bool):
        was_visible = self.isVisible()
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, bool(checked))
        if was_visible:
            self.show()
            self.raise_()

    def set_point_group(self, group: str):
        """Select *group* in the dropdown (normalizing common variants)."""
        norm = (group or "").strip()
        if norm not in self._tables:
            # Try case-insensitive match
            for k in self._tables:
                if k.lower() == norm.lower():
                    norm = k
                    break
            else:
                norm = "C2v"
        idx = self.combo_group.findText(norm)
        if idx >= 0:
            self.combo_group.setCurrentIndex(idx)
        self._populate_table(norm)

    def _populate_table(self, group: str):
        tbl = self._tables.get(group)
        if not tbl:
            return

        classes: List[Tuple[str, int]] = tbl["classes"]
        irreps: Dict[str, List[float]] = tbl["irreps"]
        order_h = sum(mult for _name, mult in classes)
        self.lbl_order.setText(f"Order h = {order_h}  ({len(irreps)} irreps)")

        headers = (
            ["Irrep"]
            + [_pretty_class_name(cname) for cname, _mult in classes]
            + ["Linear & Rotations (p / R)", "Quadratic (d-orbitals)", "Activity"]
        )

        self.table.clear()
        self.table.setRowCount(len(irreps))
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)

        basis_map = BASIS_FUNCTIONS.get(group, {})

        for row_idx, (irrep, chars) in enumerate(irreps.items()):
            # Irrep name
            it_irrep = QtWidgets.QTableWidgetItem(irrep)
            font_b = it_irrep.font()
            font_b.setBold(True)
            it_irrep.setFont(font_b)
            it_irrep.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, 0, it_irrep)

            # Character values
            for c_idx, val in enumerate(chars):
                it = QtWidgets.QTableWidgetItem(_format_char(val))
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row_idx, 1 + c_idx, it)

            lin_rot, quad, ir_act, raman_act = basis_map.get(irrep, ("—", "—", False, False))
            col_lin = 1 + len(classes)
            col_quad = col_lin + 1
            col_act = col_lin + 2

            it_lin = QtWidgets.QTableWidgetItem(lin_rot)
            it_lin.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, col_lin, it_lin)

            it_quad = QtWidgets.QTableWidgetItem(quad)
            it_quad.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, col_quad, it_quad)

            if ir_act and raman_act:
                act_txt = "IR + Raman"
            elif ir_act:
                act_txt = "IR"
            elif raman_act:
                act_txt = "Raman"
            else:
                act_txt = "Silent"
            it_act = QtWidgets.QTableWidgetItem(act_txt)
            it_act.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row_idx, col_act, it_act)

        hdr = self.table.horizontalHeader()
        for c in range(len(headers)):
            hdr.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(len(headers) - 3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(len(headers) - 2, QtWidgets.QHeaderView.ResizeMode.Stretch)

        self.lbl_readout.setText(
            f"Showing {group} (h = {order_h}). Click any irrep row for LCAO orbital & vibrational activity summary."
        )

    def _on_row_selected(self):
        row = self.table.currentRow()
        if row < 0:
            return
        group = self.combo_group.currentText()
        irrep_item = self.table.item(row, 0)
        if not irrep_item:
            return
        irrep = irrep_item.text()
        lin_rot, quad, ir_act, raman_act = BASIS_FUNCTIONS.get(group, {}).get(
            irrep, ("—", "—", False, False)
        )
        act_parts = []
        if ir_act:
            act_parts.append("IR-active (dipole μ)")
        if raman_act:
            act_parts.append("Raman-active (polarizability α)")
        act_str = ", ".join(act_parts) if act_parts else "IR/Raman silent"
        self.lbl_readout.setText(
            f"{group} · {irrep}:  Linear/Rot = {lin_rot}  |  Quadratic (d) = {quad}  |  {act_str}"
        )
