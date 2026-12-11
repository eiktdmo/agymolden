"""
Interactive 1-Page Quantum Chemistry Calculation Summary Dialog.
Provides a clean, publication-ready summary of calculation results:
- Final Electronic Energy (Hartree, eV, kcal/mol)
- Zero-Point Energy, Enthalpy & Gibbs Free Energy (if freq job)
- Dipole Moment & Molecular Symmetry Point Group
- Frontier Orbitals: HOMO, LUMO, and Band Gap (Eg) with visual energy badge
- Quick Action buttons (View Orbitals, View IR Vibrations, View Full Log, Export Summary)
"""

import html
import os
from typing import Any, Dict, List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .qm_log_parser import QMLogParseResult


class QMSummaryCardDialog(QtWidgets.QDialog):
    """Publication-ready 1-page summary card for completed QM jobs."""

    def __init__(
        self,
        parent: QtWidgets.QWidget,
        parse_result: QMLogParseResult,
        file_path: str,
        point_group: str = "",
        companion_files: Optional[Dict[str, str]] = None,
    ):
        super().__init__(parent)
        self.parse_result = parse_result
        self.file_path = file_path
        self.point_group = point_group or getattr(parse_result, "point_group", "C1")
        self.companion_files = companion_files or {}

        filename = os.path.basename(file_path)
        self.setWindowTitle(f"Calculation Result Summary: {filename}")
        self.resize(680, 560)
        self._init_ui()

    def _init_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(12)

        filename = os.path.basename(self.file_path)
        program = self.parse_result.program_name or "Quantum Chemistry"
        n_atoms = len(self.parse_result.symbols)
        atom_counts: Dict[str, int] = {}
        for s in self.parse_result.symbols:
            atom_counts[s] = atom_counts.get(s, 0) + 1
        formula = (
            "".join(
                f"{s}{atom_counts[s] if atom_counts[s] > 1 else ''}"
                for s in sorted(atom_counts.keys())
            )
            or "—"
        )

        # 1. Header Banner
        header = QtWidgets.QFrame()
        header.setStyleSheet("background-color: #1e293b; border-radius: 6px; padding: 10px;")
        h_layout = QtWidgets.QHBoxLayout(header)
        h_layout.setContentsMargins(8, 4, 8, 4)

        icon_lbl = QtWidgets.QLabel("⚛️")
        icon_lbl.setStyleSheet("font-size: 28px;")
        h_layout.addWidget(icon_lbl)

        title_col = QtWidgets.QVBoxLayout()
        title_lbl = QtWidgets.QLabel(
            f"<span style='font-size: 16px; font-weight: bold; color: #f8fafc;'>{html.escape(filename)}</span>"
        )
        conv_html = (
            "<b style='color: #10b981;'>✔ Converged</b>"
            if self.parse_result.converged
            else "<b style='color: #f59e0b;'>⚠ Not Converged</b>"
        )
        sub_lbl = QtWidgets.QLabel(
            f"<span style='color: #94a3b8; font-size: 11px;'>"
            f"Formula: <b style='color: #e2e8f0;'>{html.escape(formula)}</b> ({n_atoms} atoms) &nbsp;|&nbsp; "
            f"Engine: <b>{html.escape(program)}</b> &nbsp;|&nbsp; Status: {conv_html}</span>"
        )
        title_col.addWidget(title_lbl)
        title_col.addWidget(sub_lbl)
        h_layout.addLayout(title_col, stretch=1)

        # Symmetry badge
        sym_box = QtWidgets.QLabel(
            f"Point Group<br><b style='font-size: 14px;'>{html.escape(self.point_group)}</b>"
        )
        sym_box.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        sym_box.setStyleSheet(
            "background-color: #334155; color: #38bdf8; border-radius: 4px; padding: 4px 10px;"
        )
        h_layout.addWidget(sym_box)

        layout.addWidget(header)

        # 2. Main Content Scroll Area
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        content_w = QtWidgets.QWidget()
        c_layout = QtWidgets.QVBoxLayout(content_w)
        c_layout.setSpacing(10)

        # Section A: Energy & Thermodynamics
        grp_energy = QtWidgets.QGroupBox("⚡ Energy, Optimization & Thermodynamics")
        form_e = QtWidgets.QFormLayout(grp_energy)
        form_e.setSpacing(6)

        final_e_ev = (
            self.parse_result.trajectory_energies[-1]
            if self.parse_result.trajectory_energies
            else None
        )
        if final_e_ev is not None:
            final_e_ha = final_e_ev / 27.211386245988
            e_kcal = final_e_ha * 627.509474
            lbl_e = QtWidgets.QLabel(
                f"<b>{final_e_ha:.8f} Hartree</b> &nbsp;&nbsp;"
                f"<span style='color: #64748b;'>({final_e_ev:.3f} eV &nbsp;|&nbsp; {e_kcal:.2f} kcal/mol)</span>"
            )
            form_e.addRow("Final Total Energy (E):", lbl_e)

        n_steps = len(self.parse_result.trajectory_coords)
        if n_steps > 1:
            delta_txt = ""
            if len(self.parse_result.trajectory_energies) >= 2:
                de_ha = (
                    self.parse_result.trajectory_energies[-1]
                    - self.parse_result.trajectory_energies[0]
                ) / 27.211386245988
                de_kcal = de_ha * 627.509474
                delta_txt = f" &nbsp;|&nbsp; ΔE = {de_kcal:+.2f} kcal/mol"
            lbl_steps = QtWidgets.QLabel(
                f"<b>{n_steps} geometry cycles</b> (Converged: {self.parse_result.converged}){delta_txt}"
            )
            form_e.addRow("Optimization Trajectory:", lbl_steps)

        max_f = getattr(self.parse_result, "trajectory_max_forces", None)
        rms_f = getattr(self.parse_result, "trajectory_rms_forces", None)
        if max_f or rms_f:
            parts = []
            if max_f:
                parts.append(f"Max = {max_f[-1]:.6f} Ha/Bohr")
            if rms_f:
                parts.append(f"RMS = {rms_f[-1]:.6f} Ha/Bohr")
            form_e.addRow("Final Gradient:", QtWidgets.QLabel(" &nbsp;|&nbsp; ".join(parts)))

        if self.parse_result.zpe_ha is not None:
            zpe_kcal = self.parse_result.zpe_ha * 627.509474
            form_e.addRow(
                "Zero-Point Energy (ZPE):",
                QtWidgets.QLabel(f"{self.parse_result.zpe_ha:.6f} Ha ({zpe_kcal:.2f} kcal/mol)"),
            )
        if self.parse_result.enthalpy_ha is not None:
            form_e.addRow(
                "Total Enthalpy (H):", QtWidgets.QLabel(f"{self.parse_result.enthalpy_ha:.8f} Ha")
            )
        if self.parse_result.gibbs_ha is not None:
            form_e.addRow(
                "Gibbs Free Energy (G):",
                QtWidgets.QLabel(f"<b>{self.parse_result.gibbs_ha:.8f} Ha</b>"),
            )

        c_layout.addWidget(grp_energy)

        # Section B: Vibrational Analysis & Stationary-Point Diagnosis (only when present)
        vib = self.parse_result.vibrational_analysis
        if vib and getattr(vib, "frequencies", None):
            grp_vib = QtWidgets.QGroupBox("🎵 Vibrational Analysis & Stationary-Point Diagnosis")
            form_v = QtWidgets.QFormLayout(grp_vib)
            form_v.setSpacing(6)

            freqs = list(vib.frequencies)
            imag_freqs = [f for f in freqs if f < -1.0]
            pos_freqs = [f for f in freqs if f >= -1.0]
            if len(imag_freqs) == 0:
                sp_badge = "<span style='color: #10b981; font-weight: bold;'>✔ True Local Minimum (0 imaginary modes)</span>"
            elif len(imag_freqs) == 1:
                sp_badge = f"<span style='color: #f59e0b; font-weight: bold;'>⚡ 1st-Order Saddle Point / Transition State ({imag_freqs[0]:.1f} cm⁻¹)</span>"
            else:
                im_str = ", ".join(f"{f:.1f}" for f in imag_freqs[:5])
                sp_badge = f"<span style='color: #ef4444; font-weight: bold;'>⚠️ Higher-Order Saddle ({len(imag_freqs)} imaginary: {im_str} cm⁻¹)</span>"
            form_v.addRow("Stationary Point:", QtWidgets.QLabel(sp_badge))

            if pos_freqs:
                form_v.addRow(
                    "Normal Modes:",
                    QtWidgets.QLabel(
                        f"<b>{len(freqs)} modes</b> (lowest positive: {min(pos_freqs):.1f} cm⁻¹, highest: {max(pos_freqs):.1f} cm⁻¹)"
                    ),
                )

            intens = getattr(vib, "intensities", None)
            if intens is not None and len(intens) == len(freqs):
                top_peaks = sorted(
                    [
                        (float(intens[i]), float(freqs[i]))
                        for i in range(len(freqs))
                        if freqs[i] > 0
                    ],
                    reverse=True,
                )[:3]
                if top_peaks and top_peaks[0][0] > 0:
                    peaks_str = " &nbsp;|&nbsp; ".join(
                        f"<b>{fr:.1f} cm⁻¹</b> ({inten:.1f} km/mol)" for inten, fr in top_peaks
                    )
                    form_v.addRow("Strongest IR Peaks:", QtWidgets.QLabel(peaks_str))

            c_layout.addWidget(grp_vib)

        # Section C: Electronic Structure, Charges, UV-Vis & NMR
        grp_frontier = QtWidgets.QGroupBox("🌐 Electronic, Atomic & Spectroscopic Properties")
        form_f = QtWidgets.QFormLayout(grp_frontier)
        form_f.setSpacing(6)

        if self.parse_result.dipole_debye is not None:
            form_f.addRow(
                "Dipole Moment (μ):",
                QtWidgets.QLabel(f"<b>{self.parse_result.dipole_debye:.4f} Debye</b>"),
            )

        h_ev = self.parse_result.homo_ev
        l_ev = self.parse_result.lumo_ev
        if h_ev is not None and l_ev is not None:
            gap = abs(l_ev - h_ev)
            nm_txt = f" (~{1239.84198 / gap:.0f} nm)" if gap > 0.05 else ""
            lbl_mo = QtWidgets.QLabel(
                f"<span style='color: #2563eb; font-weight: bold;'>HOMO: {h_ev:.3f} eV</span> &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<span style='color: #dc2626; font-weight: bold;'>LUMO: {l_ev:.3f} eV</span> &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<span style='background-color: #0284c7; color: white; border-radius: 3px; padding: 2px 6px; font-weight: bold;'>ΔEg = {gap:.3f} eV{nm_txt}</span>"
            )
            form_f.addRow("Frontier Orbitals:", lbl_mo)
        elif h_ev is not None:
            form_f.addRow("HOMO Energy:", QtWidgets.QLabel(f"{h_ev:.3f} eV"))

        charges = getattr(self.parse_result, "charges", None)
        if charges is not None and len(charges) == n_atoms and n_atoms > 0:
            q_arr = np.asarray(charges, dtype=float)
            i_min = int(np.argmin(q_arr))
            i_max = int(np.argmax(q_arr))
            form_f.addRow(
                "Partial Charges:",
                QtWidgets.QLabel(
                    f"Most negative: <b>{self.parse_result.symbols[i_min]}{i_min + 1} ({q_arr[i_min]:+.3f})</b> &nbsp;|&nbsp; "
                    f"Most positive: <b>{self.parse_result.symbols[i_max]}{i_max + 1} ({q_arr[i_max]:+.3f})</b>"
                ),
            )

        et_e = getattr(self.parse_result, "et_energies", None)
        et_f = getattr(self.parse_result, "et_oscs", None)
        if et_e:
            uv_parts = []
            for idx_et in range(min(3, len(et_e))):
                val = float(et_e[idx_et])
                f_val = float(et_f[idx_et]) if et_f and idx_et < len(et_f) else 0.0
                # et_energies may be in cm^-1 (>1000) or eV (<100)
                if val > 1000.0:
                    nm = 1e7 / val
                    ev = val / 8065.544
                elif val > 0:
                    ev = val
                    nm = 1239.84198 / ev
                else:
                    continue
                uv_parts.append(f"S{idx_et + 1}: <b>{ev:.2f} eV</b> ({nm:.1f} nm, f={f_val:.3f})")
            if uv_parts:
                form_f.addRow(
                    "Excited States (UV-Vis):", QtWidgets.QLabel(" &nbsp;|&nbsp; ".join(uv_parts))
                )

        nmr = getattr(self.parse_result, "nmr_shieldings", None)
        if nmr:
            by_elem: Dict[str, List[float]] = {}
            for entry in nmr:
                sym = str(entry.get("symbol", "?"))
                if "sigma_iso" in entry:
                    by_elem.setdefault(sym, []).append(float(entry["sigma_iso"]))
            if by_elem:
                nmr_str = " &nbsp;|&nbsp; ".join(
                    f"<b>{sym}</b> ({len(vals)}): {min(vals):.1f}–{max(vals):.1f} ppm"
                    for sym, vals in sorted(by_elem.items())
                )
                form_f.addRow("NMR Shieldings (σ_iso):", QtWidgets.QLabel(nmr_str))

        c_layout.addWidget(grp_frontier)

        scroll.setWidget(content_w)
        layout.addWidget(scroll, stretch=1)

        # 3. Action Buttons Toolbar
        act_row = QtWidgets.QHBoxLayout()
        act_row.setSpacing(6)

        if vib and getattr(vib, "frequencies", None):
            btn_view_vib = QtWidgets.QPushButton("🎵 Vibrations")
            btn_view_vib.setStyleSheet(
                "background-color: #0284c7; color: white; font-weight: bold; padding: 6px 10px;"
            )
            btn_view_vib.clicked.connect(self._on_view_vibrations)
            act_row.addWidget(btn_view_vib)

        btn_view_mo = QtWidgets.QPushButton("🌐 3D Orbitals")
        btn_view_mo.setStyleSheet(
            "background-color: #2563eb; color: white; font-weight: bold; padding: 6px 10px;"
        )
        btn_view_mo.clicked.connect(self._on_view_orbitals)
        act_row.addWidget(btn_view_mo)

        btn_copy = QtWidgets.QPushButton("📋 Copy Summary")
        btn_copy.clicked.connect(self._on_copy_summary)
        act_row.addWidget(btn_copy)

        if self.parse_result.trajectory_coords:
            btn_copy_xyz = QtWidgets.QPushButton("📋 Copy XYZ")
            btn_copy_xyz.clicked.connect(self._on_copy_xyz)
            act_row.addWidget(btn_copy_xyz)

        act_row.addStretch()

        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        act_row.addWidget(btn_close)

        layout.addLayout(act_row)

    def _on_view_vibrations(self):
        """Reveal and focus the Vibrations tab in parent MainWindow."""
        p = self.parent()
        if p and self.parse_result.vibrational_analysis:
            p.vibrational_analysis = self.parse_result.vibrational_analysis
            if hasattr(p, "_open_inspector_tab"):
                p._open_inspector_tab("vibrations")
            elif hasattr(p, "tabs"):
                idx = p.tabs.indexOf(getattr(p, "tab_vibrations", None))
                if idx >= 0:
                    p.tabs.setCurrentIndex(idx)
            self.accept()

    def _on_view_orbitals(self):
        """Open Volumetric / Orbitals dialog in parent MainWindow."""
        p = self.parent()
        if p:
            self.accept()
            if hasattr(p, "_open_inspector_tab"):
                p._open_inspector_tab("orbitals")
            elif hasattr(p, "tabs"):
                idx = p.tabs.indexOf(getattr(p, "tab_orbitals", None))
                if idx >= 0:
                    p.tabs.setCurrentIndex(idx)
            active_m = getattr(p, "_active_molden_path", None)
            if hasattr(p, "_on_open_volumetric_dialog"):
                p._on_open_volumetric_dialog()
                if (
                    active_m
                    and os.path.isfile(active_m)
                    and hasattr(p, "_volumetric_dlg")
                    and p._volumetric_dlg
                ):
                    p._volumetric_dlg.load_molden_path(active_m)

    def build_summary_text(self) -> str:
        """Build a clean, publication-ready plain-text summary of all parsed results."""
        filename = os.path.basename(self.file_path)
        n_atoms = len(self.parse_result.symbols)
        atom_counts: Dict[str, int] = {}
        for s in self.parse_result.symbols:
            atom_counts[s] = atom_counts.get(s, 0) + 1
        formula = (
            "".join(
                f"{s}{atom_counts[s] if atom_counts[s] > 1 else ''}"
                for s in sorted(atom_counts.keys())
            )
            or "N/A"
        )

        lines = [
            f"Calculation Summary: {filename}",
            f"Formula: {formula} ({n_atoms} atoms) | Point Group: {self.point_group}",
            f"Engine: {self.parse_result.program_name} | Converged: {self.parse_result.converged}",
        ]
        if self.parse_result.trajectory_energies:
            e_ev = self.parse_result.trajectory_energies[-1]
            e_ha = e_ev / 27.211386245988
            lines.append(
                f"Final Energy: {e_ha:.8f} Ha ({e_ev:.3f} eV | {e_ha * 627.509474:.2f} kcal/mol)"
            )
            if len(self.parse_result.trajectory_energies) >= 2:
                de_ha = (
                    self.parse_result.trajectory_energies[-1]
                    - self.parse_result.trajectory_energies[0]
                ) / 27.211386245988
                de_kcal = de_ha * 627.509474
                lines.append(
                    f"Optimization: {len(self.parse_result.trajectory_coords)} steps | ΔE = {de_kcal:+.2f} kcal/mol"
                )
        if self.parse_result.zpe_ha is not None:
            lines.append(
                f"ZPE: {self.parse_result.zpe_ha:.6f} Ha ({self.parse_result.zpe_ha * 627.509474:.2f} kcal/mol)"
            )
        if self.parse_result.enthalpy_ha is not None:
            lines.append(f"Enthalpy (H): {self.parse_result.enthalpy_ha:.8f} Ha")
        if self.parse_result.gibbs_ha is not None:
            lines.append(f"Gibbs Free Energy (G): {self.parse_result.gibbs_ha:.8f} Ha")
        vib = self.parse_result.vibrational_analysis
        if vib and getattr(vib, "frequencies", None):
            freqs = list(vib.frequencies)
            imag = [f for f in freqs if f < -1.0]
            lines.append(
                f"Vibrations: {len(freqs)} modes | Imaginary: {len(imag)} | Range: {min(freqs):.1f} to {max(freqs):.1f} cm^-1"
            )
        if self.parse_result.dipole_debye is not None:
            lines.append(f"Dipole Moment: {self.parse_result.dipole_debye:.4f} Debye")
        if self.parse_result.homo_ev is not None and self.parse_result.lumo_ev is not None:
            gap = abs(self.parse_result.lumo_ev - self.parse_result.homo_ev)
            lines.append(
                f"HOMO: {self.parse_result.homo_ev:.3f} eV | LUMO: {self.parse_result.lumo_ev:.3f} eV | Gap: {gap:.3f} eV"
            )
        charges = getattr(self.parse_result, "charges", None)
        if charges is not None and len(charges) == n_atoms and n_atoms > 0:
            q_arr = np.asarray(charges, dtype=float)
            i_min, i_max = int(np.argmin(q_arr)), int(np.argmax(q_arr))
            lines.append(
                f"Charges: min {self.parse_result.symbols[i_min]}{i_min + 1} ({q_arr[i_min]:+.3f}), "
                f"max {self.parse_result.symbols[i_max]}{i_max + 1} ({q_arr[i_max]:+.3f})"
            )
        return "\n".join(lines)

    def _on_copy_summary(self):
        """Copy formatted text summary to clipboard."""
        QtWidgets.QApplication.clipboard().setText(self.build_summary_text())
        QtWidgets.QMessageBox.information(self, "Copied", "Summary copied to clipboard!")

    def _on_copy_xyz(self):
        """Copy the final optimized geometry in XYZ format to clipboard."""
        if not self.parse_result.trajectory_coords:
            return
        coords = self.parse_result.trajectory_coords[-1]
        syms = self.parse_result.symbols
        xyz_lines = [str(len(syms)), f"Final geometry from {os.path.basename(self.file_path)}"]
        for s, (x, y, z) in zip(syms, coords):
            xyz_lines.append(f"{s:<2} {x:14.8f} {y:14.8f} {z:14.8f}")
        QtWidgets.QApplication.clipboard().setText("\n".join(xyz_lines) + "\n")
        QtWidgets.QMessageBox.information(self, "Copied", "Final XYZ geometry copied to clipboard!")
