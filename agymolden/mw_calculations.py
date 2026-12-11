"""Mixin modules extracted from MainWindow for clean separation of concerns."""

import logging
import os
from typing import List, Optional, Tuple

import numpy as np
from PyQt6 import QtWidgets

from .dialog_service import dialog_service
from .forcefield import (
    detect_bond_orders,
    detect_connectivity,
    optimize_geometry_force_field,
)
from .symmetry import (
    PointGroupResult,
    align_molecule_to_symmetry,
    calculate_symmetry_representations,
    find_symmetry_operations,
    optimize_with_imposed_symmetry,
)
from .workers import run_in_background
from .zmatrix import (
    cartesian_to_zmatrix,
)

log = logging.getLogger(__name__)


from .mw_calculations_orbitals import CalculationsOrbitalsMixin


class CalculationsMixin(CalculationsOrbitalsMixin):
    def _get_selected_opt_method(self) -> str:
        if hasattr(self, "combo_opt_method") and self.combo_opt_method.currentIndex() >= 0:
            data = self.combo_opt_method.currentData()
            if data in ("auto_hybrid", "uff_mmff", "semiempirical", "mlip"):
                return data
        return "uff_mmff"

    def _on_opt_method_changed(self, idx: int):
        method = self._get_selected_opt_method()
        if method == "semiempirical":
            label = "Semiempirical QM (GFN0-xTB)"
        elif method == "mlip":
            label = "MLIP (ANI-2x / MACE / Hybrid QM)"
        elif method == "auto_hybrid":
            label = "Auto Hybrid (MMFF / UFF)"
        else:
            label = "Analytical UFF/MMFF94s"
        if hasattr(self, "btn_calc_vibrations"):
            self.btn_calc_vibrations.setText(f"⚡ Calculate Frequencies ({label})")
        self.statusBar().showMessage(f"Selected calculation engine: {label}", 3500)

    def _on_clean_selection(self):
        """Pre-optimize only the selected atoms (freezing unselected ones), or optimize all if none selected."""
        n = len(self.zatoms)
        if n < 2:
            return
        sel = [i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < n]
        if not sel and getattr(self.viewer, "selected_atom_idx", None) is not None:
            idx = self.viewer.selected_atom_idx
            if 0 <= idx < n:
                sel = [idx]
        if not sel or len(sel) >= n:
            self._on_optimize_geometry()
            return

        self._push_undo_state()
        symbols = [a.symbol for a in self.zatoms]
        user_bonds = self._current_explicit_bonds()
        bo = dict(getattr(self.viewer, "bond_orders", {}))
        frozen = {i for i in range(n) if i not in set(sel)}
        is_strict = bool(getattr(self, "strict_topology", False) or user_bonds)
        try:
            opt_coords, final_e = optimize_geometry_force_field(
                symbols,
                np.array(self.coords, copy=True),
                user_bonds=user_bonds,
                max_iter=120,
                strict_bonds=is_strict,
                user_bond_orders=bo,
                method="uff",
                frozen_indices=frozen,
            )
            self.coords = opt_coords
            self.zatoms = cartesian_to_zmatrix(
                symbols, opt_coords, user_bonds=user_bonds, strict_bonds=is_strict
            )
            self.viewer.update_coords(opt_coords, user_bonds=user_bonds)
            self._refresh_table_and_text()
            self.statusBar().showMessage(
                f"⚡ Cleaned {len(sel)} selected atom(s) (E = {final_e:.2f} kcal/mol)",
                3500,
            )
        except Exception as e:
            dialog_service.error(self, "Clean Selection Error", str(e), exc=e)

    def _on_optimize_geometry(self):
        """Optimize molecular geometry using selected force field (UFF/MMFF94s), Semiempirical QM, or MLIP."""
        if len(self.zatoms) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Optimize Geometry",
                "At least 2 atoms are required for geometry optimization.",
            )
            return

        method = self._get_selected_opt_method()
        if method == "semiempirical":
            method_label = "Semiempirical QM (GFN0-xTB)"
        elif method == "mlip":
            method_label = "MLIP (ANI-2x / MACE / Hybrid QM)"
        elif method == "auto_hybrid":
            method_label = "Auto Hybrid (MMFF / UFF)"
        else:
            method_label = "Analytical UFF/MMFF94s"
        self._push_undo_state()
        self.statusBar().showMessage(f"Optimizing geometry using {method_label}...", 3000)

        symbols = [a.symbol for a in self.zatoms]
        user_bonds = self._current_explicit_bonds()
        bo = dict(getattr(self.viewer, "bond_orders", {}))
        start_coords = np.array(self.coords, copy=True)
        frozen = {i for i in getattr(self, "frozen_atoms", set()) if 0 <= i < len(symbols)}

        # If a partial region of atoms is selected, optimize only the selected region
        sel_atoms = set()
        if hasattr(self, "viewer"):
            multi = getattr(self.viewer, "multi_selected", None) or []
            sel_atoms.update(i for i in multi if 0 <= i < len(symbols))
            s_idx = getattr(self.viewer, "selected_atom_idx", None)
            if s_idx is not None and 0 <= s_idx < len(symbols):
                sel_atoms.add(s_idx)
        if 0 < len(sel_atoms) < len(symbols):
            frozen = frozen | (set(range(len(symbols))) - sel_atoms)
            self.statusBar().showMessage(
                f"Optimizing {len(sel_atoms)} selected atom(s) using {method_label}...", 3000
            )

        imposed = self._get_active_imposed_symmetry() if not frozen else None

        def run_opt(c0, iters):
            is_strict = bool(getattr(self, "strict_topology", False) or user_bonds)
            if method == "mlip":
                from .mlip_engine import optimize_geometry_mlip

                return optimize_geometry_mlip(
                    symbols,
                    c0,
                    user_bonds=user_bonds,
                    max_iter=iters,
                    strict_bonds=is_strict,
                    user_bond_orders=bo,
                    frozen_indices=frozen,
                )
            if method == "semiempirical":
                from .semiempirical import optimize_geometry_semiempirical

                return optimize_geometry_semiempirical(
                    symbols,
                    c0,
                    user_bonds=user_bonds,
                    max_iter=iters,
                    strict_bonds=is_strict,
                    user_bond_orders=bo,
                    frozen_indices=frozen,
                )
            opt_coords, final_e = optimize_geometry_force_field(
                symbols,
                c0,
                user_bonds=user_bonds,
                max_iter=iters,
                strict_bonds=is_strict,
                user_bond_orders=bo,
                method=method,
                frozen_indices=frozen,
            )
            return opt_coords, final_e, {}

        def compute():
            if imposed is not None:
                sym_coords, extra, msg = optimize_with_imposed_symmetry(
                    lambda c: run_opt(c, 60), symbols, start_coords, imposed, cycles=6
                )
                if sym_coords is not None:
                    return sym_coords, extra[0], extra[1], msg
                return (
                    *run_opt(start_coords, 250),
                    f"Symmetry {imposed.symbol} not achievable: {msg} Ran unconstrained optimization.",
                )
            return (*run_opt(start_coords, 250), "")

        def done(result):
            try:
                self._apply_optimization(symbols, user_bonds, method, method_label, result)
            except Exception as e:
                dialog_service.error(
                    self, "Optimization Error", f"Geometry optimization failed:\n{e}", exc=e
                )

        def failed(exc):
            dialog_service.error(
                self, "Optimization Error", f"Geometry optimization failed:\n{exc}", exc=exc
            )

        run_in_background(
            self,
            "Optimize Geometry",
            f"Optimizing geometry ({method_label})...",
            compute,
            done,
            failed,
        )

    def _apply_optimization(self, symbols, user_bonds, method, method_label, result):
        opt_coords, final_e, qm_props, sym_msg = result
        sym_kept = sym_msg.startswith("Optimized with")
        qm_summary = ""
        if method in ("semiempirical", "mlip"):
            gap = qm_props.get("gap_ev", 0.0)
            homo = qm_props.get("homo_ev", 0.0)
            lumo = qm_props.get("lumo_ev", 0.0)
            backend = qm_props.get("mlip_backend", "")
            b_tag = f" [{backend}]" if backend else ""
            qm_summary = f"{b_tag} | HOMO: {homo:.2f} eV, LUMO: {lumo:.2f} eV, Gap: {gap:.2f} eV"
            self._semiempirical_qm_props = qm_props

        # Reconstruct Z-matrix from optimized Cartesian coordinates preserving references and all ring/cross bonds
        old_bo = dict(getattr(self.viewer, "bond_orders", {}))
        is_strict = bool(getattr(self, "strict_topology", False))
        new_zatoms = cartesian_to_zmatrix(
            symbols,
            opt_coords,
            existing_zatoms=self.zatoms,
            user_bonds=user_bonds,
            strict_bonds=is_strict,
        )

        def _sync_cross_bonds(target_zatoms):
            if user_bonds:
                tree = {
                    (min(a.ref1, idx), max(a.ref1, idx))
                    for idx, a in enumerate(target_zatoms)
                    if a.ref1 is not None and 0 <= a.ref1 < idx
                }
                self.cross_bonds = {
                    (min(u, v), max(u, v))
                    for u, v in user_bonds
                    if u != v and (min(u, v), max(u, v)) not in tree
                }

        frozen = {i for i in getattr(self, "frozen_atoms", set()) if 0 <= i < len(symbols)}
        if frozen or sym_kept:
            # Keep exact (symmetrized) coordinates and frame so the imposed point group stays exact
            _sync_cross_bonds(new_zatoms)
            self.set_molecule_from_zatoms(new_zatoms, exact_coords=opt_coords)
            if old_bo:
                self.viewer.bond_orders = old_bo
            self.viewer.fit_camera()
        else:
            _sync_cross_bonds(new_zatoms)
            self.set_molecule_from_zatoms(new_zatoms, exact_coords=opt_coords)
            # Align optimized geometry to standard orientation (highest C_n along Z, molecular plane in XZ)
            # and align camera to present the molecule directly in the screen plane
            try:
                sym_res = find_symmetry_operations(symbols, opt_coords, tolerance=0.20)
                aligned_coords, _ = align_molecule_to_symmetry(symbols, opt_coords, sym_res)
                aligned_zatoms = cartesian_to_zmatrix(
                    symbols,
                    aligned_coords,
                    existing_zatoms=new_zatoms,
                    user_bonds=user_bonds,
                    strict_bonds=is_strict,
                )
                _sync_cross_bonds(aligned_zatoms)
                self.set_molecule_from_zatoms(aligned_zatoms, exact_coords=aligned_coords)
                if old_bo:
                    self.viewer.bond_orders = old_bo
                self.viewer.align_camera_standard()
            except Exception:
                log.warning(
                    "Symmetry alignment after optimization failed; keeping unaligned geometry",
                    exc_info=True,
                )
                if old_bo:
                    self.viewer.bond_orders = old_bo
                self.viewer.align_camera_standard()

        self.statusBar().showMessage(
            f"{method_label} converged! E = {final_e:.3f} kcal/mol{qm_summary}"
            + (f" | {sym_msg}" if sym_msg else ""),
            8000,
        )
        if sym_msg and not sym_kept:
            QtWidgets.QMessageBox.information(self, "Impose Symmetry", sym_msg)

    def _on_conformer_search(self):
        """
        Avogadro / Gabedit-style Conformational Search & Rotamer Generator:
        Detects rotatable bonds, generates and minimizes candidate conformers using the active
        force field / GFN0-xTB engine, adopts the lowest-energy conformer, and populates the
        Trajectory Player with the ranked conformer ensemble.
        """
        if len(self.zatoms) < 3:
            QtWidgets.QMessageBox.information(
                self,
                "Conformational Search",
                "At least 3 atoms are required for a conformational search.",
            )
            return

        from .smartslides import find_rotatable_bonds, generate_conformers

        method = self._get_selected_opt_method()
        method_label = (
            "Semiempirical QM (GFN0-xTB)" if method == "semiempirical" else "Analytical UFF/MMFF94s"
        )
        symbols = [a.symbol for a in self.zatoms]
        user_bonds = self._current_explicit_bonds()
        bo = dict(getattr(self.viewer, "bond_orders", {}))
        start_coords = np.array(self.coords, copy=True)
        frozen = {i for i in getattr(self, "frozen_atoms", set()) if 0 <= i < len(symbols)}
        rotors = find_rotatable_bonds(symbols, user_bonds, bo)

        self._push_undo_state()
        self.statusBar().showMessage(
            f"Searching conformers ({len(rotors)} rotatable bond(s), {method_label})...", 4000
        )

        def compute():
            return generate_conformers(
                symbols,
                start_coords,
                user_bonds,
                bond_orders=bo,
                n_samples=12,
                method=method,
                frozen_indices=frozen,
            )

        def done(result):
            conf_coords, conf_energies_ev = result
            if not conf_coords:
                return
            best_coords = conf_coords[0]
            new_zatoms = cartesian_to_zmatrix(
                symbols, best_coords, existing_zatoms=self.zatoms, user_bonds=user_bonds
            )
            self.set_molecule_from_zatoms(new_zatoms, exact_coords=best_coords)
            if bo:
                self.viewer.bond_orders = bo
                self.viewer.update()

            self.trajectory_coords = conf_coords
            self.trajectory_energies = conf_energies_ev
            self.trajectory_symbols = symbols
            n_conf = len(conf_coords)
            if hasattr(self, "grp_trajectory"):
                if n_conf > 1:
                    self.grp_trajectory.setTitle(
                        f"Conformer Ensemble ({n_conf} Ranked Conformers — Step 1 is Lowest Energy)"
                    )
                    self.grp_trajectory.setVisible(True)
                    self.slider_trajectory.blockSignals(True)
                    self.slider_trajectory.setRange(0, n_conf - 1)
                    self.slider_trajectory.setValue(0)
                    self.slider_trajectory.blockSignals(False)
                    self.lbl_trajectory_step.setText(f"Conf 1/{n_conf}")
                    self.lbl_trajectory_energy.setText("ΔE = 0.00 kcal/mol (Lowest)")
                else:
                    self.grp_trajectory.setVisible(False)

            e_min_kcal = conf_energies_ev[0] * 23.060548
            span_kcal = (
                (conf_energies_ev[-1] - conf_energies_ev[0]) * 23.060548 if n_conf > 1 else 0.0
            )
            self.statusBar().showMessage(
                f"Conformer search complete ({len(rotors)} rotor(s)): found {n_conf} unique conformer(s) "
                f"(E_min = {e_min_kcal:.2f} kcal/mol, ΔE span = {span_kcal:.2f} kcal/mol). Adopted lowest-energy conformer!",
                7000,
            )

        def failed(exc):
            dialog_service.error(
                self, "Conformer Search Error", f"Conformational search failed:\n{exc}", exc=exc
            )

        run_in_background(
            self,
            "Conformational Search",
            f"Sampling & minimizing rotamers ({len(rotors)} rotatable bond(s), {method_label})...",
            compute,
            done,
            failed,
        )

    def _on_calculate_vibrations(self):
        """Calculate normal vibrational frequencies and displacements using selected UFF/MMFF94s or Semiempirical QM engine."""
        from .controllers import VibrationController

        VibrationController(self).calculate_vibrations()

    def _apply_vibrations(self, result):
        from .controllers import VibrationController

        VibrationController(self).apply_vibrations(result)

    def _on_open_isotopologue_dialog(self):
        """Open the Isotopologue Vibrational Shift & Kinetic Isotope Effect (KIE) Dialog."""
        if (
            not getattr(self, "vibrational_analysis", None)
            or not self.vibrational_analysis.frequencies
        ):
            QtWidgets.QMessageBox.information(
                self,
                "Isotopologue & KIE Calculator",
                "Please calculate or load vibrational frequencies first.",
            )
            return

        from .dialog_isotopologues import IsotopologueDialog

        dlg = IsotopologueDialog(self, vibrational_analysis=self.vibrational_analysis)
        dlg.exec()

    def _on_spectrum_scale_changed(self, scale_fac: float):
        """Update the Scaled Frequency column in table_vibrations when NIST scale factor changes."""
        from .controllers import VibrationController

        VibrationController(self).on_spectrum_scale_changed(scale_fac)

    def _on_spectrum_mode_clicked(self, mode_idx: int):
        """Called when user clicks on an IR/Raman spectrum peak in the matplotlib plot."""
        from .controllers import VibrationController

        VibrationController(self).on_spectrum_mode_clicked(mode_idx)

    def _on_nmr_atom_clicked(self, atom_idx: int):
        """Highlight the clicked NMR nucleus in the 3D viewport and Z-Matrix table."""
        if 0 <= atom_idx < len(self.zatoms):
            self.viewer.selected_atom_idx = atom_idx
            self.viewer.multi_selected = [atom_idx]
            self.viewer.update()
            sym = self.zatoms[atom_idx].symbol
            self.statusBar().showMessage(f"🧲 Selected NMR nucleus: {sym}{atom_idx + 1}", 3500)

    def _on_dos_orbital_clicked(self, mo_idx: int):
        """Select and render the clicked Molecular Orbital from the Density of States (DOS) plot."""
        if hasattr(self, "table_orbitals") and 0 <= mo_idx < self.table_orbitals.rowCount():
            self.table_orbitals.selectRow(mo_idx)
            self._render_mo_orbital(mo_idx)

    def _on_vibration_mode_selected(self):
        """Called when a mode row is selected in the vibrations table."""
        from .controllers import VibrationController

        VibrationController(self).on_vibration_mode_selected()

    def _on_toggle_vibration_play(self):
        """Toggle simulation playback of selected vibrational mode."""
        from .controllers import VibrationController

        VibrationController(self).toggle_vibration_play()

    def _on_stop_vibration(self):
        """Stop vibration and restore equilibrium structure."""
        from .controllers import VibrationController

        VibrationController(self).stop_vibration()

    def _on_vib_amplitude_changed(self, val: int):
        amp = val / 100.0
        self.lbl_vib_amp.setText(f"{amp:.2f}")
        self.viewer.set_vibration_amplitude(amp)

    def _on_vib_vec_scale_changed(self, val: int):
        scale = val / 100.0
        if hasattr(self, "lbl_vib_vec_scale"):
            self.lbl_vib_vec_scale.setText(f"{scale:.1f}×")
        if hasattr(self.viewer, "set_vibration_vector_scale"):
            self.viewer.set_vibration_vector_scale(scale)

    def _on_filter_vibrations(self, idx: int = 0):
        """Filter table_vibrations rows by frequency category (genuine, imaginary, fingerprint, etc.)."""
        if not hasattr(self, "table_vibrations") or not getattr(self, "vibrational_analysis", None):
            return
        crit = self.combo_vib_filter.currentData() if hasattr(self, "combo_vib_filter") else "all"
        analysis = self.vibrational_analysis
        for row, freq in enumerate(analysis.frequencies):
            show = True
            if crit == "genuine":
                show = freq > 15.0
            elif crit == "imag":
                show = freq < -5.0
            elif crit == "fingerprint":
                show = 500.0 <= freq <= 1500.0
            elif crit == "functional":
                show = 1500.0 <= freq <= 4000.0
            self.table_vibrations.setRowHidden(row, not show)

    def _on_toggle_vib_vectors(self, checked: bool):
        self.viewer.set_vibration_show_vectors(checked)

    def _on_vib_scrub_changed(self, val: int):
        """Interactively deform the molecule along the selected normal mode coordinate."""
        from .controllers import VibrationController

        VibrationController(self).scrub_vibration(val)

    def _on_adopt_vibrational_displacement(self, sign: float = 1.0):
        """
        GaussView-style 'Manual Displacement / Follow Imaginary Mode':
        Displaces the equilibrium molecular geometry along the currently selected normal mode
        by `sign * amplitude * disp` and adopts it as the new molecular coordinates (with full Undo support).
        """
        from .controllers import VibrationController

        VibrationController(self).adopt_vibrational_displacement(sign)

    def _on_export_vibration_gif(self):
        """Export one full oscillation cycle of the active vibrational mode as an animated GIF."""
        from .controllers import VibrationController

        VibrationController(self).export_vibration_gif()

    def _populate_available_symmetries(
        self,
        avail: List[Tuple[str, PointGroupResult, str]],
        selected_symbol: Optional[str] = None,
    ):
        """Populate both the Symmetry tab and 3D viewport symmetry combo boxes with Higher / Detected / Lower groups."""
        from .controllers import SymmetryController

        SymmetryController(self).populate_available_symmetries(
            avail, selected_symbol=selected_symbol
        )

    def _update_sym_step_buttons(self):
        """Enable or disable the Higher / Lower step buttons based on current index in _available_symmetries."""
        from .controllers import SymmetryController

        SymmetryController(self).update_sym_step_buttons()

    def select_symmetry_group(
        self, group_symbol: str, enforce_if_higher: bool = True
    ) -> Optional[PointGroupResult]:
        """Programmatically or interactively select a higher, detected, or lower point group symmetry group_symbol."""
        from .controllers import SymmetryController

        return SymmetryController(self).select_symmetry_group(
            group_symbol, enforce_if_higher=enforce_if_higher
        )

    def _on_sym_group_combo_changed(self, idx: int):
        combo = getattr(self, "combo_sym_group", None)
        if combo is None or idx < 0:
            return
        sym = combo.itemData(idx)
        if sym:
            self.select_symmetry_group(str(sym), enforce_if_higher=False)
        else:
            self._on_detect_symmetry(switch_tab=False)

    def _on_view_sym_group_changed(self, idx: int):
        combo = getattr(self, "combo_view_sym_group", None)
        if combo is None or idx < 0:
            return
        sym = combo.itemData(idx)
        if sym:
            self.select_symmetry_group(str(sym), enforce_if_higher=False)
        else:
            self._on_detect_symmetry(switch_tab=False)

    def _on_step_higher_symmetry(self):
        """Step to the next higher-order symmetry group in _available_symmetries."""
        avail = getattr(self, "_available_symmetries", [])
        combo = getattr(self, "combo_sym_group", None)
        if not avail or combo is None:
            return
        idx = combo.currentIndex()
        if idx > 0:
            next_sym = avail[idx - 1][0]
            self.select_symmetry_group(next_sym, enforce_if_higher=False)

    def _on_step_lower_symmetry(self):
        """Step to the next lower-order symmetry subgroup in _available_symmetries."""
        avail = getattr(self, "_available_symmetries", [])
        combo = getattr(self, "combo_sym_group", None)
        if not avail or combo is None:
            return
        idx = combo.currentIndex()
        if 0 <= idx < len(avail) - 1:
            next_sym = avail[idx + 1][0]
            self.select_symmetry_group(next_sym, enforce_if_higher=False)

    def _refresh_symmetry_ui(self, res: PointGroupResult, role_tag: Optional[str] = None):
        """Populate symmetry labels and operations table from PointGroupResult without switching tabs."""
        from .controllers import SymmetryController

        SymmetryController(self).refresh_symmetry_ui(res, role_tag=role_tag)

    def _on_detect_symmetry(
        self,
        checked_or_switch=True,
        *,
        switch_tab: bool = True,
        preferred_symbol: Optional[str] = None,
    ):
        """Analyze molecular 3D coordinates, discover higher/detected/lower symmetries, and update UI."""
        from .controllers import SymmetryController

        SymmetryController(self).detect_symmetry(
            checked_or_switch, switch_tab=switch_tab, preferred_symbol=preferred_symbol
        )

    def _on_sym_slider_tol_changed(self, val: int):
        tol = val / 100.0
        self.spin_sym_tol.blockSignals(True)
        self.spin_sym_tol.setValue(tol)
        self.spin_sym_tol.blockSignals(False)
        if len(self.zatoms) > 0:
            self._on_detect_symmetry(switch_tab=False)

    def _on_sym_spin_tol_changed(self, val: float):
        s_val = int(round(val * 100.0))
        if hasattr(self, "slider_sym_tol"):
            self.slider_sym_tol.blockSignals(True)
            self.slider_sym_tol.setValue(s_val)
            self.slider_sym_tol.blockSignals(False)
        if len(self.zatoms) > 0:
            self._on_detect_symmetry(switch_tab=False)

    def _on_align_symmetry(self):
        """Align molecule according to highest C_n (along Z) and principal plane (in XZ or XY)."""
        from .controllers import SymmetryController

        SymmetryController(self).align_symmetry()

    def _on_enforce_symmetry(self):
        """Project coordinates into exact point group subspace if tolerance is not fulfilled."""
        from .controllers import SymmetryController

        SymmetryController(self).enforce_symmetry()

    def _on_toggle_impose_symmetry(self, checked: bool):
        """Toggle GaussView-style Impose / Constrain Symmetry mode."""
        self.set_impose_symmetry(checked)

    def set_impose_symmetry(self, enabled: bool, sym_res: Optional[PointGroupResult] = None):
        """Enable or disable symmetry-constrained editing (Impose Symmetry)."""
        from .controllers import SymmetryController

        SymmetryController(self).set_impose_symmetry(enabled, sym_res=sym_res)

    def _on_show_symmetry_matrices(self):
        """Produce and display 3x3 symmetry operation matrices with interactive selector and view-all capability."""
        res = getattr(self, "_current_sym_res", None)
        if not res or not res.operations:
            QtWidgets.QMessageBox.information(
                self, "Symmetry Matrices", "Please detect symmetry first."
            )
            return

        from .dialog_symmetry_matrices import SymmetryMatricesDialog

        bg_mode = getattr(self.viewer, "bg_color_mode", "")
        curr_row = self.table_symmetry_ops.currentRow()
        dlg = SymmetryMatricesDialog(self, sym_res=res, initial_row=curr_row, bg_color_mode=bg_mode)
        dlg.exec()

    def _on_calculate_symmetry_representations(self):
        """Calculate reducible representations and direct sum decomposition of irreps."""
        if len(self.zatoms) == 0:
            return

        res = getattr(self, "_current_sym_res", None)
        if not res:
            self._on_detect_symmetry()
            res = getattr(self, "_current_sym_res", None)

        if not res:
            return

        symbols = [a.symbol for a in self.zatoms]
        reps = calculate_symmetry_representations(symbols, self.coords, res)

        # Format output message
        classes_str = "  ".join(f"{c_lbl}" for c_lbl in reps["classes"])
        chars_str = "  ".join(
            f"{int(c_val) if abs(c_val - round(c_val)) < 1e-4 else f'{c_val:.1f}'}"
            for c_val in reps["gamma_tot_chars"]
        )

        is_white = getattr(self.viewer, "bg_color_mode", "") == "white"
        group_col = "#0284c7" if is_white else "#38bdf8"
        tot_col = "#b45309" if is_white else "#facc15"
        trans_col = "#0284c7" if is_white else "#38bdf8"
        rot_col = "#6d28d9" if is_white else "#a78bfa"
        vib_col = "#047857" if is_white else "#4ade80"

        html_text = (
            f"<b>Point Group:</b> <span style='color:{group_col};'>{res.symbol}</span> (Order {res.order})<br><br>"
            f"<b>Symmetry Classes:</b><br>"
            f"&nbsp;&nbsp;Classes:&nbsp;&nbsp;{classes_str}<br>"
            f"&nbsp;&nbsp;Γ_tot:&nbsp;&nbsp;&nbsp;&nbsp;{chars_str}<br><br>"
            f"<b>Reducible Representations Decomposition:</b><br>"
            f"&nbsp;&nbsp;• <b>Γ_tot (3N)</b>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;= <span style='color:{tot_col};'>{reps['gamma_tot_str']}</span><br>"
            f"&nbsp;&nbsp;• <b>Γ_trans (x,y,z)</b>&nbsp;= <span style='color:{trans_col};'>{reps['gamma_trans_str']}</span><br>"
            f"&nbsp;&nbsp;• <b>Γ_rot (Rx,Ry,Rz)</b>= <span style='color:{rot_col};'>{reps['gamma_rot_str']}</span><br><br>"
            f"<b>Vibrational Modes Analysis (Normal Modes):</b><br>"
            f"&nbsp;&nbsp;• <b>Γ_vib</b> = Γ_tot ⊖ Γ_trans ⊖ Γ_rot<br>"
            f"&nbsp;&nbsp;• <b>Γ_vib</b> = <span style='color:{vib_col}; font-size:12px; font-weight:bold;'>{reps['gamma_vib_str']}</span>"
        )
        self.lbl_sym_reps.setText(html_text)
        self.box_sym_reps.setVisible(True)
        self.statusBar().showMessage(
            f"Symmetry analysis: Γ_vib = {reps['gamma_vib_str']} | Γ_rot = {reps['gamma_rot_str']}",
            6000,
        )

    # -------------------------------------------------------------------------
    # Calculation Runner & Live Job Monitor
    # -------------------------------------------------------------------------
    def _on_quick_run_orca(self):
        """1-Click quick ORCA calculation modal for students and lab exercises."""
        from .controllers import JobController

        JobController(self).quick_run_orca()

    def _on_open_preflight_check_dialog(self):
        """Perform comprehensive pre-flight verification and display detailed inspection dialog."""
        from .controllers import JobController

        JobController(self).open_preflight_check_dialog()

    def _on_open_job_monitor(self):
        """Open or show the Job Monitor Dialog."""
        from .controllers import JobController

        JobController(self).open_job_monitor()

    def _on_open_workflow_dag(self):
        """Open the Visual Workflow DAG Pipeline Editor (Multi-Stage QM)."""
        from .controllers import JobController

        JobController(self).open_workflow_dag()

    def _on_configure_qm_engines(self):
        """Open the QM Engines Detection & Route Configuration Dialog."""
        from .controllers import JobController

        JobController(self).configure_qm_engines()

    def _on_open_remote_file_manager(self):
        """Open graphical remote file transfer dialog."""
        from .controllers import JobController

        JobController(self).open_remote_file_manager()

    def launch_calculation_job(self, input_file: str, runner_type: str = "brorsen"):
        """Launch background QM calculation with live streaming output and 3D viewport updates."""
        from .controllers import JobController

        JobController(self).launch_calculation_job(input_file, runner_type=runner_type)

    def _on_live_calc_step(self, symbols: List[str], coords: np.ndarray, energy: float):
        """Update 3D viewport geometry and status bar live as optimization step arrives."""
        if len(symbols) == 0 or coords is None or len(coords) != len(symbols):
            return

        # If molecule topology matches, update coords smoothly
        if len(self.zatoms) == len(symbols):
            user_bonds = self._current_explicit_bonds()
            bo = getattr(self.viewer, "bond_orders", {})
            try:
                new_zatoms = cartesian_to_zmatrix(
                    symbols, coords, existing_zatoms=self.zatoms, user_bonds=user_bonds
                )
                self.set_molecule_from_zatoms(new_zatoms, exact_coords=coords)
                if bo:
                    self.viewer.bond_orders = bo
            except Exception:
                self.coords = coords.copy()
        else:
            # Rebuild molecule if atom count changed
            bonds = detect_connectivity(symbols, coords)
            bo = detect_bond_orders(symbols, coords, bonds)
            zatoms = cartesian_to_zmatrix(symbols, coords, user_bonds=bonds, strict_bonds=True)
            self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
            self.viewer.bond_orders = bo

        self.viewer.update()
        if energy:
            self.statusBar().showMessage(f"Live Optimization Step: E = {energy:.8f} Hartree", 3000)
        try:
            bus = getattr(self, "event_bus", None)
            if bus:
                bus.job_step_received.emit(symbols, coords, float(energy or 0.0))
        except (RuntimeError, AttributeError):
            pass

    def _on_live_calc_completed(self, input_file: str):
        """Handle completion of live job: locate and open log / trajectory / molden / cube files."""
        try:
            bus = getattr(self, "event_bus", None)
            if bus:
                bus.job_completed.emit(input_file, True)
        except (RuntimeError, AttributeError):
            pass
        # Check if runner has a dedicated work_dir (e.g. RemoteSshRunner downloading to work_dir)
        job_mon = getattr(self, "_job_monitor_dlg", None)
        runner_work_dir = (
            getattr(job_mon.runner, "work_dir", None)
            if job_mon and getattr(job_mon, "runner", None)
            else None
        )
        runner_log_file = (
            getattr(job_mon.runner, "log_file", None)
            if job_mon and getattr(job_mon, "runner", None)
            else None
        )

        base_dir = (
            runner_work_dir
            if runner_work_dir and os.path.isdir(runner_work_dir)
            else os.path.dirname(input_file)
        )
        stem = os.path.splitext(os.path.basename(input_file))[0]

        # 1. Check for .out or .log or trajectory xyz
        candidates = []
        if runner_log_file and os.path.isfile(runner_log_file):
            candidates.append(runner_log_file)
        candidates.extend(
            [
                os.path.join(base_dir, f"{stem}.out"),
                os.path.join(base_dir, f"{stem}.log"),
                os.path.join(base_dir, f"{stem}_final.xyz"),
                os.path.join(base_dir, f"{stem}_opt.xyz"),
                os.path.join(base_dir, "xtbopt.xyz"),
                os.path.join(base_dir, f"{stem}.xyz"),
            ]
        )
        if runner_work_dir and runner_work_dir != os.path.dirname(input_file):
            inp_dir = os.path.dirname(input_file)
            candidates.extend(
                [
                    os.path.join(inp_dir, f"{stem}.out"),
                    os.path.join(inp_dir, f"{stem}.log"),
                    os.path.join(inp_dir, f"{stem}_final.xyz"),
                ]
            )
        opened = False
        for c in candidates:
            if os.path.isfile(c):
                try:
                    self._suppress_companion_prompt = True
                    self.open_path(c)
                    opened = True
                    break
                except Exception as e:
                    log.warning(f"Could not open result file {c}: {e}")
                finally:
                    self._suppress_companion_prompt = False

        # 2. Check for generated molden files: parse [Artifact Generated] lines from .out/.log and scan for %jobname and stem
        artifact_moldens = []
        out_path = runner_log_file if runner_log_file and os.path.isfile(runner_log_file) else None
        if not out_path or not os.path.isfile(out_path):
            out_path = os.path.join(base_dir, f"{stem}.out")
        if not os.path.isfile(out_path):
            out_path = os.path.join(base_dir, f"{stem}.log")

        candidate_stems = [stem]
        if os.path.isfile(input_file):
            try:
                import re

                with open(input_file, "r", encoding="utf-8", errors="ignore") as f_inp:
                    inp_txt = f_inp.read()
                for m_jn in re.finditer(
                    r"^\s*%jobname\s+([^\s]+)", inp_txt, re.MULTILINE | re.IGNORECASE
                ):
                    jn = m_jn.group(1).strip()
                    if jn and jn not in candidate_stems:
                        candidate_stems.append(jn)
            except Exception as e:
                log.debug("Failed parsing %%jobname from %s: %s", input_file, e)

        if os.path.isfile(out_path):
            try:
                import re

                with open(out_path, "r", encoding="utf-8", errors="ignore") as f_out:
                    out_txt = f_out.read()
                for m_art in re.finditer(
                    r"\[Artifact Generated\]\s+([^\s]+\.molden(?:\.input)?)", out_txt
                ):
                    art_file = m_art.group(1).strip()
                    art_full = (
                        art_file if os.path.isabs(art_file) else os.path.join(base_dir, art_file)
                    )
                    if os.path.isfile(art_full) and art_full not in artifact_moldens:
                        artifact_moldens.append(art_full)
            except Exception:
                log.debug("Ignored non-fatal exception", exc_info=True)

        # Prefer the latest electronic molden from the final stage, while recording all artifact moldens
        elec_artifacts = [
            p for p in artifact_moldens if "positron" not in os.path.basename(p).lower()
        ]
        pos_artifacts = [p for p in artifact_moldens if "positron" in os.path.basename(p).lower()]

        molden_cand = list(reversed(elec_artifacts)) + list(reversed(pos_artifacts))
        for c_stem in candidate_stems:
            for s_dir in filter(None, [base_dir, os.path.dirname(input_file)]):
                molden_cand.extend(
                    [
                        os.path.join(s_dir, f"{c_stem}_hf_electrons.molden"),
                        os.path.join(s_dir, f"{c_stem}_electrons.molden"),
                        os.path.join(s_dir, f"{c_stem}.molden.input"),
                        os.path.join(s_dir, f"{c_stem}.molden"),
                        os.path.join(s_dir, f"{c_stem}.e-.molden"),
                        os.path.join(s_dir, f"{c_stem}.E-.molden"),
                        os.path.join(s_dir, f"{c_stem}.E-ALPHA.molden"),
                        os.path.join(s_dir, f"{c_stem}_hf_positrons.molden"),
                        os.path.join(s_dir, f"{c_stem}_positrons.molden"),
                        os.path.join(s_dir, f"{c_stem}_hf_positron.molden"),
                        os.path.join(s_dir, f"{c_stem}_positron.molden"),
                        os.path.join(s_dir, f"{c_stem}.POSITRON.molden"),
                        os.path.join(s_dir, f"{c_stem}.e+.molden"),
                        os.path.join(s_dir, f"{c_stem}.E+.molden"),
                        os.path.join(s_dir, f"{c_stem}.gbw"),
                    ]
                )
        molden_cand.append(os.path.join(base_dir, "orbitals.molden"))
        self._related_molden_files = list(artifact_moldens)
        loaded_molden = False
        active_found_molden = None
        for m in molden_cand:
            if os.path.isfile(m):
                if m.lower().endswith(".gbw"):
                    self._on_open_volumetric_dialog()
                    if hasattr(self, "_volumetric_dlg"):
                        conv = self._volumetric_dlg._convert_gbw_to_molden(m)
                        if conv and os.path.isfile(conv):
                            m = conv
                        else:
                            continue
                self.statusBar().showMessage(
                    f"Calculation finished! Molden file available: {os.path.basename(m)}", 6000
                )
                try:
                    self._active_molden_path = m
                    self.load_orbitals_from_molden(m, auto_render=True)
                    if hasattr(self, "_volumetric_dlg") and self._volumetric_dlg:
                        self._volumetric_dlg.load_molden_path(m)
                    loaded_molden = True
                    active_found_molden = m
                except Exception as e:
                    log.warning(f"Could not load orbitals from {m}: {e}")
                break

        # Also search for companion .cube files generated in the working directory
        cube_files = []
        try:
            for s_dir in set(filter(None, [base_dir, os.path.dirname(input_file)])):
                if os.path.isdir(s_dir):
                    for fname in os.listdir(s_dir):
                        if fname.lower().endswith(".cube"):
                            c_full = os.path.join(s_dir, fname)
                            if c_full not in cube_files:
                                cube_files.append(c_full)
        except Exception as e:
            log.debug("Error discovering companion cube files: %s", e)
        self._related_cube_files = cube_files

        # Store comprehensive calculation results bundle for instant 1-click access across all property dialogs
        self._last_calculation_results = {
            "input_file": input_file,
            "out_file": out_path if os.path.isfile(out_path) else None,
            "molden_file": active_found_molden,
            "cube_files": cube_files,
            "base_dir": base_dir,
        }

        # Also check if a companion positron molden file exists alongside electron molden
        for pos_cand in list(reversed(pos_artifacts)) + [
            os.path.join(base_dir, f"{stem}_positrons.molden"),
            os.path.join(base_dir, f"{stem}_hf_positrons.molden"),
            os.path.join(base_dir, f"{stem}_positron.molden"),
            os.path.join(base_dir, f"{stem}_hf_positron.molden"),
            os.path.join(base_dir, f"{stem}.POSITRON.molden"),
        ]:
            if os.path.isfile(pos_cand):
                self._companion_positron_molden_path = pos_cand
                if hasattr(self, "btn_positron_overlay"):
                    self.btn_positron_overlay.setVisible(True)
                break

        # Automatically reveal & switch to the most informative inspector tab
        if hasattr(self, "tabs"):
            if getattr(self, "vibrational_analysis", None) or getattr(self, "_vib_modes", None):
                idx = self.tabs.indexOf(getattr(self, "tab_vibrations", None))
                if idx >= 0:
                    if hasattr(self, "_on_toggle_right_pane"):
                        self._on_toggle_right_pane(True)
                    self.tabs.setCurrentIndex(idx)
            elif loaded_molden:
                idx = self.tabs.indexOf(getattr(self, "tab_orbitals", None))
                if idx >= 0:
                    if hasattr(self, "_on_toggle_right_pane"):
                        self._on_toggle_right_pane(True)
                    self.tabs.setCurrentIndex(idx)

        # 3. Present Publication-Ready Calculation Summary Card
        try:
            res_log = out_path if out_path and os.path.isfile(out_path) else None
            if res_log:
                from .dialog_summary_card import QMSummaryCardDialog
                from .qm_log_parser import parse_qm_logfile

                summary_data = parse_qm_logfile(res_log)
                if summary_data and (summary_data.trajectory_energies or summary_data.symbols):
                    pt_grp = getattr(getattr(self, "_current_sym_res", None), "symbol", "C1")
                    dlg_card = QMSummaryCardDialog(self, summary_data, res_log, point_group=pt_grp)
                    dlg_card.show()
                    dlg_card.raise_()
        except Exception as e:
            log.warning(f"Could not display calculation summary card: {e}", exc_info=True)

    def _on_open_summary_card(self):
        """Open publication-ready 1-page summary card of current or last-loaded QM calculation results."""
        from .dialog_summary_card import QMSummaryCardDialog

        last_qm = getattr(self, "_last_qm_res", None)
        path = getattr(self, "_last_loaded_qm_log_path", "Current Molecule")
        if last_qm:
            pt_grp = getattr(getattr(self, "_current_sym_res", None), "symbol", "C1")
            dlg = QMSummaryCardDialog(self, last_qm, path, point_group=pt_grp)
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
        else:
            self.statusBar().showMessage(
                "No QM calculation log loaded yet. Run a calculation or open an output file.", 3500
            )

    def _on_open_nci_plot_dialog(self):
        """Open 2D Reduced Density Gradient (NCI / RDG) scatter plot dialog."""
        from .dialog_nci_plot import NCIRdgPlotDialog

        molden_path = getattr(self, "_active_molden_path", None)
        if not molden_path:
            last_res = getattr(self, "_last_calculation_results", {})
            if last_res.get("molden_file") and os.path.isfile(last_res["molden_file"]):
                molden_path = last_res["molden_file"]
                self._active_molden_path = molden_path
        if not molden_path:
            # Check last QM log companion
            last_qm = getattr(self, "_last_loaded_qm_log_path", None)
            if last_qm:
                base = os.path.splitext(last_qm)[0]
                for ext in (".molden", ".molden.input", "_electrons.molden"):
                    if os.path.isfile(base + ext):
                        molden_path = base + ext
                        break
        if not molden_path or not os.path.isfile(molden_path):
            molden_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Select Molden File for NCI / RDG Analysis",
                "",
                "Molden Files (*.molden *.molden.input *.molf);;All Files (*)",
            )
        if molden_path and os.path.isfile(molden_path):
            dlg = NCIRdgPlotDialog(self, molden_path=molden_path)
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
        else:
            self.statusBar().showMessage(
                "NCI plot requires an electronic wavefunction (.molden file).", 3500
            )

    # -------------------------------------------------------------------------
    # Quick Molecular Orbital Inspector
    # -------------------------------------------------------------------------
