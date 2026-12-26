"""Molecular orbital loading, symmetry classification, ladder/table controls, and volumetric quick-views for CalculationsMixin."""

import logging
import os
from typing import Any, List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .symmetry import (
    PointGroupResult,
    find_symmetry_operations,
)
from .workers import run_in_background

log = logging.getLogger(__name__)


class CalculationsOrbitalsMixin:
    def load_orbitals_from_molden(self, path: str, auto_render: bool = True) -> bool:
        """Parse Molden file and populate the Molecular Orbitals table."""
        from .volumetric import parse_molden_file

        data = parse_molden_file(path)
        if not data or not data.orbitals:
            return False

        self._active_molden_path = path
        self.set_orbitals_from_data(data, auto_render=auto_render, source_path=path)
        return True

    def set_orbitals_from_data(
        self,
        data: Any,
        homo_idx: Optional[int] = None,
        auto_render: bool = False,
        source_path: Optional[str] = None,
        source_label: Optional[str] = None,
    ):
        """Populate the Molecular Orbitals table and energy diagram from MoldenFileData or QM log."""
        if not data or not getattr(data, "orbitals", None):
            return

        self._active_molden_data = data
        if source_path:
            self._active_molden_path = source_path
        elif not getattr(self, "_active_molden_path", None):
            # Check if a companion molden exists in the same folder as the last loaded QM log
            last_qm = getattr(self, "_last_loaded_qm_log_path", None)
            if last_qm:
                q_dir = os.path.dirname(last_qm)
                q_base = os.path.splitext(os.path.basename(last_qm))[0]
                for cand_ext in (
                    ".molden",
                    "_electrons.molden",
                    "_hf_electrons.molden",
                    ".molden.input",
                ):
                    c_path = os.path.join(q_dir, q_base + cand_ext)
                    if os.path.isfile(c_path):
                        self._active_molden_path = c_path
                        break

        self.table_orbitals.blockSignals(True)
        self.table_orbitals.setRowCount(len(data.orbitals))
        if homo_idx is None:
            for idx, mo in enumerate(data.orbitals):
                if mo.occupancy > 0.05:
                    homo_idx = idx

        for idx, mo in enumerate(data.orbitals):
            item_num = QtWidgets.QTableWidgetItem(str(idx + 1))
            item_num.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

            tag = getattr(mo, "sym", f"MO {idx + 1}")
            tag_color = "#94a3b8"
            if homo_idx is not None:
                if idx == homo_idx:
                    tag = "HOMO"
                    tag_color = "#3b82f6"  # Blue
                elif idx == homo_idx + 1:
                    tag = "LUMO"
                    tag_color = "#a855f7"  # Purple
                elif idx == homo_idx - 1:
                    tag = "HOMO-1"
                elif idx == homo_idx + 2:
                    tag = "LUMO+1"

            item_tag = QtWidgets.QTableWidgetItem(tag)
            item_tag.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            item_tag.setForeground(QtGui.QBrush(QtGui.QColor(tag_color)))
            item_tag.setFont(QtGui.QFont("Monospace", 9, QtGui.QFont.Weight.Bold))

            # Energies: 1 a.u. = 27.211386245988 eV
            ev_val = mo.energy * 27.211386
            item_ev = QtWidgets.QTableWidgetItem(f"{ev_val:+.3f}")
            item_ev.setTextAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )

            item_au = QtWidgets.QTableWidgetItem(f"{mo.energy:+.5f}")
            item_au.setTextAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )

            item_occ = QtWidgets.QTableWidgetItem(f"{mo.occupancy:.1f}")
            item_occ.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

            spin = str(getattr(mo, "spin", "") or "").strip().lower()
            if spin in ("alpha", "a"):
                if not hasattr(self, "_mo_alpha_cnt") or idx == 0:
                    self._mo_alpha_cnt = 0
                    self._mo_beta_cnt = 0
                item_num.setText(f"{self._mo_alpha_cnt}a")
                self._mo_alpha_cnt += 1
            elif spin in ("beta", "b"):
                if not hasattr(self, "_mo_beta_cnt") or idx == 0:
                    self._mo_alpha_cnt = 0
                    self._mo_beta_cnt = 0
                item_num.setText(f"{self._mo_beta_cnt}b")
                self._mo_beta_cnt += 1

            self.table_orbitals.setItem(idx, 0, item_num)
            self.table_orbitals.setItem(idx, 1, item_tag)
            self.table_orbitals.setItem(idx, 2, item_ev)
            self.table_orbitals.setItem(idx, 3, item_au)
            self.table_orbitals.setItem(idx, 4, item_occ)
        self.table_orbitals.blockSignals(False)

        gap_str = ""
        if homo_idx is not None and (homo_idx + 1) < len(data.orbitals):
            e_homo = data.orbitals[homo_idx].energy
            e_lumo = data.orbitals[homo_idx + 1].energy
            gap_au = e_lumo - e_homo
            gap_ev = gap_au * 27.211386
            gap_str = f" | <b>ΔE(HOMO–LUMO) = {gap_ev:.2f} eV</b> ({gap_au:.4f} a.u.)"

        display_name = source_label or (
            os.path.basename(source_path) if source_path else "Calculation Orbitals"
        )
        if hasattr(self, "lbl_mo_status") and self.lbl_mo_status:
            self.lbl_mo_status.setText(
                f"<b>{display_name}</b>: {len(data.orbitals)} MOs loaded. "
                + (f"HOMO is MO #{homo_idx + 1}{gap_str}" if homo_idx is not None else "")
            )

        path = source_path or getattr(self, "_active_molden_path", "") or ""

        # Auto-detect companion positron/electron Molden files in the same directory
        self._companion_positron_molden_path = None
        base_dir = os.path.dirname(path) if path else ""
        fname = os.path.basename(path) if path else ""
        pos_candidates = []
        elec_candidates = []
        if "_electrons" in fname:
            pos_candidates.append(os.path.join(base_dir, fname.replace("_electrons", "_positrons")))
            pos_candidates.append(os.path.join(base_dir, fname.replace("_electrons", "_positron")))
        if "_positrons" in fname:
            elec_candidates.append(
                os.path.join(base_dir, fname.replace("_positrons", "_electrons"))
            )
        elif "_positron" in fname:
            elec_candidates.append(os.path.join(base_dir, fname.replace("_positron", "_electrons")))
        if ".E-ALPHA" in fname:
            pos_candidates.append(os.path.join(base_dir, fname.replace(".E-ALPHA", ".POSITRON")))
        if ".POSITRON" in fname:
            elec_candidates.append(os.path.join(base_dir, fname.replace(".POSITRON", ".E-ALPHA")))
        stem = os.path.splitext(fname)[0]
        pos_candidates.extend(
            [
                os.path.join(base_dir, f"{stem}_positrons.molden"),
                os.path.join(base_dir, f"{stem}_hf_positrons.molden"),
                os.path.join(base_dir, f"{stem}_positron.molden"),
                os.path.join(base_dir, f"{stem}_hf_positron.molden"),
                os.path.join(base_dir, f"{stem}.POSITRON.molden"),
            ]
        )
        # Also include any positron molden discovered in _related_molden_files from multi-stage .out logs
        for rel in getattr(self, "_related_molden_files", []):
            if "positron" in os.path.basename(rel).lower():
                pos_candidates.append(rel)

        for pc in pos_candidates:
            if os.path.isfile(pc) and os.path.abspath(pc) != os.path.abspath(path):
                self._companion_positron_molden_path = pc
                break

        if hasattr(self, "btn_positron_overlay"):
            self.btn_positron_overlay.setVisible(bool(self._companion_positron_molden_path))

        # Populate the MO Source Switcher dropdown (Electrons vs Positrons / Multi-Stage Molden files)
        if hasattr(self, "combo_mo_file_source"):
            related = []
            for p_cand in (
                [path]
                + elec_candidates
                + pos_candidates
                + list(getattr(self, "_related_molden_files", []))
            ):
                if p_cand and os.path.isfile(p_cand):
                    abs_p = os.path.abspath(p_cand)
                    if all(os.path.abspath(x) != abs_p for x in related):
                        related.append(p_cand)
            self.combo_mo_file_source.blockSignals(True)
            self.combo_mo_file_source.clear()
            for r_path in related:
                bname = os.path.basename(r_path)
                if "positron" in bname.lower():
                    lbl = f"⚛️ Positron MOs ({bname})"
                elif "electron" in bname.lower() or ".e-alpha" in bname.lower():
                    lbl = f"⚡ Electron MOs ({bname})"
                else:
                    lbl = f"📄 {bname}"
                self.combo_mo_file_source.addItem(lbl, r_path)
                if os.path.abspath(r_path) == os.path.abspath(path):
                    self.combo_mo_file_source.setCurrentIndex(self.combo_mo_file_source.count() - 1)
            self.combo_mo_file_source.setVisible(len(related) > 1)
            self.combo_mo_file_source.blockSignals(False)

        if hasattr(self, "mo_ladder_widget"):
            self.mo_ladder_widget.set_orbitals(data.orbitals, homo_idx=homo_idx)
        if hasattr(self, "dos_widget"):
            self.dos_widget.set_orbitals(data.orbitals, homo_idx=homo_idx)

        # Update HOMO-LUMO Gap Summary Badge (Chemcraft style) with Electronic Term Symbol
        if hasattr(self, "lbl_mo_gap_badge"):
            if homo_idx is not None and 0 <= homo_idx < len(data.orbitals) - 1:
                e_homo = float(data.orbitals[homo_idx].energy) * 27.211386
                e_lumo = float(data.orbitals[homo_idx + 1].energy) * 27.211386
                gap_ev = e_lumo - e_homo
                gap_kcal = gap_ev * 23.0605
                hardness = gap_ev / 2.0
                mu_chem = (e_homo + e_lumo) / 2.0

                # Compute electronic term symbol from point group and MO occupancies
                term_str = ""
                try:
                    from .symmetry import determine_electronic_term_symbol, find_symmetry_operations

                    pt_grp = "C1"
                    coords_to_use = getattr(data, "coords", None)
                    symbols_to_use = getattr(data, "symbols", None)
                    if coords_to_use is None or len(coords_to_use) == 0:
                        coords_to_use = self.coords
                        symbols_to_use = self.symbols
                    if (
                        symbols_to_use is not None
                        and len(symbols_to_use) > 0
                        and len(coords_to_use) == len(symbols_to_use)
                    ):
                        pg_res = find_symmetry_operations(
                            symbols_to_use, coords_to_use, tolerance=0.1
                        )
                        if pg_res:
                            pt_grp = pg_res.symbol
                    term = determine_electronic_term_symbol(pt_grp, data.orbitals)
                    if term:
                        term_str = f"  |  <b>State: {term}</b> ({pt_grp})"
                except Exception as e:
                    log.debug("Failed determining electronic term symbol: %s", e)

                self.lbl_mo_gap_badge.setText(
                    f"⚡ HOMO: {e_homo:+.2f} eV  |  LUMO: {e_lumo:+.2f} eV  |  "
                    f"ΔE_gap = {gap_ev:.2f} eV ({gap_kcal:.1f} kcal/mol)  |  "
                    f"Hardness (η): {hardness:.2f} eV  |  μ: {mu_chem:+.2f} eV{term_str}"
                )
                self.lbl_mo_gap_badge.setVisible(True)
            else:
                self.lbl_mo_gap_badge.setVisible(False)

        # Apply point group symmetry labels to orbitals if symmetry is detected or selected
        if hasattr(self, "_update_orbital_symmetries"):
            self._update_orbital_symmetries(getattr(self, "_current_sym_res", None))

        # Select HOMO by default if found
        if homo_idx is not None:
            if auto_render:
                self.table_orbitals.selectRow(homo_idx)
            else:
                self.table_orbitals.blockSignals(True)
                self.table_orbitals.selectRow(homo_idx)
                self.table_orbitals.blockSignals(False)
                if hasattr(self, "mo_ladder_widget"):
                    self.mo_ladder_widget.set_selected_orbital(homo_idx)

    def _update_orbital_symmetries(self, sym_res: Optional[PointGroupResult] = None):
        """Classify loaded MOs under `sym_res` (or auto-detected symmetry) and update the Orbitals table & ladder."""
        data = getattr(self, "_active_molden_data", None)
        if not data or not getattr(data, "orbitals", None):
            return

        if sym_res is None and getattr(self, "zatoms", None) and len(self.zatoms) > 0:
            try:
                tol = self.spin_sym_tol.value() if hasattr(self, "spin_sym_tol") else 0.15
                symbols = [a.symbol for a in self.zatoms]
                sym_res = find_symmetry_operations(symbols, self.coords, tolerance=tol)
            except Exception:
                sym_res = None

        if sym_res is None:
            return

        irreps: List[str] = []
        molden_path = getattr(self, "_active_molden_path", None)
        if molden_path and os.path.isfile(str(molden_path)):
            try:
                from .volumetric import classify_molden_orbitals_irreps

                irreps = classify_molden_orbitals_irreps(
                    str(molden_path), sym_res, coords_ang=getattr(self, "coords", None)
                )
            except Exception:
                log.debug("Failed classifying MO irreps", exc_info=True)
        elif sym_res.symbol == "C1" or sym_res.order <= 1:
            irreps = ["A"] * len(data.orbitals)

        if not irreps or len(irreps) < len(data.orbitals):
            return

        homo_idx = None
        for idx, mo in enumerate(data.orbitals):
            if getattr(mo, "occupancy", 0.0) > 0.05:
                homo_idx = idx
            if irreps[idx] and irreps[idx] != "-":
                mo.sym = irreps[idx]

        if hasattr(self, "table_orbitals"):
            self.table_orbitals.blockSignals(True)
            for idx, mo in enumerate(data.orbitals):
                irr = irreps[idx]
                base_tag = irr if (irr and irr != "-") else getattr(mo, "sym", f"MO {idx + 1}")
                if homo_idx is not None:
                    if idx == homo_idx:
                        tag = f"HOMO ({irr})" if irr and irr != "-" else "HOMO"
                    elif idx == homo_idx + 1:
                        tag = f"LUMO ({irr})" if irr and irr != "-" else "LUMO"
                    elif idx == homo_idx - 1:
                        tag = f"HOMO-1 ({irr})" if irr and irr != "-" else "HOMO-1"
                    elif idx == homo_idx + 2:
                        tag = f"LUMO+1 ({irr})" if irr and irr != "-" else "LUMO+1"
                    else:
                        tag = base_tag
                else:
                    tag = base_tag
                item_tag = self.table_orbitals.item(idx, 1)
                if item_tag is not None:
                    item_tag.setText(tag)
            self.table_orbitals.blockSignals(False)

        if hasattr(self, "mo_ladder_widget"):
            self.mo_ladder_widget.set_orbitals(data.orbitals, homo_idx=homo_idx)

        if (
            hasattr(self, "lbl_mo_gap_badge")
            and homo_idx is not None
            and 0 <= homo_idx < len(data.orbitals) - 1
        ):
            try:
                from .symmetry import determine_electronic_term_symbol

                e_homo = float(data.orbitals[homo_idx].energy) * 27.211386
                e_lumo = float(data.orbitals[homo_idx + 1].energy) * 27.211386
                gap_ev = e_lumo - e_homo
                gap_kcal = gap_ev * 23.0605
                hardness = gap_ev / 2.0
                mu_chem = (e_homo + e_lumo) / 2.0
                term = determine_electronic_term_symbol(sym_res.symbol, data.orbitals)
                term_str = (
                    f"  |  <b>State: {term}</b> ({sym_res.symbol})"
                    if term
                    else f"  |  <b>Symmetry: {sym_res.symbol}</b>"
                )
                self.lbl_mo_gap_badge.setText(
                    f"⚡ HOMO: {e_homo:+.2f} eV  |  LUMO: {e_lumo:+.2f} eV  |  "
                    f"ΔE_gap = {gap_ev:.2f} eV ({gap_kcal:.1f} kcal/mol)  |  "
                    f"Hardness (η): {hardness:.2f} eV  |  μ: {mu_chem:+.2f} eV{term_str}"
                )
            except Exception:
                logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

    def _on_mo_source_combo_changed(self, idx: int):
        if not hasattr(self, "combo_mo_file_source") or idx < 0:
            return
        target_path = self.combo_mo_file_source.itemData(idx)
        if (
            target_path
            and os.path.isfile(target_path)
            and os.path.abspath(target_path)
            != os.path.abspath(getattr(self, "_active_molden_path", ""))
        ):
            self.load_orbitals_from_molden(target_path, auto_render=True)
            if (
                hasattr(self, "_volumetric_dlg")
                and self._volumetric_dlg
                and self._volumetric_dlg.isVisible()
            ):
                self._volumetric_dlg.load_molden_path(target_path)

    def _on_mo_row_clicked(self, row: int):
        """Ensure clicking an already-selected MO row still plots the orbital if not yet rendered."""
        if row < 0 or not hasattr(self, "table_orbitals") or row >= self.table_orbitals.rowCount():
            return
        cur_rendered = getattr(self, "_current_rendered_mo_index", None)
        has_surf = bool(getattr(self.viewer, "active_isosurfaces", None))
        if cur_rendered != row or not has_surf:
            self._on_mo_table_selected()

    def _on_mo_ladder_clicked(self, idx: int):
        """Select and render the clicked orbital from the MO Energy Ladder diagram."""
        if idx < 0 or not hasattr(self, "table_orbitals") or idx >= self.table_orbitals.rowCount():
            return
        was_selected = self.table_orbitals.currentRow() == idx
        self.table_orbitals.selectRow(idx)
        if was_selected:
            self._on_mo_table_selected()

    def _on_mo_table_selected(self):
        selected = self.table_orbitals.selectedItems()
        if not selected:
            return
        row = self.table_orbitals.row(selected[0])
        if hasattr(self, "mo_ladder_widget"):
            self.mo_ladder_widget.set_selected_orbital(row)
        if getattr(self, "_active_molden_path", None) and os.path.isfile(self._active_molden_path):
            try:
                from .volumetric import compute_molden_mo_atom_contributions

                comp_str = compute_molden_mo_atom_contributions(self._active_molden_path, row)
                if comp_str and hasattr(self, "lbl_mo_status"):
                    mo_type = (
                        self.table_orbitals.item(row, 1).text()
                        if self.table_orbitals.item(row, 1)
                        else f"MO #{row + 1}"
                    )
                    self.lbl_mo_status.setText(
                        f"🧬 <b>MO #{row + 1} ({mo_type}) Composition:</b> {comp_str}"
                    )
            except Exception as e:
                log.debug("Failed computing MO atom contributions: %s", e)
        self._render_mo_orbital(row)

    def _render_mo_orbital(self, mo_index: int):
        from .volumetric import evaluate_molden_orbital_grid, generate_orbital_surfaces

        has_molden = bool(
            getattr(self, "_active_molden_path", None) and os.path.isfile(self._active_molden_path)
        )
        if not has_molden:
            # Built-in Semiempirical Tight-Binding MO evaluation (zero external dependencies)
            if not getattr(self, "zatoms", None) or len(self.zatoms) == 0:
                return
            from .semiempirical import evaluate_semiempirical_orbital_grid

            isovalue = self.spin_quick_iso.value() if hasattr(self, "spin_quick_iso") else 0.030
            opacity = (
                (self.slider_quick_opacity.value() / 100.0)
                if hasattr(self, "slider_quick_opacity")
                else 0.80
            )
            n_pts = (
                int(self.combo_quick_grid.currentData() or 36)
                if hasattr(self, "combo_quick_grid")
                else 36
            )
            symbols = [a.symbol for a in self.zatoms]
            coords = np.array(self.coords, dtype=np.float64, copy=True)
            qm_props = getattr(self, "_semiempirical_qm_props", None)
            vol = evaluate_semiempirical_orbital_grid(
                symbols,
                coords,
                orbital_index=mo_index,
                nx=n_pts,
                ny=n_pts,
                nz=n_pts,
                qm_props=qm_props,
            )
            if vol is None:
                return
            max_abs = float(np.max(np.abs(vol.grid_data)))
            eff_iso = (
                isovalue if (isovalue < max_abs and max_abs > 1e-5) else round(max_abs * 0.45, 4)
            )
            pos_c, neg_c = self._get_mo_phase_colors()
            meshes = generate_orbital_surfaces(
                vol, isovalue=max(1e-4, eff_iso), pos_color=pos_c, neg_color=neg_c
            )
            self._current_rendered_mo_vol = vol
            self._current_rendered_mo_index = mo_index
            if meshes:
                self.viewer.active_isosurfaces = meshes
                self.viewer.surface_opacity = opacity
                self.viewer.update()
                self.statusBar().showMessage(
                    f"Rendered Instant Semiempirical MO #{mo_index + 1} (Isovalue={eff_iso:.4f})",
                    4000,
                )
            return

        isovalue = self.spin_quick_iso.value() if hasattr(self, "spin_quick_iso") else 0.030
        opacity = (
            (self.slider_quick_opacity.value() / 100.0)
            if hasattr(self, "slider_quick_opacity")
            else 0.80
        )
        n_pts = (
            int(self.combo_quick_grid.currentData() or 40)
            if hasattr(self, "combo_quick_grid")
            else 40
        )
        margin_b = (
            float(self.spin_quick_margin.value()) if hasattr(self, "spin_quick_margin") else 5.5
        )

        molden_path = self._active_molden_path
        self.statusBar().showMessage(
            f"Computing 3D orbital mesh for MO #{mo_index + 1} ({n_pts}³ grid, margin {margin_b:.1f} a₀)...",
            3000,
        )

        def _compute():
            vol = evaluate_molden_orbital_grid(
                molden_path,
                orbital_index=mo_index,
                nx=n_pts,
                ny=n_pts,
                nz=n_pts,
                margin_bohr=margin_b,
            )
            if not vol:
                return [], isovalue, None
            max_abs = float(np.max(np.abs(vol.grid_data)))
            eff_iso = isovalue
            # Only auto-clamp if user has not explicitly set a smaller isovalue or if eff_iso is out of range
            if eff_iso >= max_abs and max_abs > 1e-5:
                eff_iso = round(max_abs * 0.45, 4)
            is_pos_file = "positron" in os.path.basename(molden_path).lower()
            if is_pos_file:
                pos_c, neg_c = (0.95, 0.72, 0.12), (0.16, 0.78, 0.44)
            else:
                pos_c, neg_c = self._get_mo_phase_colors()
            meshes = generate_orbital_surfaces(
                vol, isovalue=eff_iso, pos_color=pos_c, neg_color=neg_c
            )
            return meshes, eff_iso, vol

        def _on_done(res_tuple):
            meshes, eff_iso, vol = res_tuple
            if vol is None:
                self.statusBar().showMessage(
                    f"Could not evaluate 3D grid for MO #{mo_index + 1} from {os.path.basename(molden_path)} (missing [GTO] basis or incompatible Molden format).",
                    5000,
                )
                return
            if vol:
                self._current_rendered_mo_vol = vol
                self._current_rendered_mo_index = mo_index
                max_abs = float(np.max(np.abs(vol.grid_data)))
                # Dynamically set max slider and spin range to match orbital density
                if hasattr(self, "spin_quick_iso"):
                    self.spin_quick_iso.blockSignals(True)
                    self.spin_quick_iso.setMaximum(max(0.5, round(max_abs * 1.2, 3)))
                    self.spin_quick_iso.setValue(eff_iso)
                    self.spin_quick_iso.blockSignals(False)
                if hasattr(self, "slider_quick_iso"):
                    self.slider_quick_iso.blockSignals(True)
                    s_max = max(100, int(round(max_abs * 1200)))
                    self.slider_quick_iso.setMaximum(s_max)
                    self.slider_quick_iso.setValue(int(round(eff_iso * 1000)))
                    self.slider_quick_iso.blockSignals(False)

            if meshes:
                self.viewer.active_isosurfaces = meshes
                self.viewer.surface_opacity = opacity
                self.viewer.update()
                self.statusBar().showMessage(
                    f"Rendered MO #{mo_index + 1} (Isovalue={eff_iso:.4f})", 4000
                )

        def _on_error(e):
            log.warning(f"Error computing MO #{mo_index + 1}: {e}")

        run_in_background(
            self,
            "Rendering Orbital",
            f"Computing 3D GTO grid for MO #{mo_index + 1}...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_load_orbitals_prompt(self):
        """Prompt user to open any calculation file (.molden, .out, .log, .cube) to populate MOs and energy ladder."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load Molecular Orbitals & Energy Diagram",
            getattr(self, "_last_opened_dir", ""),
            "Calculation & Orbital Files (*.molden *.molden.input *.molf *.out *.log *.cube *.gbw);;"
            "Molden Files (*.molden *.molden.input *.molf);;"
            "QM Output Logs (*.out *.log);;"
            "Gaussian Cubes (*.cube);;"
            "All Files (*)",
        )
        if not path:
            return

        low = path.lower()
        if low.endswith((".molden", ".molden.input", ".molf", ".gbw")):
            self.load_orbitals_from_molden(path, auto_render=False)
            self._remember_file(path)
        elif low.endswith((".out", ".log")):
            if hasattr(self, "_load_qm_log_path"):
                self._load_qm_log_path(path)
        elif low.endswith(".cube"):
            self._load_cube_path(path)

        idx = self.tabs.indexOf(getattr(self, "tab_orbitals", None))
        if idx >= 0:
            if hasattr(self, "_on_toggle_right_pane"):
                self._on_toggle_right_pane(True)
            self.tabs.setCurrentIndex(idx)

    def _on_quick_view_homo(self):
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_homo()

    def _on_quick_view_lumo(self):
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_lumo()

    def _on_quick_view_homo_lumo_duality(self):
        """1-Click Dual Frontier Overlay: Simultaneously render HOMO and LUMO in complementary colors."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_homo_lumo_duality()

    def _on_quick_view_electron_density(self):
        """1-Click Total Electron Density ρ(r) evaluation and 3D rendering."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_electron_density()

    def _on_quick_view_density_colormap(self):
        """1-Click 3D Density Color Map (Slice Plane) from active Molden file."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_density_colormap()

    def _on_update_quick_density_colormap(self):
        """Live re-slice the cached density grid with updated colormap/plane/offset/log."""
        from .controllers import OrbitalController

        OrbitalController(self).update_quick_density_colormap()

    def _on_quick_view_density_2d(self):
        """Open 2D Density Contour Map dialog pre-selected to Electron Density."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_density_2d()

    def _on_quick_view_spin_density(self):
        """1-Click Open-Shell Spin Density (rho_alpha - rho_beta) evaluation and 3D rendering."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_spin_density()

    def _on_quick_view_esp_map(self):
        """1-Click Electrostatic Potential (ESP) mapped onto Total Electron Density isosurface."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_esp_map()

    def _on_localize_orbitals(self, method: str = "pipek-mezey"):
        """1-Click PySCF orbital localization (Pipek-Mezey or Foster-Boys) from the active Molden file."""
        from .controllers import OrbitalController

        OrbitalController(self).localize_orbitals(method=method)

    def _on_restore_canonical_orbitals(self):
        """Restore the original canonical delocalized MOs after viewing Localized Molecular Orbitals."""
        from .controllers import OrbitalController

        OrbitalController(self).restore_canonical_orbitals()

    def _on_clear_orbital_surface(self):
        from .controllers import OrbitalController

        OrbitalController(self).clear_orbital_surface()

    def _on_overlay_positron_orbital(self):
        """Evaluate the companion positron ground-state orbital and overlay it (gold/green) onto the 3D viewport."""
        from .controllers import OrbitalController

        OrbitalController(self).overlay_positron_orbital()

    def _on_overlay_positron_density(self):
        """Evaluate companion positron density ρ₊ and overlay it (gold) onto the 3D viewport."""
        from .controllers import OrbitalController

        OrbitalController(self).overlay_positron_density()

    def _on_view_annihilation_density(self):
        """Evaluate shared-grid electron-positron annihilation density ρ₋·ρ₊."""
        from .controllers import OrbitalController

        OrbitalController(self).quick_view_annihilation_density()

    def _on_quick_slider_iso_changed(self, val: int):
        iso = val / 1000.0
        if hasattr(self, "spin_quick_iso"):
            self.spin_quick_iso.blockSignals(True)
            self.spin_quick_iso.setValue(iso)
            self.spin_quick_iso.blockSignals(False)
        self._remesh_current_mo(iso)

    def _on_quick_spin_iso_changed(self, val: float):
        if hasattr(self, "slider_quick_iso"):
            self.slider_quick_iso.blockSignals(True)
            self.slider_quick_iso.setValue(int(round(val * 1000.0)))
            self.slider_quick_iso.blockSignals(False)
        self._remesh_current_mo(val)

    def _get_mo_phase_colors(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        from .controllers import OrbitalController

        return OrbitalController(self).get_mo_phase_colors()

    def _remesh_current_mo(self, iso: float):
        """Fast Marching Cubes remeshing using cached 3D grid data if available."""
        from .controllers import OrbitalController

        OrbitalController(self).remesh_current_mo(iso)

    def _on_quick_iso_changed(self, val: float):
        self._on_quick_spin_iso_changed(val)

    def _on_quick_grid_or_margin_changed(self, *_args):
        """Re-evaluate the active MO on the 3D grid when Grid Resolution or Plot Box Size changes."""
        mo_idx = getattr(self, "_current_rendered_mo_index", None)
        if mo_idx is None and hasattr(self, "table_orbitals"):
            selected = self.table_orbitals.selectedItems()
            if selected:
                mo_idx = self.table_orbitals.row(selected[0])
        if mo_idx is not None and mo_idx >= 0:
            self._render_mo_orbital(mo_idx)

    def _on_quick_opacity_changed(self, val: int):
        self.viewer.surface_opacity = val / 100.0
        self.viewer.update()

    def _on_open_orbital_snapshot_gallery(self):
        """Open the Orbital Snapshot & Gallery dialog to batch capture all or selected orbitals."""
        from .controllers import OrbitalController

        OrbitalController(self).open_orbital_snapshot_gallery()

    def _on_open_benchmark_dialog(self):
        """Open Cross-Engine Benchmark & Calculation Comparison dialog (Ctrl+Shift+M)."""
        from .dialog_benchmark import BenchmarkComparisonDialog

        initial_files = []
        last_log = getattr(self, "_last_loaded_qm_log_path", None)
        if last_log and os.path.isfile(last_log):
            initial_files.append(last_log)

        dlg = BenchmarkComparisonDialog(parent=self, initial_files=initial_files)

        def _on_structure_selected(syms, coords, label):
            from .zmatrix import cartesian_to_zmatrix

            zatoms = cartesian_to_zmatrix(syms, coords)
            self.set_molecule_from_zatoms(zatoms)
            self.statusBar().showMessage(f"Loaded benchmark structure: {label}", 4000)

        dlg.structure_selected.connect(_on_structure_selected)
        dlg.exec()

    def _on_open_reaction_thermo_dialog(self):
        """Open Reaction Thermochemistry & Eyring Kinetics Workbench (Alt+Shift+R)."""
        from .dialog_reaction_thermo import ReactionThermoDialog

        dlg = ReactionThermoDialog(parent=self)
        last_log = getattr(self, "_last_loaded_qm_log_path", None)
        if last_log and os.path.isfile(last_log):
            from .thermochemistry import extract_species_from_log_file

            try:
                sp = extract_species_from_log_file(last_log, role="reactant")
                dlg.species.append(sp)
                dlg._refresh_table()
                dlg._recalculate()
            except Exception:
                logging.getLogger(__name__).debug("Ignored exception", exc_info=True)
        dlg.exec()

    def _on_open_nbo_dialog(self):
        """Open NBO Donor-Acceptor Perturbation Visualizer (Ctrl+Shift+N)."""
        from .dialog_nbo import NBODonorAcceptorDialog

        last_log = getattr(self, "_last_loaded_qm_log_path", None)
        sel_atoms = getattr(self, "selected_atoms", [])

        dlg = NBODonorAcceptorDialog(
            parent=self,
            log_filepath_or_text=last_log,
            is_path=True,
            selected_atoms=sel_atoms,
        )

        def _on_interaction_highlighted(d_atoms, a_atoms, e2, label):
            all_involved = list(set(d_atoms + a_atoms))
            if hasattr(self, "viewer") and hasattr(self.viewer, "set_selected_atoms"):
                self.viewer.set_selected_atoms(all_involved)
            self.statusBar().showMessage(f"NBO Interaction: {label}", 5000)

        dlg.interaction_highlighted.connect(_on_interaction_highlighted)
        dlg.exec()

    def _on_open_nbo_network_dialog(self):
        """Open interactive NBO E(2) Network & Chord Graph dialog."""
        from .dialog_nbo import NBODonorAcceptorDialog
        from .dialog_nbo_network import NBONetworkDialog

        last_log = getattr(self, "_last_loaded_qm_log_path", None)
        nbo_dlg = NBODonorAcceptorDialog(parent=self, log_filepath_or_text=last_log, is_path=True)
        interactions = nbo_dlg.all_interactions

        if not interactions:
            QtWidgets.QMessageBox.information(
                self,
                "NBO Network",
                "No NBO Second-Order Perturbation data found in current log.\n"
                "Please open a Gaussian or ORCA log calculated with POP=NBO.",
            )
            return

        dlg = NBONetworkDialog(parent=self, interactions=interactions)
        dlg.exec()

    def _on_quick_in_memory_pyscf_dft(self, method: str = "b3lyp", basis: str = "def2-svp"):
        """Fast in-process PySCF DFT / HF calculation directly in RAM with zero temporary file pollution."""
        if len(self.zatoms) == 0:
            QtWidgets.QMessageBox.information(
                self, "Quick DFT (PySCF)", "Please build or load a molecule first."
            )
            return

        try:
            import pyscf
            from pyscf import dft, gto, scf
            from pyscf.tools import molden
        except ImportError:
            QtWidgets.QMessageBox.warning(
                self,
                "PySCF Missing",
                "PySCF is not installed in the active environment.\nRun: pip install pyscf",
            )
            return

        symbols = [a.symbol for a in self.zatoms]
        coords = np.array(self.coords, copy=True)
        atom_spec = "; ".join(f"{s} {c[0]} {c[1]} {c[2]}" for s, c in zip(symbols, coords))

        import tempfile

        from .workers import run_in_background

        def _worker():
            mol = gto.M(atom=atom_spec, basis=basis, verbose=0)
            if method.lower() == "hf":
                mf = scf.RHF(mol).run()
            else:
                mf = dft.RKS(mol, xc=method).run()

            with tempfile.NamedTemporaryFile("w", suffix=".molden", delete=False) as f:
                molden.from_scf(mf, f.name)
                mpath = f.name

            from .volumetric import parse_molden_file

            mdata = parse_molden_file(mpath)
            try:
                os.unlink(mpath)
            except Exception:
                logging.getLogger(__name__).debug("Ignored exception", exc_info=True)
            return mf, mdata

        def _on_done(result):
            mf, mdata = result
            if mdata and mdata.orbitals:
                self.set_orbitals_from_data(
                    mdata,
                    auto_render=True,
                    source_label=f"In-Memory PySCF ({method.upper()}/{basis})",
                )
                e_ha = float(mf.e_tot)
                self.statusBar().showMessage(
                    f"✔ PySCF {method.upper()}/{basis} complete! E = {e_ha:.8f} Ha | Converged: {mf.converged}",
                    6000,
                )

        def _on_error(err):
            QtWidgets.QMessageBox.critical(
                self, "PySCF DFT Error", f"In-memory DFT calculation failed:\n{err}"
            )

        run_in_background(
            self,
            "Quick PySCF DFT",
            f"Solving {method.upper()}/{basis} in-process ({len(symbols)} atoms)...",
            _worker,
            _on_done,
            _on_error,
        )

    def _on_open_script_runner(self):
        """Open custom Python Script and Plugin Runner dialog (Ctrl+Shift+Y)."""
        from .plugins import PythonScriptRunnerDialog

        dlg = PythonScriptRunnerDialog(self)
        dlg.exec()

    def _on_open_addons_manager(self):
        """Open in-app scientific backend and extensions manager."""
        from .dialog_addons import ExtensionManagerDialog

        dlg = ExtensionManagerDialog(self)
        dlg.exec()

    def _on_open_sample_gallery(self):
        """Open curated chemistry sample and tutorial gallery dialog."""
        from .dialog_samples import SampleGalleryDialog

        dlg = SampleGalleryDialog(self)
        dlg.sample_selected.connect(self._load_sample_xyz_string)
        dlg.exec()

    def _load_sample_xyz_string(self, xyz_text: str):
        """Parse raw XYZ text and load it into the active molecule canvas."""
        lines = [line.strip() for line in xyz_text.strip().splitlines() if line.strip()]
        if not lines:
            return
        try:
            # Skip atom count and comment line if present
            start_idx = 0
            if lines[0].isdigit():
                start_idx = 2
            symbols = []
            coords = []
            for line in lines[start_idx:]:
                parts = line.split()
                if len(parts) >= 4:
                    symbols.append(parts[0])
                    coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if symbols:
                from .zmatrix import cartesian_to_zmatrix

                exact = np.array(coords, dtype=np.float64)
                zatoms = cartesian_to_zmatrix(symbols, exact)
                self.set_molecule_from_zatoms(zatoms, exact_coords=exact)
                self.statusBar().showMessage(
                    f"✔ Successfully loaded {len(symbols)} atoms from Sample Gallery.", 5000
                )
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "Load Error", f"Failed to parse sample geometry:\n{e}"
            )

    def _on_open_fmo_alignment(self):
        """Open Frontier Molecular Orbital (FMO) Alignment dialog."""
        from .dialog_fmo_alignment import FMOAlignmentDialog

        # Extract active molecule's HOMO/LUMO if available
        homo_a = -5.80
        lumo_a = -1.20
        name_a = "Active Molecule"

        res = getattr(self, "_last_qm_res", None) or getattr(self, "_last_qm_result", None)
        if res:
            if getattr(res, "homo_ev", None) is not None:
                homo_a = float(res.homo_ev)
            if getattr(res, "lumo_ev", None) is not None:
                lumo_a = float(res.lumo_ev)
        elif len(self.zatoms) > 0:
            name_a = f"{self.zatoms[0].symbol}-System"

        dlg = FMOAlignmentDialog(
            parent=self,
            sys1_name=name_a,
            sys1_homo=homo_a,
            sys1_lumo=lumo_a,
        )
        dlg.exec()

    def _on_open_citations_dialog(self):
        """Open automated BibTeX citation and computational methods dialog."""
        from .dialog_citations import CitationDialog

        dlg = CitationDialog(self)
        dlg.exec()

    def _on_open_cdft_workbench(self):
        """Open Conceptual DFT (CDFT) & Fukui Reactivity Workbench (Ctrl+Shift+F)."""
        from .dialog_cdft import CDFTWorkbenchDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords

        homo_val = -6.20
        lumo_val = -1.40
        res = getattr(self, "_last_qm_res", None) or getattr(self, "_last_qm_result", None)
        if res:
            if getattr(res, "homo_ev", None) is not None:
                homo_val = float(res.homo_ev)
            if getattr(res, "lumo_ev", None) is not None:
                lumo_val = float(res.lumo_ev)

        dlg = CDFTWorkbenchDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            homo_ev=homo_val,
            lumo_ev=lumo_val,
        )

        def _on_apply_dual(syms, dual_vals):
            # Map dual descriptor values into custom_charges for viewport rendering
            if hasattr(self, "viewer"):
                self.viewer.custom_charges = np.array(dual_vals, copy=True)
                self.viewer.show_charges = True
                self.viewer.update()
                if hasattr(self, "chk_charges"):
                    self.chk_charges.blockSignals(True)
                    self.chk_charges.setChecked(True)
                    self.chk_charges.blockSignals(False)
            self.statusBar().showMessage("Applied CDFT Dual Descriptor (Δf) to 3D Viewport", 4000)

        dlg.apply_dual_descriptor_to_viewer.connect(_on_apply_dual)
        dlg.exec()

    def _on_open_ramachandran_2d(self):
        """Open 2D Dihedral Conformational Landscape (Ramachandran PES) dialog."""
        from .dialog_ramachandran_2d import Ramachandran2DScanDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        bonds = getattr(self.viewer, "bonds", [])

        dlg = Ramachandran2DScanDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            bonds=bonds,
        )
        dlg.exec()

    def _on_open_solvation_dialog(self):
        """Open Continuum Solvation Free Energy (SMD / PCM / CPCM) dialog."""
        from .dialog_solvation import SolvationDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        dipole_val = None
        charges = getattr(self.viewer, "custom_charges", None)

        res = getattr(self, "_last_qm_res", None) or getattr(self, "_last_qm_result", None)
        if res and getattr(res, "dipole_debye", None) is not None:
            dipole_val = float(res.dipole_debye)

        dlg = SolvationDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            dipole_debye=dipole_val,
            partial_charges=charges,
        )
        dlg.exec()

    def _on_open_sterics_dialog(self):
        """Open Catalysis Sterics: Buried Volume (%V_bur) & Sterimol dialog."""
        from .dialog_sterics import StericsDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        sel = list(getattr(self.viewer, "multi_selected", [])) if getattr(self, "viewer", None) else []
        dlg = StericsDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            selected_atoms=sel,
            viewer=getattr(self, "viewer", None),
        )
        dlg.exec()

    def _on_open_marcus_dialog(self):
        """Open Marcus Theory Electron Transfer & Photoredox workbench dialog."""
        from .dialog_marcus import MarcusElectronTransferDialog

        dlg = MarcusElectronTransferDialog(parent=self)
        dlg.exec()

    def _on_open_spin_diagnostics(self):
        """Open Open-Shell Spin Diagnostics & Yamaguchi Projection dialog."""
        from .dialog_spin_diagnostics import SpinContaminationDialog

        dlg = SpinContaminationDialog(parent=self)
        dlg.exec()

    def _on_open_redox_dialog(self):
        """Open Electrochemical Redox Potentials & Born-Haber Cycle dialog."""
        from .dialog_redox_potentials import RedoxPotentialsDialog

        dlg = RedoxPotentialsDialog(parent=self)
        dlg.exec()

    def _on_open_mecp_dialog(self):
        """Open Minimum Energy Crossing Point (MECP) & Spin-Inversion Explorer dialog."""
        from .dialog_mecp import MECPExplorerDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        dlg = MECPExplorerDialog(parent=self, symbols=symbols, coords=coords)
        dlg.crossing_selected.connect(self._on_mecp_geometry_adopted)
        dlg.exec()

    def _on_mecp_geometry_adopted(self, symbols: list, coords: np.ndarray):
        """Handle adopting MECP seam geometry into viewer and editor."""
        self.coords = np.array(coords, copy=True)
        if hasattr(self, "viewer") and hasattr(self.viewer, "coords"):
            self.viewer.coords = np.array(coords, copy=True)
            self.viewer.compute_bonds()
            self.viewer.update()
        self.statusBar().showMessage("Adopted MECP seam crossing geometry.", 4000)

    def _on_open_eda_dialog(self):
        """Open Energy Decomposition Analysis (EDA / SAPT / ALMO) dialog."""
        from .dialog_eda import EDADialog

        dlg = EDADialog(parent=self)
        dlg.exec()

    def _on_open_pes_2d_builder(self):
        """Open 2D Relaxed PES Scan Grid Builder dialog."""
        from .dialog_pes_2d_builder import PES2DScanBuilderDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        sel = list(getattr(self.viewer, "multi_selected", []))
        dlg = PES2DScanBuilderDialog(
            parent=self, symbols=symbols, coords=coords, selected_atoms=sel
        )
        dlg.exec()

    def _on_open_huckel_teaching_dialog(self):
        """Open Undergraduate Hückel Molecular Orbital (HMO) Theory Teaching Workbench."""
        from .dialog_huckel import HuckelTeachingDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        dlg = HuckelTeachingDialog(parent=self, initial_symbols=symbols, initial_coords=coords)

        def _on_project_mo(syms, weights):
            if hasattr(self, "viewer"):
                self.viewer.custom_charges = np.array(weights, copy=True)
                self.viewer.show_charges = True
                self.viewer.update()
                if hasattr(self, "chk_charges"):
                    self.chk_charges.blockSignals(True)
                    self.chk_charges.setChecked(True)
                    self.chk_charges.blockSignals(False)
            self.statusBar().showMessage(
                "Projected Hückel LCAO π-orbital coefficients to 3D atoms.", 4000
            )

        def _on_project_q(syms, charges):
            if hasattr(self, "viewer"):
                self.viewer.custom_charges = np.array(charges, copy=True)
                self.viewer.show_charges = True
                self.viewer.update()
                if hasattr(self, "chk_charges"):
                    self.chk_charges.blockSignals(True)
                    self.chk_charges.setChecked(True)
                    self.chk_charges.blockSignals(False)
            self.statusBar().showMessage(
                "Projected Hückel net π-electron charges (ζ_r) to 3D atoms.", 4000
            )

        dlg.project_orbital_to_viewer.connect(_on_project_mo)
        dlg.project_charges_to_viewer.connect(_on_project_q)
        dlg.exec()

    def _resolve_active_file_path(self) -> str:
        """Return the currently open file path across MainWindow attribute variants."""
        return (
            getattr(self, "current_file_path", "")
            or getattr(self, "current_file", "")
            or getattr(self, "last_open_file", "")
            or ""
        )

    def _on_open_nmr_dialog(self):
        """Open NMR Chemical Shift Referencing & 1D Spectrum Plotter."""
        from .dialog_nmr import NMRDialog

        # Try to find shieldings from current file if it's a QM log
        cur_path = self._resolve_active_file_path()
        dlg = NMRDialog(
            parent=self, log_path=cur_path if cur_path and os.path.exists(cur_path) else None
        )

        def _on_atom_sel(atom_idx: int):
            if hasattr(self, "viewer") and hasattr(self.viewer, "highlight_atom"):
                self.viewer.highlight_atom = atom_idx
                self.viewer.update()

        dlg.atom_selected.connect(_on_atom_sel)
        dlg.exec()

    def _on_open_microkinetics_dialog(self):
        """Open Microkinetics & Catalytic Cycle Simulator."""
        from .dialog_microkinetics import MicrokineticsDialog

        dlg = MicrokineticsDialog(parent=self)
        dlg.exec()

    def _on_open_ibo_dialog(self):
        """Open Intrinsic Bond Orbitals (IBO / IAO) & Lewis Localization Dialog."""
        from .dialog_ibo import IBODialog

        molden_path = self._resolve_active_file_path()
        if not (
            molden_path
            and os.path.exists(molden_path)
            and (molden_path.endswith(".molden") or molden_path.endswith(".input"))
        ):
            # Check if any molden file is loaded
            molden_path = None

        dlg = IBODialog(parent=self, molden_path=molden_path)

        def _on_ibo_selected(ibo_idx: int):
            self.statusBar().showMessage(f"Selected IBO #{ibo_idx + 1} for 3D inspection.", 4000)
            if hasattr(self, "viewer"):
                self.viewer.update()

        if hasattr(dlg, "ibo_selected"):
            dlg.ibo_selected.connect(_on_ibo_selected)
        dlg.exec()

    def _on_open_qtaim_dialog(self):
        """Open QTAIM Topology & Bond Critical Points Dialog."""
        from .dialog_qtaim import QTAIMDialog

        molden_path = self._resolve_active_file_path()
        if not (
            molden_path
            and os.path.exists(molden_path)
            and (molden_path.endswith(".molden") or molden_path.endswith(".input"))
        ):
            molden_path = None

        dlg = QTAIMDialog(parent=self, molden_path=molden_path)
        dlg.exec()

    def _on_open_density_integration_dialog(self):
        """Open Density Integration & Space Partitioning Dialog (non-modal)."""
        from .dialog_density_integration import DensityIntegrationDialog

        vol_dlg = getattr(self, "_volumetric_dlg", None)
        vol_data = getattr(vol_dlg, "current_vol_data", None) if vol_dlg is not None else None
        molden_path = (
            getattr(self, "_active_molden_path", None)
            or self._resolve_active_file_path()
        )
        if not (
            molden_path
            and os.path.exists(molden_path)
            and molden_path.lower().endswith((".molden", ".input"))
        ):
            molden_path = None

        dlg = getattr(self, "_density_integration_dlg", None)
        if dlg is None:
            dlg = DensityIntegrationDialog(parent=self, vol_data=vol_data, molden_path=molden_path)
            self._density_integration_dlg = dlg

            def on_surface_updated(meshes, opacity):
                self.viewer.active_isosurfaces = meshes
                self.viewer.surface_opacity = opacity
                self.viewer.update()

            dlg.surface_updated.connect(on_surface_updated)
        else:
            if vol_data is not None:
                dlg.primary_vol = vol_data
            if molden_path is not None:
                dlg.molden_path = molden_path
            dlg._refresh_source_banner()

        dlg.setModal(False)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_open_quasiharmonic_dialog(self):
        """Open Quasi-Harmonic Thermochemistry Dialog."""
        from .dialog_quasiharmonic import QuasiHarmonicDialog

        cur_path = self._resolve_active_file_path()
        dlg = QuasiHarmonicDialog(
            parent=self, log_path=cur_path if cur_path and os.path.exists(cur_path) else None
        )
        dlg.exec()

    def _on_open_si_generator_dialog(self):
        """Open 1-Click Automated Supporting Information (SI) Synthesizer Dialog."""
        from .dialog_si_generator import SIGeneratorDialog
        from .si_generator import SISpecies

        initial_species = []
        cur_path = self._resolve_active_file_path()
        if cur_path and os.path.exists(cur_path):
            symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
            coords = self.coords
            if len(symbols) > 0 and len(coords) > 0:
                base = os.path.splitext(os.path.basename(cur_path))[0]
                sp = SISpecies(
                    name=base,
                    symbols=symbols,
                    coords=coords,
                    electronic_energy_ha=getattr(self, "electronic_energy_ha", None),
                )
                initial_species.append(sp)

        dlg = SIGeneratorDialog(parent=self, initial_species=initial_species)
        dlg.exec()

    def _on_open_workbench_hub(self):
        """Open Unified Chemistry Workbench Hub & Workflow Dashboard."""
        from .dialog_workbench_hub import WorkbenchHubDialog

        dlg = WorkbenchHubDialog(parent=self)
        dlg.exec()

    def _on_open_vibrations_tab(self):
        """Focus on vibrational frequency analysis tab or compute normal modes."""
        tab_container = getattr(self, "tabs", None) or getattr(self, "dock_tabs", None)
        if hasattr(self, "tab_vibrations") and tab_container is not None:
            tab_container.setCurrentWidget(self.tab_vibrations)
        if hasattr(self, "_on_calculate_vibrations") and not getattr(
            self, "current_vib_analysis", None
        ):
            self._on_calculate_vibrations()

    def _on_open_qc_doctor_dialog(self):
        """Open or show QC Doctor calculation autofix."""
        if hasattr(self, "dock_manager") and self.dock_manager:
            self.dock_manager.open_qc_doctor()
        else:
            from .dialog_qc_doctor import QCDoctorDialog

            dlg = QCDoctorDialog(parent=self)
            dlg.exec()

    def _on_open_hpc_dialog(self):
        """Open HPC Cluster SLURM / PBS Script Generator."""
        from .dialog_cluster_script import ClusterScriptDialog

        dlg = ClusterScriptDialog(parent=self)
        dlg.exec()

    def _on_open_nci_3d_action(self):
        """Compute and render 3D Real-Space NCI / RDG isosurface directly in the 3D viewport."""
        cur_path = self._resolve_active_file_path()
        if not (
            cur_path
            and os.path.exists(cur_path)
            and (cur_path.endswith(".molden") or cur_path.endswith(".input"))
        ):
            QtWidgets.QMessageBox.information(
                self,
                "3D NCI Analysis",
                "Please open a Molden wavefunction file (.molden) first to compute real-space Non-Covalent Interactions.",
            )
            return

        from .volumetric import compute_molden_nci_rdg
        from .workers import run_in_background

        def _compute():
            return compute_molden_nci_rdg(cur_path, nx=36, ny=36, nz=36, rdg_isovalue=0.5)

        def _on_done(mesh):
            if mesh is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "3D NCI Analysis",
                    "Could not generate 3D NCI isosurface from current Molden file.",
                )
                return
            if hasattr(self, "viewer"):
                self.viewer.active_isosurfaces = [mesh]
                self.viewer.update()
            self.statusBar().showMessage(
                "Generated 3D Non-Covalent Interaction (NCI) Isosurface (s=0.5).", 5000
            )

        def _on_error(e):
            QtWidgets.QMessageBox.critical(
                self, "3D NCI Error", f"Failed to compute 3D NCI surface:\n{e}"
            )

        run_in_background(
            self,
            "3D NCI Analysis",
            "Computing 3D Reduced Density Gradient (RDG) and Hessian in background...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_open_sasa_dialog(self):
        """Open Solvent-Accessible Surface Area (SASA) & Polar Area Dialog."""
        from .dialog_sasa import SASADialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords
        dlg = SASADialog(parent=self, symbols=symbols, coords=coords)

        def _on_project_exposure(exp_vector):
            if hasattr(self, "viewer"):
                self.viewer.custom_charges = np.array(exp_vector, copy=True)
                self.viewer.show_charges = True
                self.viewer.update()
                if hasattr(self, "chk_charges"):
                    self.chk_charges.blockSignals(True)
                    self.chk_charges.setChecked(True)
                    self.chk_charges.blockSignals(False)
            self.statusBar().showMessage(
                "Projected Solvent Accessibility (SASA exposure) to 3D atoms.", 4000
            )

        dlg.project_exposure_to_viewer.connect(_on_project_exposure)
        dlg.exec()

    def _on_open_nto_dialog(self):
        """Open Natural Transition Orbitals (NTO) Dialog."""
        from .dialog_nto import NTODialog

        cur_path = self._resolve_active_file_path()
        dlg = NTODialog(
            parent=self, log_path=cur_path if cur_path and os.path.exists(cur_path) else None
        )

        def _on_nto_selected(nto_idx: int):
            self.statusBar().showMessage(f"Selected NTO state #{nto_idx + 1} for 3D inspection.", 4000)
            if hasattr(self, "viewer"):
                self.viewer.update()

        if hasattr(dlg, "nto_selected"):
            dlg.nto_selected.connect(_on_nto_selected)
        dlg.exec()

    def _on_open_mcp_info(self):
        """Display ChemMCP (Model Context Protocol) connection instructions."""
        from PyQt6 import QtWidgets

        info_text = (
            "<h3>🤖 ChemMCP AI Assistant Server</h3>"
            "<p>AgyMol includes a built-in <b>Model Context Protocol (MCP)</b> stdio server, "
            "allowing Claude Desktop, Cursor, or local LLM agents to interactively analyze your molecules.</p>"
            "<p><b>How to configure Claude Desktop / MCP Clients:</b></p>"
            "<pre style='background:#1e1e1e; color:#00ffcc; padding:10px; border-radius:4px;'>"
            "{\n"
            '  "mcpServers": {\n'
            '    "agymolden": {\n'
            '      "command": "python",\n'
            '      "args": ["-m", "agymolden", "--mcp"]\n'
            "    }\n"
            "  }\n"
            "}"
            "</pre>"
            "<p><b>Available ChemMCP Tools:</b></p>"
            "<ul>"
            "<li><code>get_molecule_info</code>: Atom count, formula, charge, multiplicity</li>"
            "<li><code>get_coordinates</code>: Cartesian coordinates in Å</li>"
            "<li><code>calculate_sasa</code>: Solvent-accessible & polar surface area</li>"
            "<li><code>calculate_sterics</code>: Percent buried volume (%Vbur) & Sterimol parameters</li>"
            "<li><code>generate_orca_input</code>: Validated QM input deck generation</li>"
            "</ul>"
        )
        QtWidgets.QMessageBox.information(self, "ChemMCP AI Server Integration", info_text)
