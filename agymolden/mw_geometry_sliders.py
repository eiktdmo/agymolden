"""SmartSlide geometry sliders, variable sliders, and raw Z-matrix/XYZ text sync for MainWindow."""

import logging
from typing import List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore, QtWidgets

log = logging.getLogger(__name__)

from .alignment import (
    capture_rigid_frame,
)
from .zmatrix import (
    _split_var,
    apply_variables,
    calculate_angle,
    calculate_bond_distance,
    calculate_dihedral,
    cartesian_to_zmatrix,
    parse_zmatrix_text,
)


class GeometrySlidersMixin:
    def _get_smart_mode(self) -> str:
        if hasattr(self, "combo_smart_mode") and self.combo_smart_mode.currentIndex() >= 0:
            return str(self.combo_smart_mode.currentData() or "group")
        return "group"

    def _get_table_feature_selection(self) -> Tuple[Optional[str], List[int]]:
        """
        If the user selected a Bond, Angle, or Dihedral cell in the Z-Matrix table,
        return (feature_type, [i1, i2, ...]) where the atom indices are ordered so that
        the target atom (row) is the moving atom (last index in the tuple).
        """
        fmap = getattr(self.viewer, "highlighted_feature_atoms", None) or {}
        if len(fmap) < 2:
            return None, []
        n = len(self.zatoms)
        target = next((k for k, v in fmap.items() if v == "target" and 0 <= k < n), None)
        bond = next((k for k, v in fmap.items() if v == "bond" and 0 <= k < n), None)
        angle = next((k for k, v in fmap.items() if v == "angle" and 0 <= k < n), None)
        dihedral = next((k for k, v in fmap.items() if v == "dihedral" and 0 <= k < n), None)
        if target is not None and bond is not None and angle is not None and dihedral is not None:
            return "dihedral", [dihedral, angle, bond, target]
        if target is not None and bond is not None and angle is not None:
            return "angle", [angle, bond, target]
        if target is not None and bond is not None:
            return "bond", [bond, target]
        return None, []

    def _get_smartslide_selection(self) -> List[int]:
        """
        Return the active 2/3/4-atom SmartSlides selection ONLY if `multi_selected` is an explicit
        viewport multi-selection (and not a table feature highlight).
        """
        if getattr(self.viewer, "highlighted_feature_atoms", {}):
            return []
        n = len(self.zatoms)
        sel = [i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < n]
        idx = self.viewer.selected_atom_idx
        if len(sel) >= 2 and (
            idx is None
            or idx == sel[0]
            or getattr(self.viewer, "smartslide_selection_active", False)
        ):
            return sel
        return []

    def _update_adjust_panel(self):
        # Update Z-Matrix Symbolic Variable Sliders (ZOPT Diagnostic)
        self._update_variable_sliders()

        n = len(self.zatoms)
        sel = self._get_smartslide_selection()
        idx = self.viewer.selected_atom_idx

        if n == 0 or (idx is None and not sel):
            self.grp_adjust.setEnabled(False)
            return

        self.grp_adjust.setEnabled(True)

        # Block signals during programmatic update
        self.spin_bond.blockSignals(True)
        self.slider_bond.blockSignals(True)
        self.spin_angle.blockSignals(True)
        self.slider_angle.blockSignals(True)
        self.spin_dihedral.blockSignals(True)
        self.slider_dihedral.blockSignals(True)

        # If 2, 3, or 4 atoms are explicitly multi-selected in the 3D viewport (without table feature highlight),
        # populate SmartSlides with their exact 3D distance, angle, and dihedral!
        if len(sel) >= 2:
            d_val = calculate_bond_distance(self.coords[sel[0]], self.coords[sel[1]])
            self.spin_bond.setEnabled(True)
            self.slider_bond.setEnabled(True)
            self.spin_bond.setValue(d_val)
            self.slider_bond.setValue(int(np.clip(d_val * 100, 50, 400)))

            if len(sel) >= 3:
                a_val = calculate_angle(
                    self.coords[sel[0]], self.coords[sel[1]], self.coords[sel[2]]
                )
                self.spin_angle.setEnabled(True)
                self.slider_angle.setEnabled(True)
                self.spin_angle.setValue(a_val)
                self.slider_angle.setValue(int(np.clip(a_val * 10, 0, 1800)))
            else:
                self.spin_angle.setEnabled(False)
                self.slider_angle.setEnabled(False)
                self.spin_angle.setValue(0.0)

            if len(sel) >= 4:
                dih_val = calculate_dihedral(
                    self.coords[sel[0]],
                    self.coords[sel[1]],
                    self.coords[sel[2]],
                    self.coords[sel[3]],
                )
                self.spin_dihedral.setEnabled(True)
                self.slider_dihedral.setEnabled(True)
                self.spin_dihedral.setValue(dih_val)
                self.slider_dihedral.setValue(int(np.clip(dih_val * 10, -1800, 1800)))
            else:
                self.spin_dihedral.setEnabled(False)
                self.slider_dihedral.setEnabled(False)
                self.spin_dihedral.setValue(0.0)

            self.spin_bond.blockSignals(False)
            self.slider_bond.blockSignals(False)
            self.spin_angle.blockSignals(False)
            self.slider_angle.blockSignals(False)
            self.spin_dihedral.blockSignals(False)
            self.slider_dihedral.blockSignals(False)
            return

        if idx is None or idx < 0 or idx >= n:
            idx = sel[0]
        atom = self.zatoms[idx]

        if idx >= 1:
            self.spin_bond.setEnabled(True)
            self.slider_bond.setEnabled(True)
            self.spin_bond.setValue(atom.dist)
            self.slider_bond.setValue(int(atom.dist * 100))
        else:
            self.spin_bond.setEnabled(False)
            self.slider_bond.setEnabled(False)
            self.spin_bond.setValue(0.0)

        if idx >= 2:
            self.spin_angle.setEnabled(True)
            self.slider_angle.setEnabled(True)
            self.spin_angle.setValue(atom.angle)
            self.slider_angle.setValue(int(atom.angle * 10))
        else:
            self.spin_angle.setEnabled(False)
            self.slider_angle.setEnabled(False)
            self.spin_angle.setValue(0.0)

        if idx >= 3:
            self.spin_dihedral.setEnabled(True)
            self.slider_dihedral.setEnabled(True)
            self.spin_dihedral.setValue(atom.dihedral)
            self.slider_dihedral.setValue(int(atom.dihedral * 10))
        else:
            self.spin_dihedral.setEnabled(False)
            self.slider_dihedral.setEnabled(False)
            self.spin_dihedral.setValue(0.0)

        self.spin_bond.blockSignals(False)
        self.slider_bond.blockSignals(False)
        self.spin_angle.blockSignals(False)
        self.slider_angle.blockSignals(False)
        self.spin_dihedral.blockSignals(False)
        self.slider_dihedral.blockSignals(False)

    def _update_variable_sliders(self):
        """Populate interactive parameter sliders for active symbolic Z-matrix variables (ZOPT style)."""
        if not hasattr(self, "grp_var_sliders") or not hasattr(self, "var_sliders_layout"):
            return

        # Clear existing slider widgets
        while self.var_sliders_layout.count():
            item = self.var_sliders_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not self.variables:
            self.grp_var_sliders.setVisible(False)
            return

        self.grp_var_sliders.setVisible(True)
        # Classify variables by coordinate type: R (bonds), A (angles), D (dihedrals)
        for row, (vname, val) in enumerate(sorted(self.variables.items())):
            lbl = QtWidgets.QLabel(f"<b>{vname}</b>:")
            lbl.setFixedWidth(45)
            self.var_sliders_layout.addWidget(lbl, row, 0)

            spin = QtWidgets.QDoubleSpinBox()
            spin.setFixedWidth(75)
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)

            is_angle = vname.upper().startswith("A") or "ANG" in vname.upper()
            is_dihedral = vname.upper().startswith("D") or "DIH" in vname.upper()

            if is_angle:
                spin.setRange(0.0, 180.0)
                spin.setSingleStep(0.5)
                spin.setValue(float(val))
                spin.setSuffix("°")
                slider.setRange(0, 1800)
                slider.setValue(int(np.clip(val * 10, 0, 1800)))
            elif is_dihedral:
                spin.setRange(-180.0, 180.0)
                spin.setSingleStep(1.0)
                spin.setValue(float(val))
                spin.setSuffix("°")
                slider.setRange(-1800, 1800)
                slider.setValue(int(np.clip(val * 10, -1800, 1800)))
            else:  # Distance / bond variable
                spin.setRange(0.2, 8.0)
                spin.setSingleStep(0.02)
                spin.setValue(float(val))
                spin.setSuffix(" Å")
                slider.setRange(20, 800)
                slider.setValue(int(np.clip(val * 100, 20, 800)))

            def make_callbacks(var_name, is_ang, is_dih, s_box, s_slider):
                def on_spin_changed(new_v):
                    self._push_undo_state()
                    self.variables[var_name] = new_v
                    from .zmatrix import apply_variables

                    apply_variables(self.zatoms, self.variables)
                    s_slider.blockSignals(True)
                    mult = 10 if (is_ang or is_dih) else 100
                    s_slider.setValue(int(new_v * mult))
                    s_slider.blockSignals(False)
                    self.table_widget.load_zatoms(self.zatoms)
                    self.update_geometry_live()

                def on_slider_changed(slider_val):
                    mult = 10.0 if (is_ang or is_dih) else 100.0
                    new_v = slider_val / mult
                    self.variables[var_name] = new_v
                    from .zmatrix import apply_variables

                    apply_variables(self.zatoms, self.variables)
                    s_box.blockSignals(True)
                    s_box.setValue(new_v)
                    s_box.blockSignals(False)
                    self.table_widget.load_zatoms(self.zatoms)
                    self.update_geometry_live()

                return on_spin_changed, on_slider_changed

            cb_spin, cb_slider = make_callbacks(vname, is_angle, is_dihedral, spin, slider)
            spin.valueChanged.connect(cb_spin)
            slider.sliderPressed.connect(self._push_undo_state)
            slider.valueChanged.connect(cb_slider)

            self.var_sliders_layout.addWidget(spin, row, 1)
            self.var_sliders_layout.addWidget(slider, row, 2)

    def _modify_distance_with_imposed_symmetry(
        self, i1: int, i2: int, target_dist: float, mode: str
    ) -> np.ndarray:
        """
        Modify distance `(i1, i2)` to `target_dist`, and if `symmetry_imposed` is enabled,
        propagate the same bond-distance modification across all symmetry-equivalent bonds
        in the orbit of `i2`.
        """
        from .smartslides import modify_distance
        from .symmetry import get_atom_orbit_and_operations, map_atom_by_operation

        symbols = [a.symbol for a in self.zatoms]
        bonds = self._current_explicit_bonds()
        sym_res = self._get_active_imposed_symmetry()
        if sym_res is None:
            return modify_distance(symbols, self.coords, bonds, i1, i2, target_dist, mode=mode)

        orig_coords = np.copy(self.coords)
        com, orbit_ops = get_atom_orbit_and_operations(
            symbols, orig_coords, i2, result=sym_res, tolerance=max(0.25, sym_res.tolerance * 1.5)
        )
        new_c = np.copy(orig_coords)
        seen_pairs = set()
        for eq_i2, R_op in orbit_ops:
            eq_i1 = map_atom_by_operation(symbols, orig_coords, i1, R_op, com=com)
            pair = (eq_i1, eq_i2)
            if pair in seen_pairs or eq_i1 == eq_i2:
                continue
            seen_pairs.add(pair)
            new_c = modify_distance(symbols, new_c, bonds, eq_i1, eq_i2, target_dist, mode="group")
        return new_c

    def _apply_smartslide_coords(self, new_coords: np.ndarray, keep_selection: List[int]):
        """Update Z-matrix and 3D coordinates from a SmartSlides 2/3/4-atom modification."""
        prev_idx = self.viewer.selected_atom_idx
        symbols = [a.symbol for a in self.zatoms]
        user_bonds = self._current_explicit_bonds()
        old_bo = dict(getattr(self.viewer, "bond_orders", {}))
        new_zatoms = cartesian_to_zmatrix(
            symbols, new_coords, existing_zatoms=self.zatoms, user_bonds=user_bonds
        )
        self.zatoms = new_zatoms
        self.coords = np.asarray(new_coords, dtype=np.float64)
        self._rigid_frame = capture_rigid_frame(self.zatoms, self.coords)
        self.viewer.update_coords(self.coords, user_bonds=user_bonds)
        if old_bo:
            self.viewer.bond_orders = old_bo
        self.viewer.multi_selected = list(keep_selection)
        if prev_idx is not None and prev_idx in keep_selection:
            self.viewer.selected_atom_idx = prev_idx
        else:
            self.viewer.selected_atom_idx = keep_selection[-1] if keep_selection else None
        self.table_widget.load_zatoms(self.zatoms)
        self._sync_raw_text()
        self.viewer.update()

    def _propagate_var(self, idx: int, val_attr: str):
        """If coordinate val_attr of atom idx uses a variable, set the variable and all linked coords."""
        if not self.variables:
            return
        atom = self.zatoms[idx]
        base, sgn = _split_var(getattr(atom, val_attr + "_var"))
        if base in self.variables:
            self.variables[base] = sgn * getattr(atom, val_attr)
            apply_variables(self.zatoms, self.variables)

    def _on_spin_bond_changed(self, val: float):
        sel = self._get_smartslide_selection()
        if len(sel) >= 2:
            self._push_undo_state()
            new_c = self._modify_distance_with_imposed_symmetry(
                sel[0], sel[1], val, mode=self._get_smart_mode()
            )
            self.slider_bond.blockSignals(True)
            self.slider_bond.setValue(int(np.clip(val * 100, 50, 400)))
            self.slider_bond.blockSignals(False)
            self._apply_smartslide_coords(new_c, sel)
            return
        idx = self.viewer.selected_atom_idx
        if idx is not None and idx >= 1:
            self._push_undo_state()
            atom = self.zatoms[idx]
            mode = self._get_smart_mode()
            sym_res = self._get_active_imposed_symmetry()
            base, _ = _split_var(atom.dist_var)
            if (
                not (base and base in self.variables)
                and (mode in ("group", "symmetric") or sym_res is not None)
                and atom.ref1 is not None
            ):
                new_c = self._modify_distance_with_imposed_symmetry(atom.ref1, idx, val, mode=mode)
                self.slider_bond.blockSignals(True)
                self.slider_bond.setValue(int(np.clip(val * 100, 50, 400)))
                self.slider_bond.blockSignals(False)
                self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected) or [idx])
                return
            atom.dist = val
            self._propagate_var(idx, "dist")
            self.slider_bond.blockSignals(True)
            self.slider_bond.setValue(int(val * 100))
            self.slider_bond.blockSignals(False)
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()

    def _on_slider_bond_changed(self, val: int):
        f_val = val / 100.0
        sel = self._get_smartslide_selection()
        if len(sel) >= 2:
            new_c = self._modify_distance_with_imposed_symmetry(
                sel[0], sel[1], f_val, mode=self._get_smart_mode()
            )
            self.spin_bond.blockSignals(True)
            self.spin_bond.setValue(f_val)
            self.spin_bond.blockSignals(False)
            self._apply_smartslide_coords(new_c, sel)
            return
        idx = self.viewer.selected_atom_idx
        if idx is not None and idx >= 1:
            atom = self.zatoms[idx]
            mode = self._get_smart_mode()
            sym_res = self._get_active_imposed_symmetry()
            base, _ = _split_var(atom.dist_var)
            if (
                not (base and base in self.variables)
                and (mode in ("group", "symmetric") or sym_res is not None)
                and atom.ref1 is not None
            ):
                new_c = self._modify_distance_with_imposed_symmetry(
                    atom.ref1, idx, f_val, mode=mode
                )
                self.spin_bond.blockSignals(True)
                self.spin_bond.setValue(f_val)
                self.spin_bond.blockSignals(False)
                self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected) or [idx])
                return
            atom.dist = f_val
            self._propagate_var(idx, "dist")
            self.spin_bond.blockSignals(True)
            self.spin_bond.setValue(f_val)
            self.spin_bond.blockSignals(False)
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()

    def _on_spin_angle_changed(self, val: float):
        sel = self._get_smartslide_selection()
        if len(sel) >= 3:
            from .smartslides import modify_angle

            self._push_undo_state()
            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            new_c = modify_angle(
                symbols,
                self.coords,
                bonds,
                sel[0],
                sel[1],
                sel[2],
                val,
                mode=self._get_smart_mode(),
            )
            self.slider_angle.blockSignals(True)
            self.slider_angle.setValue(int(np.clip(val * 10, 0, 1800)))
            self.slider_angle.blockSignals(False)
            self._apply_smartslide_coords(new_c, sel)
            return
        idx = self.viewer.selected_atom_idx
        if idx is not None and idx >= 2:
            self._push_undo_state()
            atom = self.zatoms[idx]
            mode = self._get_smart_mode()
            base, _ = _split_var(atom.angle_var)
            if (
                not (base and base in self.variables)
                and mode in ("group", "symmetric")
                and atom.ref1 is not None
                and atom.ref2 is not None
            ):
                from .smartslides import modify_angle

                symbols = [a.symbol for a in self.zatoms]
                bonds = self._current_explicit_bonds()
                new_c = modify_angle(
                    symbols, self.coords, bonds, atom.ref2, atom.ref1, idx, val, mode=mode
                )
                self.slider_angle.blockSignals(True)
                self.slider_angle.setValue(int(np.clip(val * 10, 0, 1800)))
                self.slider_angle.blockSignals(False)
                self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected) or [idx])
                return
            atom.angle = val
            self._propagate_var(idx, "angle")
            self.slider_angle.blockSignals(True)
            self.slider_angle.setValue(int(val * 10))
            self.slider_angle.blockSignals(False)
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()

    def _on_slider_angle_changed(self, val: int):
        f_val = val / 10.0
        sel = self._get_smartslide_selection()
        if len(sel) >= 3:
            from .smartslides import modify_angle

            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            new_c = modify_angle(
                symbols,
                self.coords,
                bonds,
                sel[0],
                sel[1],
                sel[2],
                f_val,
                mode=self._get_smart_mode(),
            )
            self.spin_angle.blockSignals(True)
            self.spin_angle.setValue(f_val)
            self.spin_angle.blockSignals(False)
            self._apply_smartslide_coords(new_c, sel)
            return
        idx = self.viewer.selected_atom_idx
        if idx is not None and idx >= 2:
            atom = self.zatoms[idx]
            mode = self._get_smart_mode()
            base, _ = _split_var(atom.angle_var)
            if (
                not (base and base in self.variables)
                and mode in ("group", "symmetric")
                and atom.ref1 is not None
                and atom.ref2 is not None
            ):
                from .smartslides import modify_angle

                symbols = [a.symbol for a in self.zatoms]
                bonds = self._current_explicit_bonds()
                new_c = modify_angle(
                    symbols, self.coords, bonds, atom.ref2, atom.ref1, idx, f_val, mode=mode
                )
                self.spin_angle.blockSignals(True)
                self.spin_angle.setValue(f_val)
                self.spin_angle.blockSignals(False)
                self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected) or [idx])
                return
            atom.angle = f_val
            self._propagate_var(idx, "angle")
            self.spin_angle.blockSignals(True)
            self.spin_angle.setValue(f_val)
            self.spin_angle.blockSignals(False)
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()

    def _on_spin_dihedral_changed(self, val: float):
        sel = self._get_smartslide_selection()
        if len(sel) >= 4:
            from .smartslides import modify_dihedral

            self._push_undo_state()
            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            new_c = modify_dihedral(
                symbols,
                self.coords,
                bonds,
                sel[0],
                sel[1],
                sel[2],
                sel[3],
                val,
                mode=self._get_smart_mode(),
            )
            self.slider_dihedral.blockSignals(True)
            self.slider_dihedral.setValue(int(np.clip(val * 10, -1800, 1800)))
            self.slider_dihedral.blockSignals(False)
            self._apply_smartslide_coords(new_c, sel)
            return
        idx = self.viewer.selected_atom_idx
        if idx is not None and idx >= 3:
            self._push_undo_state()
            atom = self.zatoms[idx]
            mode = self._get_smart_mode()
            base, _ = _split_var(atom.dihedral_var)
            if (
                not (base and base in self.variables)
                and mode in ("group", "symmetric")
                and atom.ref1 is not None
                and atom.ref2 is not None
                and atom.ref3 is not None
            ):
                from .smartslides import modify_dihedral

                symbols = [a.symbol for a in self.zatoms]
                bonds = self._current_explicit_bonds()
                new_c = modify_dihedral(
                    symbols,
                    self.coords,
                    bonds,
                    atom.ref3,
                    atom.ref2,
                    atom.ref1,
                    idx,
                    val,
                    mode=mode,
                )
                self.slider_dihedral.blockSignals(True)
                self.slider_dihedral.setValue(int(np.clip(val * 10, -1800, 1800)))
                self.slider_dihedral.blockSignals(False)
                self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected) or [idx])
                return
            atom.dihedral = val
            self._propagate_var(idx, "dihedral")
            self.slider_dihedral.blockSignals(True)
            self.slider_dihedral.setValue(int(val * 10))
            self.slider_dihedral.blockSignals(False)
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()

    def _on_slider_dihedral_changed(self, val: int):
        f_val = val / 10.0
        sel = self._get_smartslide_selection()
        if len(sel) >= 4:
            from .smartslides import modify_dihedral

            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            new_c = modify_dihedral(
                symbols,
                self.coords,
                bonds,
                sel[0],
                sel[1],
                sel[2],
                sel[3],
                f_val,
                mode=self._get_smart_mode(),
            )
            self.spin_dihedral.blockSignals(True)
            self.spin_dihedral.setValue(f_val)
            self.spin_dihedral.blockSignals(False)
            self._apply_smartslide_coords(new_c, sel)
            return
        idx = self.viewer.selected_atom_idx
        if idx is not None and idx >= 3:
            atom = self.zatoms[idx]
            mode = self._get_smart_mode()
            base, _ = _split_var(atom.dihedral_var)
            if (
                not (base and base in self.variables)
                and mode in ("group", "symmetric")
                and atom.ref1 is not None
                and atom.ref2 is not None
                and atom.ref3 is not None
            ):
                from .smartslides import modify_dihedral

                symbols = [a.symbol for a in self.zatoms]
                bonds = self._current_explicit_bonds()
                new_c = modify_dihedral(
                    symbols,
                    self.coords,
                    bonds,
                    atom.ref3,
                    atom.ref2,
                    atom.ref1,
                    idx,
                    f_val,
                    mode=mode,
                )
                self.spin_dihedral.blockSignals(True)
                self.spin_dihedral.setValue(f_val)
                self.spin_dihedral.blockSignals(False)
                self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected) or [idx])
                return
            atom.dihedral = f_val
            self._propagate_var(idx, "dihedral")
            self.spin_dihedral.blockSignals(True)
            self.spin_dihedral.setValue(f_val)
            self.spin_dihedral.blockSignals(False)
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()

    def _on_raw_zmat_text_changed(self):
        """Called whenever user types in the Raw ZMAT text editor."""
        if hasattr(self, "chk_auto_apply_raw") and self.chk_auto_apply_raw.isChecked():
            if hasattr(self, "_raw_zmat_timer"):
                self._raw_zmat_timer.start()

    def _on_auto_apply_text_zmat(self):
        """Silently apply parsed raw Z-matrix text to 3D model without popups if valid."""
        text = self.text_raw_zmat.toPlainText().strip()
        if not text:
            return
        try:
            zatoms, vars_dict = parse_zmatrix_text(text)
            if not zatoms:
                return
            # Check if atom count and symbols match current zatoms to preserve smooth live updates
            self.variables = vars_dict
            self._push_undo_state()
            self.set_molecule_from_zatoms(zatoms)
            self.statusBar().showMessage("Auto-applied Z-matrix text updates", 1500)
        except Exception as e:
            # While typing, syntax may be momentarily incomplete - do not disturb the user with error boxes
            log.debug("Debounced live Z-matrix parse incomplete: %s", e)

    def _on_apply_text_zmat(self):
        text = self.text_raw_zmat.toPlainText()
        try:
            zatoms, vars_dict = parse_zmatrix_text(text)
            if not zatoms:
                QtWidgets.QMessageBox.warning(
                    self, "Invalid Z-Matrix", "No valid atom definitions parsed."
                )
                return
            self._push_undo_state()
            self.variables = vars_dict
            self.set_molecule_from_zatoms(zatoms)
            self.statusBar().showMessage("Applied text Z-matrix successfully", 3000)
        except Exception as e:
            log.exception("Unhandled error in GUI action")
            QtWidgets.QMessageBox.critical(
                self, "Parsing Error", f"Failed to parse Z-matrix:\n{str(e)}"
            )

    def _on_raw_xyz_text_changed(self):
        """Called whenever user types or pastes into the Cartesian XYZ text editor."""
        if hasattr(self, "chk_auto_apply_xyz") and self.chk_auto_apply_xyz.isChecked():
            if hasattr(self, "_raw_xyz_timer"):
                self._raw_xyz_timer.start()

    def _on_auto_apply_text_xyz(self):
        """Silently auto-apply parsed XYZ text to 3D model without disruptive popups while typing."""
        if not hasattr(self, "text_raw_xyz"):
            return
        text = self.text_raw_xyz.toPlainText().strip()
        if not text:
            return
        try:
            from .zmatrix import parse_xyz

            syms, coords = parse_xyz(text)
            if syms and len(coords) == len(syms):
                from .controllers.import_controller import ImportController

                ImportController(self).load_xyz_data(syms, coords, source_label="Cartesian XYZ")
                self.statusBar().showMessage(f"Auto-applied {len(syms)} Cartesian atoms", 1500)
        except Exception as e:
            log.debug("Debounced live XYZ parse incomplete: %s", e)

    def _on_apply_text_xyz(self):
        """Explicitly apply Cartesian XYZ text with full validation and error reporting (Ctrl+Enter)."""
        if not hasattr(self, "text_raw_xyz"):
            return
        text = self.text_raw_xyz.toPlainText().strip()
        if not text:
            QtWidgets.QMessageBox.information(
                self, "Empty Input", "Please enter or paste Cartesian XYZ coordinates."
            )
            return
        try:
            from .zmatrix import parse_xyz

            syms, coords = parse_xyz(text)
            if not syms:
                QtWidgets.QMessageBox.warning(
                    self, "Invalid XYZ", "Could not parse valid Cartesian XYZ atoms from text."
                )
                return
            from .controllers.import_controller import ImportController

            ImportController(self).load_xyz_data(syms, coords, source_label="Cartesian XYZ")
            self.statusBar().showMessage(f"Applied {len(syms)} Cartesian atoms successfully", 3000)
        except Exception as e:
            log.exception("Failed to parse XYZ text")
            QtWidgets.QMessageBox.critical(
                self, "Parsing Error", f"Failed to parse Cartesian XYZ:\n{str(e)}"
            )

    def _on_xyz_tab_paste_clipboard(self):
        """Paste system clipboard text into the Cartesian XYZ editor tab."""
        clip_txt = QtWidgets.QApplication.clipboard().text()
        if clip_txt and hasattr(self, "text_raw_xyz"):
            self.text_raw_xyz.setPlainText(clip_txt)
            self._on_apply_text_xyz()
