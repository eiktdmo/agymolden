"""Viewport context menus, atom/bond mutations, and tweak-bar helpers for EditingMixin."""

import logging
from typing import List, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .elements import ELEMENT_DATA, estimate_bond_length
from .fragments import FRAGMENTS
from .periodic_table import PeriodicTableDialog
from .symmetry import (
    get_atom_orbit_and_operations,
)
from .topology import (
    build_adj,
    norm_bond,
    remove_atoms,
)
from .zmatrix import (
    cartesian_to_zmatrix,
    zmatrix_to_cartesian,
)

log = logging.getLogger(__name__)


class EditingContextMenuMixin:
    def _on_viewport_atom_context_menu(self, atom_idx: int, global_pos: QtCore.QPoint):
        """Display an intelligent context menu when right-clicking an atom."""
        if atom_idx < 0 or atom_idx >= len(self.zatoms):
            return

        atom = self.zatoms[atom_idx]
        cur_sym = atom.symbol

        menu = QtWidgets.QMenu(self)
        menu.setStyleSheet("QMenu { font-size: 12px; } QMenu::item { padding: 4px 20px 4px 20px; }")

        # Header Title
        title_act = QtGui.QAction(f"Atom #{atom_idx + 1}: {cur_sym}", self)
        title_font = title_act.font()
        title_font.setBold(True)
        title_act.setFont(title_font)
        title_act.setEnabled(False)
        menu.addAction(title_act)
        menu.addSeparator()

        # Change Element Submenu
        menu_mutate = menu.addMenu("🔄 Change Element")
        common_elements = ["C", "H", "O", "N", "F", "Cl", "Br", "I", "S", "P", "Si", "B"]
        for el in common_elements:
            act_el = menu_mutate.addAction(f"{el}")
            if el == cur_sym:
                act_el.setText(f"✔ {el}")
            act_el.triggered.connect(lambda _c=False, e=el: self._mutate_atom_element(atom_idx, e))

        act_periodic = menu_mutate.addAction("More Elements (Periodic Table)...")
        act_periodic.triggered.connect(lambda: self._prompt_mutate_periodic_table(atom_idx))

        # Attach Substituent Submenu
        menu_sub = menu.addMenu("🧪 Attach Functional Group / Ligand")
        popular_frags = [
            "Methyl (-CH3)",
            "Ethyl (-C2H5)",
            "Isopropyl (-CH(CH3)2)",
            "tert-Butyl (-C(CH3)3)",
            "Vinyl (-CH=CH2)",
            "Ethynyl (-C≡CH)",
            "Hydroxyl (-OH)",
            "Methoxy (-OCH3)",
            "Amino (-NH2)",
            "Nitro (-NO2)",
            "Carboxyl (-COOH)",
            "Aldehyde (-CHO)",
            "Cyano (-CN)",
            "Trifluoromethyl (-CF3)",
            "Phenyl (-C6H5)",
            "Pyridyl (-C5H4N)",
            "Triphenylphosphine (-PPh3)",
            "Cyclopentadienyl (Cp)",
            "Bipyridine (bpy)",
            "Phosphine (-PH3)",
            "Chlorine (-Cl)",
            "Bromine (-Br)",
            "Fluorine (-F)",
        ]
        for f_name in popular_frags:
            if f_name in FRAGMENTS:
                act_f = menu_sub.addAction(f_name)
                act_f.triggered.connect(
                    lambda _c=False, fn=f_name: self._attach_specific_fragment(atom_idx, fn)
                )

        menu_sub.addSeparator()
        act_all_frags = menu_sub.addAction("Browse All Fragments...")
        act_all_frags.triggered.connect(self._on_open_fragment_library)

        menu.addSeparator()

        # Invert Chirality
        act_invert = menu.addAction("🪞 Invert Chirality at Atom")
        act_invert.triggered.connect(lambda: self._on_invert_chiral_center_at(atom_idx))

        # Adjust connectivity
        act_reorder_b = menu.addAction("Adjust Bond Partner (Alt+B)")
        act_reorder_b.triggered.connect(lambda: self._start_partial_reorder("bond"))

        # Freeze / Unfreeze atom for QM & FF Optimization
        is_frozen = atom_idx in getattr(self, "frozen_atoms", set())
        freeze_lbl = (
            "🔓 Unfreeze Atom Position" if is_frozen else "🔒 Freeze Atom for QM Optimization"
        )
        act_freeze = menu.addAction(freeze_lbl)
        act_freeze.triggered.connect(lambda: self._toggle_freeze_atom(atom_idx))

        menu.addSeparator()

        # Copy Actions
        sel_count = len(getattr(self.viewer, "multi_selected", [])) or 1
        act_copy = menu.addAction(f"📋 Copy Atom{'s' if sel_count > 1 else ''} / Molecule (Ctrl+C)")
        act_copy.triggered.connect(self._copy_selected_fragment)

        act_copy_img = menu.addAction("📷 Copy 3D Image to Clipboard (Ctrl+Shift+C)")
        act_copy_img.triggered.connect(
            lambda: self.copy_image_to_clipboard(transparent=True, scale=2, clean_only=True)
        )

        act_copy_block = menu.addAction("📄 Copy Coordinates Block (ORCA/Gaussian, Ctrl+Alt+X)")
        act_copy_block.triggered.connect(self._on_copy_coords_block)

        if bool(self.stored_fragment or self.last_added_fragment):
            frag = self.stored_fragment or self.last_added_fragment
            act_paste = menu.addAction(
                f"📋 Paste Fragment ({frag.get('name', 'Fragment')}) (Ctrl+V)"
            )
            act_paste.triggered.connect(self._on_paste)

        menu.addSeparator()

        # Delete Action
        act_del = menu.addAction("🗑️ Delete Atom (Del)")
        act_del.triggered.connect(
            lambda: self._delete_atom_or_orbit(atom_idx, source_label="Deleted")
        )

        menu.exec(global_pos)

    def _on_open_fragment_library(self):
        """Switch to the Presets & Fragments inspector tab."""
        if hasattr(self, "tabs"):
            idx = self.tabs.indexOf(getattr(self, "tab_builder", None))
            if idx >= 0:
                self.tabs.setCurrentIndex(idx)
            else:
                self.tabs.setCurrentIndex(2)

    def _on_viewport_bond_context_menu(self, u: int, v: int, global_pos: QtCore.QPoint):
        """Display context menu when right-clicking a bond."""
        curr_bonds = self._current_explicit_bonds()
        if norm_bond(u, v) not in curr_bonds:
            return

        bo = self._current_bond_orders().get(norm_bond(u, v), 1)
        sym_u, sym_v = self.zatoms[u].symbol, self.zatoms[v].symbol

        menu = QtWidgets.QMenu(self)
        menu.setStyleSheet("QMenu { font-size: 12px; } QMenu::item { padding: 4px 20px 4px 20px; }")

        title_act = QtGui.QAction(f"Bond: {sym_u}{u + 1} - {sym_v}{v + 1}", self)
        title_font = title_act.font()
        title_font.setBold(True)
        title_act.setFont(title_font)
        title_act.setEnabled(False)
        menu.addAction(title_act)
        menu.addSeparator()

        # Bond Orders
        act_s = menu.addAction("Single Bond (Key: 1)")
        if bo == 1:
            act_s.setText("✔ Single Bond (Key: 1)")
        act_s.triggered.connect(lambda: self.set_bond_order(u, v, target_bo=1))

        act_d = menu.addAction("Double Bond (Key: 2)")
        if bo == 2:
            act_d.setText("✔ Double Bond (Key: 2)")
        act_d.triggered.connect(lambda: self.set_bond_order(u, v, target_bo=2))

        act_t = menu.addAction("Triple Bond (Key: 3)")
        if bo == 3:
            act_t.setText("✔ Triple Bond (Key: 3)")
        act_t.triggered.connect(lambda: self.set_bond_order(u, v, target_bo=3))

        # Stretch / Tweak Bond Length (GaussView Style)
        act_stretch = menu.addAction("📏 Stretch Bond Length (Interactive Slider)...")
        act_stretch.triggered.connect(lambda: self._activate_bond_tweak_bar(u, v))

        # Weld / Fuse Molecular Ring onto this Bond
        act_weld = menu.addAction("💍 Weld / Fuse Ring onto this Bond (Ctrl+Shift+W)...")
        act_weld.triggered.connect(lambda: self._on_open_cycle_welder_for_bond(u, v))

        menu.addSeparator()

        # Break / Delete Bond
        act_break = menu.addAction("✂️ Delete / Break Bond")
        act_break.triggered.connect(lambda: self._break_bond(u, v))

        menu.exec(global_pos)

    def _on_viewport_canvas_context_menu(self, global_pos: QtCore.QPoint):
        """Display context menu when right-clicking empty 3D canvas."""
        menu = QtWidgets.QMenu(self)
        menu.setStyleSheet("QMenu { font-size: 12px; } QMenu::item { padding: 4px 20px 4px 20px; }")

        act_center = menu.addAction("🎯 Center & Reset View (Space)")
        act_center.triggered.connect(self.viewer.auto_center)

        act_add_line = menu.addAction("➕ Add Atom Line...")
        act_add_line.triggered.connect(self._on_add_line)

        act_add_h = menu.addAction("💧 Complete Valence with Hydrogens (Ctrl+H)")
        act_add_h.triggered.connect(self._on_add_hydrogens)

        act_opt = menu.addAction("⚡ Optimize Geometry (Ctrl+M)")
        act_opt.triggered.connect(self._on_optimize_geometry)

        act_build_name = menu.addAction("🧪 Build from Name / SMILES / PubChem (Ctrl+Shift+B)...")
        act_build_name.triggered.connect(self._on_prompt_smiles_or_inchi)

        if len(self.zatoms) > 0:
            act_copy_block = menu.addAction("📄 Copy Coordinates Block (ORCA/Gaussian, Ctrl+Alt+X)")
            act_copy_block.triggered.connect(self._on_copy_coords_block)

        # Paste Action in Free Space
        has_pasteable = bool(self.stored_fragment or self.last_added_fragment)
        clip_txt = QtWidgets.QApplication.clipboard().text().strip()
        if not has_pasteable and clip_txt:
            has_pasteable = True
        if has_pasteable:
            frag_lbl = (self.stored_fragment or self.last_added_fragment or {}).get(
                "name", "Fragment / Molecule"
            )
            act_paste = menu.addAction(f"📋 Paste {frag_lbl} (Ctrl+V)")
            local_pos = self.viewer.mapFromGlobal(global_pos)
            act_paste.triggered.connect(
                lambda: (
                    self._paste_fragment_to_free_space(
                        self.stored_fragment or self.last_added_fragment, screen_pos=local_pos
                    )
                    if (self.stored_fragment or self.last_added_fragment)
                    else self._on_paste()
                )
            )

        menu.addSeparator()
        act_esp = menu.addAction("🌈 3D Electrostatic Potential (ESP) Map (Ctrl+Alt+P)")
        act_esp.triggered.connect(self._on_quick_view_esp_map)

        act_vol = menu.addAction("🌐 Volumetric Studio & MOs (Ctrl+Alt+O)...")
        act_vol.triggered.connect(self._on_open_volumetric_dialog)

        act_light = menu.addAction("💡 3D Lighting & Figure Studio...")
        act_light.triggered.connect(self._on_open_lighting_studio)

        if getattr(self.viewer, "active_isosurfaces", None):
            act_clear_surf = menu.addAction("✖ Clear 3D Orbital / Isosurface (Esc)")
            act_clear_surf.triggered.connect(self._on_clear_orbital_surface)

        menu.addSeparator()

        act_sel_all = menu.addAction("Select All Atoms (Ctrl+A)")
        act_sel_all.triggered.connect(
            lambda: (
                setattr(self.viewer, "multi_selected", list(range(len(self.zatoms))))
                or self.viewer.update()
            )
        )

        act_desel = menu.addAction("Deselect All (Ctrl+D)")
        act_desel.triggered.connect(
            lambda: (
                setattr(self.viewer, "multi_selected", [])
                or setattr(self.viewer, "selected_atom_idx", None)
                or self.viewer.update()
            )
        )

        menu.exec(global_pos)

    def _on_open_lighting_studio(self):
        """Open 3D Lighting, Shaders & Publication Studio."""
        from .dialog_lighting import LightingStudioDialog

        dlg = LightingStudioDialog(self.viewer, parent=self)
        dlg.exec()

    def _mutate_atom_element(self, atom_idx: int, new_element: str, coord_tpl: str = "auto"):
        """Mutate an atom's element symbol cleanly (respecting chosen coordination/hybridization without distorting central atoms)."""
        if atom_idx < 0 or atom_idx >= len(self.zatoms):
            return
        old_sym = self.zatoms[atom_idx].symbol
        if old_sym == new_element and coord_tpl == "auto":
            return
        self._push_undo_state()

        symbols = [a.symbol for a in self.zatoms]
        coords = np.copy(self.coords)
        sym_res = self._get_active_imposed_symmetry()
        if sym_res is not None and len(coords) == len(symbols):
            _, orbit_ops = get_atom_orbit_and_operations(
                symbols,
                coords,
                atom_idx,
                result=sym_res,
                tolerance=max(0.25, sym_res.tolerance * 1.5),
            )
            mutate_indices = sorted({eq_i for eq_i, _ in orbit_ops})
        else:
            mutate_indices = [atom_idx]

        for idx in mutate_indices:
            self.zatoms[idx].symbol = new_element

        # Update bond distances for newly mutated terminal atoms (or atoms with ref1) so M-H -> M-N / M-O etc.
        for idx in mutate_indices:
            ref1 = self.zatoms[idx].ref1
            if ref1 is not None and 0 <= ref1 < len(self.zatoms):
                parent_sym = self.zatoms[ref1].symbol
                self.zatoms[idx].dist = estimate_bond_length(new_element, parent_sym)

        auto_h = bool(getattr(self, "chk_auto_h", None) and self.chk_auto_h.isChecked())
        if coord_tpl != "auto" and new_element not in ("H", "X"):
            # Respect user's explicit coordination/hybridization template without altering the central atom's geometry
            from .alignment import apply_rigid_frame, rotation_matrix_from_vectors
            from .coordination import get_coordination_vectors

            new_syms = [a.symbol for a in self.zatoms]
            local_coords = zmatrix_to_cartesian(self.zatoms)
            if getattr(self, "_rigid_frame", None) is not None and len(local_coords) > 0:
                new_coords = apply_rigid_frame(local_coords, self._rigid_frame)
            else:
                new_coords = local_coords
            curr_bonds = list(self._current_explicit_bonds())
            curr_bo = dict(self._current_bond_orders())
            adj = build_adj(len(new_syms), curr_bonds)

            dirs = get_coordination_vectors(new_element, coord_tpl)
            d_h = estimate_bond_length(new_element, "H")
            extra_syms: List[str] = []
            extra_coords: List[np.ndarray] = []
            extra_bonds: List[Tuple[int, int]] = []

            if auto_h and dirs:
                base_n = len(new_syms)
                for idx in mutate_indices:
                    nbs = adj[idx]
                    n_needed = max(0, len(dirs) - len(nbs))
                    if n_needed == 0:
                        continue
                    # Align template vector 0 along existing bond (idx -> neighbor) so central atom geometry is untouched
                    if nbs:
                        v_exist = new_coords[nbs[0]] - new_coords[idx]
                        vn = float(np.linalg.norm(v_exist))
                        if vn > 1e-5:
                            R = rotation_matrix_from_vectors(dirs[0], v_exist / vn)
                            open_dirs = [R @ dv for dv in dirs[1 : 1 + n_needed]]
                        else:
                            open_dirs = list(dirs[:n_needed])
                    else:
                        open_dirs = list(dirs[:n_needed])
                    for dv in open_dirs:
                        new_h_idx = base_n + len(extra_syms)
                        extra_syms.append("H")
                        extra_coords.append(new_coords[idx] + dv * d_h)
                        extra_bonds.append((idx, new_h_idx))

            if extra_syms:
                new_syms = new_syms + extra_syms
                new_coords = np.vstack([new_coords, np.array(extra_coords)])
                curr_bonds = curr_bonds + extra_bonds

            # relax_iters=0 guarantees the central atom's coordination geometry is NEVER distorted
            self._commit_explicit_structure(
                new_syms,
                new_coords,
                curr_bonds,
                curr_bo,
                relax_iters=0,
                add_h=False,
                fix_valence=False,
            )
        elif auto_h and new_element not in ("H", "X") and sym_res is None:
            from .alignment import apply_rigid_frame

            new_syms = [a.symbol for a in self.zatoms]
            local_coords = zmatrix_to_cartesian(self.zatoms)
            if getattr(self, "_rigid_frame", None) is not None and len(local_coords) > 0:
                new_coords = apply_rigid_frame(local_coords, self._rigid_frame)
            else:
                new_coords = local_coords
            curr_bonds = self._current_explicit_bonds()
            curr_bo = self._current_bond_orders()
            adj = build_adj(len(new_syms), curr_bonds)
            # Do not run unconstrained FF relaxation if bonded to a high-coordination central atom (>= 5 bonds)
            bonded_to_center = any(len(adj[nb]) >= 5 for idx in mutate_indices for nb in adj[idx])
            self._commit_explicit_structure(
                new_syms,
                new_coords,
                curr_bonds,
                curr_bo,
                relax_iters=0 if bonded_to_center else 80,
                add_h=True,
                fix_valence=True,
                target_indices=set(mutate_indices),
            )
        else:
            self.table_widget.load_zatoms(self.zatoms)
            self.update_geometry_live()
        if len(mutate_indices) > 1:
            self.statusBar().showMessage(
                f"Mutated {len(mutate_indices)} symmetry-equivalent {old_sym} atoms ➔ {new_element}",
                4000,
            )
        else:
            self.statusBar().showMessage(
                f"Mutated atom #{atom_idx + 1}: {old_sym} ➔ {new_element}", 3000
            )

    def _prompt_mutate_periodic_table(self, atom_idx: int):
        """Open periodic table dialog to choose a mutation element and coordination/hybridization."""
        dlg = PeriodicTableDialog(
            self, initial_coordination=getattr(self, "last_coordination_template", "auto")
        )
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted and dlg.chosen_element:
            coord_tpl = getattr(dlg, "chosen_coordination", "auto") or "auto"
            self._mutate_atom_element(atom_idx, dlg.chosen_element, coord_tpl=coord_tpl)

    def _attach_specific_fragment(self, atom_idx: int, frag_name: str):
        """Attach a specific fragment from FRAGMENTS to the selected atom."""
        if frag_name not in FRAGMENTS or atom_idx < 0 or atom_idx >= len(self.coords):
            return
        self._push_undo_state()
        frag = FRAGMENTS[frag_name]
        conn_idx = int(frag.get("connect_idx", 0))
        n_sites = self._attach_fragment_to_atom_or_orbit(
            atom_idx, frag, conn_idx=conn_idx, relax_iters=100
        )
        self.statusBar().showMessage(
            f"Attached {frag_name} fragment at atom #{atom_idx + 1}!", 3500
        )

    def _break_bond(self, u: int, v: int):
        """Delete / break a specific covalent bond."""
        curr_bonds = self._current_explicit_bonds()
        pair = norm_bond(u, v)
        if pair in curr_bonds:
            self._push_undo_state()
            new_bonds = [b for b in curr_bonds if b != pair]
            self.cross_bonds = {b for b in self.cross_bonds if b != pair}
            self.strict_topology = True
            new_zatoms = cartesian_to_zmatrix(
                [a.symbol for a in self.zatoms],
                self.coords,
                user_bonds=new_bonds,
                strict_bonds=True,
                existing_zatoms=self.zatoms,
            )
            self.set_molecule_from_zatoms(new_zatoms)
            self.statusBar().showMessage(
                f"Broken bond between atom #{u + 1} and atom #{v + 1}", 3000
            )

    def _on_viewport_atom_right_clicked_delete(self, atom_idx: int):
        """Right-click on an atom deletes it directly (Avogadro behavior)."""
        self._delete_atom_or_orbit(atom_idx, source_label="Right-click removed")

    def _invert_molecule_coordinates(self, plane: str = "inversion"):
        """Invert molecule coordinates: inversion through origin or reflection across XY, XZ, YZ planes."""
        if len(self.coords) == 0:
            return
        self._push_undo_state()
        new_coords = np.copy(self.coords)
        if plane == "inversion":
            new_coords = -new_coords
            label = "Inverted chirality / point of inversion (x, y, z ➔ -x, -y, -z)"
        elif plane == "xy":
            new_coords[:, 2] = -new_coords[:, 2]
            label = "Mirrored across XY plane (z ➔ -z)"
        elif plane == "xz":
            new_coords[:, 1] = -new_coords[:, 1]
            label = "Mirrored across XZ plane (y ➔ -y)"
        elif plane == "yz":
            new_coords[:, 0] = -new_coords[:, 0]
            label = "Mirrored across YZ plane (x ➔ -x)"
        else:
            new_coords = -new_coords
            label = "Inverted molecule coordinates"

        symbols = [a.symbol for a in self.zatoms]
        curr_bonds = self._current_explicit_bonds()
        new_zatoms = cartesian_to_zmatrix(
            symbols, new_coords, user_bonds=curr_bonds, strict_bonds=True
        )
        self.set_molecule_from_zatoms(new_zatoms, exact_coords=new_coords)
        self.statusBar().showMessage(f"Chirality / Symmetry: {label}", 4000)

    def _check_and_highlight_steric_clashes(self):
        """Detect and highlight severe non-bonded steric clashes with interatomic distance < 0.70 * (r_vdw1 + r_vdw2)."""
        if len(self.coords) < 2:
            return
        from .spatial_index import find_steric_clashes

        symbols = [a.symbol for a in self.zatoms]
        bonds = set(self._current_explicit_bonds())
        raw_clashes = find_steric_clashes(symbols, self.coords, bonds=bonds, threshold_ratio=0.70)

        if raw_clashes:
            clash_atoms = sorted({idx for c in raw_clashes for idx in (c[0], c[1])})
            self.viewer.multi_selected = clash_atoms
            self.viewer.selected_atom_idx = clash_atoms[0]
            self.viewer.update()
            c_desc = ", ".join(
                f"{u_sym}{u + 1}···{v_sym}{v + 1} ({d:.2f} Å)"
                for u, v, u_sym, v_sym, d, _ in raw_clashes[:4]
            )
            self.statusBar().showMessage(
                f"⚠️ Detected {len(raw_clashes)} severe steric clash(es): {c_desc} (Selected in 3D)",
                5000,
            )
        else:
            self.statusBar().showMessage(
                "✅ Clean geometry: Zero severe steric clashes detected (all non-bonded distances > 70% Σr_vdw).",
                3500,
            )

    def _open_unit_converter(self):
        """Open physical constant energy unit converter dialog."""
        from .dialog_unit_converter import UnitConverterDialog

        last_ha = 1.0
        last_qm = getattr(self, "_last_qm_res", None)
        if last_qm and getattr(last_qm, "trajectory_energies", None):
            last_ha = abs(last_qm.trajectory_energies[-1] / 27.211386245988)
        dlg = UnitConverterDialog(self, initial_hartree=last_ha)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _center_molecule_to_origin(self, mode: str = "com"):
        """Translate molecule so center-of-mass or selected anchor atom is precisely at origin (0, 0, 0)."""
        if len(self.coords) == 0:
            return
        self._push_undo_state()
        new_coords = np.copy(self.coords)
        if (
            mode == "anchor"
            and hasattr(self.viewer, "selected_atom_idx")
            and self.viewer.selected_atom_idx is not None
        ):
            anchor = self.viewer.selected_atom_idx
            shift = -new_coords[anchor]
            msg = f"Shifted atom #{anchor + 1} ({self.zatoms[anchor].symbol}) to Cartesian Origin (0, 0, 0)"
        else:
            # Center of Mass
            masses = []
            for a in self.zatoms:
                info = ELEMENT_DATA.get(a.symbol, {})
                masses.append(info.get("mass", 12.0))
            mass_arr = np.array(masses)
            com = np.sum(new_coords * mass_arr[:, None], axis=0) / np.sum(mass_arr)
            shift = -com
            msg = "Shifted molecular Center of Mass to Cartesian Origin (0, 0, 0)"

        new_coords += shift
        symbols = [a.symbol for a in self.zatoms]
        curr_bonds = self._current_explicit_bonds()
        new_zatoms = cartesian_to_zmatrix(
            symbols, new_coords, user_bonds=curr_bonds, strict_bonds=True
        )
        self.set_molecule_from_zatoms(new_zatoms, exact_coords=new_coords)
        self.statusBar().showMessage(msg, 3500)

    def _on_bond_tweak_slider_changed(self, int_val: int):
        """Live update bond length as user drags the GaussView-style slider."""
        dist = int_val / 100.0
        if hasattr(self, "lbl_tweak_val"):
            self.lbl_tweak_val.setText(f"{dist:.3f} Å")

        if not hasattr(self, "_active_tweak_bond") or not self._active_tweak_bond:
            return
        u, v = self._active_tweak_bond
        if u >= len(self.coords) or v >= len(self.coords):
            return

        # Move the subtree on atom v along the bond axis
        adj = build_adj(len(self.coords), self._current_explicit_bonds())
        # Find all atoms connected to v without crossing edge (u, v)
        sub_atoms = set()
        queue = [v]
        visited = {u, v}
        while queue:
            curr = queue.pop(0)
            sub_atoms.add(curr)
            for nbr in adj.get(curr, []):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)

        p_u = self.coords[u]
        p_v = self.coords[v]
        curr_vec = p_v - p_u
        curr_len = np.linalg.norm(curr_vec)
        if curr_len < 1e-4:
            return
        unit_vec = curr_vec / curr_len
        target_vec = unit_vec * dist
        shift = target_vec - curr_vec

        new_coords = np.copy(self.coords)
        for idx in sub_atoms:
            new_coords[idx] += shift

        self.coords = new_coords
        self.viewer.set_molecule(
            symbols=[a.symbol for a in self.zatoms],
            coords=self.coords,
            user_bonds=self._current_explicit_bonds(),
        )
        self.viewer.update()

    def _on_bond_tweak_slider_released(self):
        """Sync Z-matrix table once user finishes dragging the bond tweak slider."""
        if not hasattr(self, "_active_tweak_bond") or not self._active_tweak_bond:
            return
        self._push_undo_state()
        symbols = [a.symbol for a in self.zatoms]
        curr_bonds = self._current_explicit_bonds()
        new_zatoms = cartesian_to_zmatrix(
            symbols, self.coords, user_bonds=curr_bonds, strict_bonds=True
        )
        self.set_molecule_from_zatoms(new_zatoms, exact_coords=self.coords)
        self.statusBar().showMessage("Updated geometry from interactive bond slider.", 3000)

    def _activate_bond_tweak_bar(self, u: int, v: int):
        """Show and initialize the GaussView-style interactive bond stretch slider."""
        if u >= len(self.coords) or v >= len(self.coords):
            return
        self._active_tweak_bond = (u, v)
        curr_d = float(np.linalg.norm(self.coords[u] - self.coords[v]))
        if hasattr(self, "grp_bond_tweak"):
            self.grp_bond_tweak.setVisible(True)
            self.lbl_tweak_bond.setText(
                f"Stretch Bond: {self.zatoms[u].symbol}{u + 1} — {self.zatoms[v].symbol}{v + 1}"
            )
            self.slider_bond_tweak.blockSignals(True)
            self.slider_bond_tweak.setValue(int(curr_d * 100.0))
            self.slider_bond_tweak.blockSignals(False)
            self.lbl_tweak_val.setText(f"{curr_d:.3f} Å")

    def _copy_viewport_image_to_clipboard(self):
        """Render high-resolution offscreen image of the current viewport and copy directly to the system clipboard."""
        try:
            pixmap = self.viewer.grab()
            if not pixmap.isNull():
                clipboard = QtWidgets.QApplication.clipboard()
                clipboard.setPixmap(pixmap)
                self.statusBar().showMessage(
                    "📋 Copied high-res 3D molecular image to clipboard!", 3500
                )
            else:
                self.statusBar().showMessage("Failed to capture viewport image.", 3000)
        except Exception as e:
            self.statusBar().showMessage(f"Clipboard copy error: {e}", 3000)

    def _toggle_freeze_atom(self, atom_idx: int):
        """Toggle frozen state of an atom for QM input generation and local minimization."""
        if not hasattr(self, "frozen_atoms"):
            self.frozen_atoms = set()
        if atom_idx in self.frozen_atoms:
            self.frozen_atoms.remove(atom_idx)
            self.statusBar().showMessage(
                f"Unfroze atom #{atom_idx + 1} ({self.zatoms[atom_idx].symbol})", 3000
            )
        else:
            self.frozen_atoms.add(atom_idx)
            self.statusBar().showMessage(
                f"Locked / Frozen atom #{atom_idx + 1} for QM optimization", 3000
            )
        if hasattr(self, "_update_frozen_buttons_ui"):
            self._update_frozen_buttons_ui()

    def _on_delete_selected_atom(self):
        n = len(self.zatoms)
        multi = sorted({i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < n})
        if len(multi) > 1:
            self._push_undo_state()
            symbols = [a.symbol for a in self.zatoms]
            coords = np.copy(self.coords)
            bonds = self._current_explicit_bonds()
            bo = self._current_bond_orders()
            rem_set = set(multi)
            new_syms, new_coords, new_bonds, new_bo, o2n_del = remove_atoms(
                symbols, coords, bonds, rem_set, bo
            )
            if getattr(self, "frozen_atoms", None):
                self.frozen_atoms = {o2n_del[i] for i in self.frozen_atoms if i in o2n_del}
                if hasattr(self, "_update_frozen_buttons_ui"):
                    self._update_frozen_buttons_ui()
            self.viewer.selected_atom_idx = None
            self.viewer.multi_selected = []
            if not new_syms:
                self.set_molecule_from_zatoms([])
                self.statusBar().showMessage(
                    f"Deleted all {len(multi)} selected atoms. Molecule is now empty.", 3500
                )
                return
            self._commit_explicit_structure(
                new_syms,
                new_coords,
                new_bonds,
                new_bo,
                relax_iters=0,
                add_h=False,
                fix_valence=False,
            )
            self.statusBar().showMessage(
                f"Deleted {len(multi)} selected atoms and updated Z-matrix.", 4000
            )
            return

        idx = self.viewer.selected_atom_idx
        if idx is None and len(multi) == 1:
            idx = multi[0]
        if idx is None or idx < 0 or idx >= n:
            QtWidgets.QMessageBox.warning(
                self, "No Atom Selected", "Please click an atom to select it for deletion."
            )
            return
        self._delete_atom_or_orbit(idx, source_label="Deleted")

    def _on_attach_fragment(self):
        """Attach a functional group (e.g. -CH3, -OH, -Phenyl, -CO) at selected atom (and its symmetry orbit if imposed)."""
        idx = self.viewer.selected_atom_idx
        if idx is None or idx < 0 or idx >= len(self.coords):
            QtWidgets.QMessageBox.warning(
                self,
                "Selection Required",
                "Please select an anchor atom in the 3D viewport or table first.",
            )
            return

        self._push_undo_state()

        frag_name = self.combo_fragment.currentText()
        frag = FRAGMENTS[frag_name]

        # Determine chosen fragment attachment atom index
        conn_idx = 0
        if hasattr(self, "combo_frag_connect") and self.combo_frag_connect.currentIndex() >= 0:
            conn_idx = self.combo_frag_connect.currentData()
            if conn_idx is None:
                conn_idx = self.combo_frag_connect.currentIndex()
        else:
            conn_idx = int(frag.get("connect_idx", 0))

        frag_symbols = list(frag["symbols"])
        if conn_idx < 0 or conn_idx >= len(frag_symbols):
            conn_idx = 0
        conn_sym = frag_symbols[conn_idx]
        anchor_sym = self.zatoms[idx].symbol

        self.last_added_fragment = dict(frag)
        self.last_added_fragment["name"] = frag_name
        self.last_added_fragment["connect_idx"] = conn_idx
        self.last_item_type = "fragment"
        self._update_viewer_drag_label()

        n_sites = self._attach_fragment_to_atom_or_orbit(
            idx, frag, conn_idx=conn_idx, custom_dir_u=None, relax_iters=120
        )
        sym_note = (
            f" across all {n_sites} symmetry-equivalent atoms"
            if n_sites > 1
            else f" at {anchor_sym}{idx + 1}"
        )
        self.statusBar().showMessage(
            f"Attached {frag_name} fragment (via #{conn_idx + 1}: {conn_sym}){sym_note}!", 4500
        )
