"""Clipboard copy/paste, rigid transforms, and analysis tool launchers for EditingMixin."""

import logging
from typing import Any, List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .elements import estimate_bond_length
from .forcefield import (
    add_hydrogens_to_valence,
    detect_bond_orders,
    detect_connectivity,
)
from .topology import (
    norm_bond,
)
from .zmatrix import (
    cartesian_to_zmatrix,
    parse_xyz,
)

log = logging.getLogger(__name__)


class EditingClipboardToolsMixin:
    def _copy_selected_fragment(self):
        """
        Copy selected group of atoms as a fragment into memory (Ctrl+C).
        The first atom in the selection is preserved as the primary anchor (placed at origin [0, 0, 0]).
        When an atom is subsequently double-clicked, it is replaced by this stored fragment.
        """
        sel = list(self.viewer.multi_selected)
        if not sel and getattr(self.viewer, "selected_atom_idx", None) is not None:
            sel = [self.viewer.selected_atom_idx]

        # Deduplicate preserving order
        sel = [x for i, x in enumerate(sel) if x not in sel[:i] and 0 <= x < len(self.zatoms)]
        if not sel and len(self.zatoms) > 0:
            # If nothing is explicitly selected, default to copying the entire molecule
            sel = list(range(len(self.zatoms)))

        if not sel:
            self.statusBar().showMessage("No molecule or atoms to copy. Workspace is empty.", 3500)
            return

        symbols = [self.zatoms[i].symbol for i in sel]
        first_idx = sel[0]
        anchor_coords = self.coords[first_idx]
        rel_coords = (self.coords[sel] - anchor_coords).tolist()

        pos = {old: k for k, old in enumerate(sel)}
        frag_bonds = [
            (pos[u], pos[v]) for u, v in self._current_explicit_bonds() if u in pos and v in pos
        ]
        frag_bo = {}
        for (u, v), o in self._current_bond_orders().items():
            if u in pos and v in pos:
                frag_bo[norm_bond(pos[u], pos[v])] = o
        self.stored_fragment = {
            "name": f"Selection ({'-'.join(symbols[:3])}{'...' if len(symbols) > 3 else ''})",
            "symbols": symbols,
            "coords": rel_coords,
            "bonds": frag_bonds,
            "bond_orders": frag_bo,
            "connect_idx": 0,
            "default_bond": estimate_bond_length(symbols[0], "C"),
        }
        # Clear last_added_fragment so stored_fragment has precedence
        self.last_added_fragment = None
        self.last_item_type = "fragment"
        self._update_viewer_drag_label()

        # Also copy XYZ format to system clipboard for seamless pasting across apps or within AgyMol
        try:
            from .chem_identifiers import format_xyz_string

            xyz_txt = format_xyz_string(
                symbols, self.coords[sel], comment=f"AgyMol Selection ({len(sel)} atoms)"
            )
            QtWidgets.QApplication.clipboard().setText(xyz_txt)
        except Exception as e:
            log.debug("Failed copying selection XYZ to clipboard: %s", e)

        first_atom_label = f"{symbols[0]}{first_idx + 1}"
        self.statusBar().showMessage(
            f"Copied {len(sel)} atom(s) into clipboard / memory (Anchor: {first_atom_label}). Press Ctrl+V, double-click canvas, or double-click an atom to attach/paste.",
            5000,
        )

    def _on_paste(self):
        """
        Paste copied molecule/fragment into the 3D viewport (Ctrl+V).
        - If active molecule is empty, and clipboard contains XYZ/SMILES/InChI, loads it directly as the new molecule.
        - If an atom is selected, attaches or merges the fragment near the selected atom.
        - Otherwise, places the fragment in free space with a slight offset so it is distinct.
        """
        # 1. Check if there is an in-memory stored fragment or last added fragment
        frag = self.stored_fragment or self.last_added_fragment
        clip_parsed_syms = None
        clip_parsed_coords = None

        # 2. If no in-memory fragment, check system clipboard for XYZ text
        if not frag:
            clip_text = QtWidgets.QApplication.clipboard().text().strip()
            if clip_text:
                try:
                    from .zmatrix import parse_xyz

                    parsed_syms, parsed_coords = parse_xyz(clip_text)
                    if not (parsed_syms and len(parsed_coords) == len(parsed_syms)):
                        raise ValueError("Not XYZ")
                    clip_parsed_syms = parsed_syms
                    clip_parsed_coords = np.array(parsed_coords, dtype=np.float64)
                    # If active molecule is currently empty, load XYZ directly as full molecule
                    if len(self.zatoms) == 0:
                        from .controllers.import_controller import ImportController

                        ImportController(self).load_xyz_data(
                            clip_parsed_syms, clip_parsed_coords, source_label="Pasted XYZ"
                        )
                        return
                    f_coords = clip_parsed_coords
                    anchor_c = f_coords[0] if len(f_coords) > 0 else np.zeros(3)
                    rel_c = (f_coords - anchor_c).tolist()
                    frag = {
                            "name": f"Clipboard ({len(parsed_syms)} atoms)",
                            "symbols": parsed_syms,
                            "coords": rel_c,
                            "bonds": detect_connectivity(parsed_syms, f_coords, strict=False),
                            "bond_orders": {},
                            "connect_idx": 0,
                            "default_bond": estimate_bond_length(parsed_syms[0], "C"),
                        }
                except Exception:
                    frag = None

                # If not standard XYZ, check if clipboard contains a SMILES, InChI, or Chemical Name
                if (
                    not frag
                    and len(clip_text) < 500
                    and not clip_text.startswith("{")
                    and not clip_text.startswith("<")
                ):
                    try:
                        from .chem_identifiers import parse_smiles_or_inchi_to_3d

                        s_syms, s_coords, s_bonds, s_bo = parse_smiles_or_inchi_to_3d(clip_text)
                        if s_syms and len(s_coords) == len(s_syms):
                            if len(self.zatoms) == 0:
                                from .controllers.import_controller import ImportController

                                ImportController(self).load_xyz_data(
                                    s_syms,
                                    np.array(s_coords, dtype=np.float64),
                                    source_label=f"Pasted '{clip_text[:20]}'",
                                )
                                return
                            f_coords = np.array(s_coords, dtype=np.float64)
                            anchor_c = f_coords[0] if len(f_coords) > 0 else np.zeros(3)
                            rel_c = (f_coords - anchor_c).tolist()
                            frag = {
                                "name": f"Pasted ({clip_text[:20]})",
                                "symbols": s_syms,
                                "coords": rel_c,
                                "bonds": s_bonds,
                                "bond_orders": s_bo,
                                "connect_idx": 0,
                                "default_bond": estimate_bond_length(s_syms[0], "C"),
                            }
                            self.statusBar().showMessage(
                                f"Converted '{clip_text}' from clipboard to 3D fragment ({len(s_syms)} atoms)!",
                                4000,
                            )
                    except Exception:
                        logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

        if not frag:
            self.statusBar().showMessage(
                "Clipboard / fragment memory is empty. Select atoms and press Ctrl+C first, or copy Cartesian XYZ coordinates.",
                3500,
            )
            return

        w, h = max(1, self.viewer.width()), max(1, self.viewer.height())
        center_screen = QtCore.QPoint(int(w * 0.55), int(h * 0.55))
        self._paste_fragment_to_free_space(frag, screen_pos=center_screen)

    def _on_paste_as_new_molecule(self):
        """
        Directly parse Cartesian XYZ coordinates or SMILES from clipboard and set as the active molecule (Ctrl+Shift+V).
        Supports:
          - Standard XYZ format (with atom count header & comment)
          - Headerless XYZ coordinate blocks (Element X Y Z)
          - Comma-delimited coordinates
          - SMILES, InChI, or chemical name
        """
        clip_text = QtWidgets.QApplication.clipboard().text().strip()
        if not clip_text:
            QtWidgets.QMessageBox.information(
                self,
                "Clipboard Empty",
                "System clipboard is empty.\n\nCopy Cartesian XYZ coordinates (or SMILES / chemical name) to your clipboard and try again.",
            )
            return

        try:
            syms, coords = parse_xyz(clip_text)
            if syms and len(coords) == len(syms):
                from .controllers.import_controller import ImportController

                ImportController(self).load_xyz_data(syms, coords, source_label="Clipboard XYZ")
                return
        except Exception:
            logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

        # If not standard XYZ, try SMILES/InChI
        if len(clip_text) < 500 and not clip_text.startswith("{") and not clip_text.startswith("<"):
            try:
                from .chem_identifiers import parse_smiles_or_inchi_to_3d

                s_syms, s_coords, s_bonds, s_bo = parse_smiles_or_inchi_to_3d(clip_text)
                if s_syms and len(s_coords) == len(s_syms):
                    from .controllers.import_controller import ImportController

                    ImportController(self).load_xyz_data(
                        s_syms,
                        np.array(s_coords, dtype=np.float64),
                        source_label=f"Clipboard '{clip_text[:20]}'",
                    )
                    return
            except Exception:
                logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

        QtWidgets.QMessageBox.warning(
            self,
            "Could Not Parse Coordinates",
            "Could not parse valid Cartesian XYZ coordinates from clipboard.\n\n"
            "Format expected:\n"
            "  O  0.000  0.000  0.117\n"
            "  H  0.000  0.758 -0.469\n"
            "  H  0.000 -0.758 -0.469",
        )

    def _on_copy_as_xyz(self):
        """Copy current structure in Cartesian XYZ format to clipboard."""
        if len(self.zatoms) == 0:
            self.statusBar().showMessage("Molecule is empty. Nothing to copy.", 3000)
            return
        from .chem_identifiers import format_xyz_string

        symbols = [a.symbol for a in self.zatoms]
        xyz_txt = format_xyz_string(symbols, self.coords, comment="AgyMol structure")
        QtWidgets.QApplication.clipboard().setText(xyz_txt)
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), "Copied Cartesian XYZ to clipboard!", self)
        self.statusBar().showMessage(f"Copied XYZ ({len(symbols)} atoms) to clipboard.", 3500)

    def _on_copy_coords_block(self):
        """Copy headerless 'Element X Y Z' block to clipboard (ready for ORCA / Gaussian / Q-Chem input files)."""
        if len(self.zatoms) == 0:
            self.statusBar().showMessage("Molecule is empty. Nothing to copy.", 3000)
            return
        from .chem_identifiers import format_coords_block_string

        symbols = [a.symbol for a in self.zatoms]
        block_txt = format_coords_block_string(symbols, self.coords)
        QtWidgets.QApplication.clipboard().setText(block_txt)
        QtWidgets.QToolTip.showText(
            QtGui.QCursor.pos(), "Copied ORCA/Gaussian coordinates block to clipboard!", self
        )
        self.statusBar().showMessage(
            f"Copied coordinates block ({len(symbols)} atoms, no header) to clipboard — ready to paste into ORCA/Gaussian!",
            4000,
        )

    def _on_copy_as_smiles(self):
        """Generate and copy SMILES string to clipboard."""
        if len(self.zatoms) == 0:
            self.statusBar().showMessage("Molecule is empty. Nothing to copy.", 3000)
            return
        try:
            from .chem_identifiers import get_smiles

            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            bo = self._current_bond_orders()
            smi = get_smiles(symbols, self.coords, bonds, bo)
            QtWidgets.QApplication.clipboard().setText(smi)
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), f"Copied SMILES: {smi}", self)
            self.statusBar().showMessage(f"Copied SMILES: {smi}", 4500)
        except Exception as e:
            log.exception("Failed to generate SMILES")
            QtWidgets.QMessageBox.warning(
                self, "SMILES Generation Error", f"Could not generate SMILES:\n{str(e)}"
            )

    def _on_copy_as_inchi(self):
        """Generate and copy InChI string to clipboard."""
        if len(self.zatoms) == 0:
            self.statusBar().showMessage("Molecule is empty. Nothing to copy.", 3000)
            return
        try:
            from .chem_identifiers import get_inchi_and_key

            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            bo = self._current_bond_orders()
            inchi, _ = get_inchi_and_key(symbols, self.coords, bonds, bo)
            QtWidgets.QApplication.clipboard().setText(inchi)
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), "Copied InChI to clipboard!", self)
            self.statusBar().showMessage(f"Copied InChI: {inchi}", 5000)
        except Exception as e:
            log.exception("Failed to generate InChI")
            QtWidgets.QMessageBox.warning(
                self, "InChI Generation Error", f"Could not generate InChI:\n{str(e)}"
            )

    def _on_copy_as_inchikey(self):
        """Generate and copy InChIKey to clipboard."""
        if len(self.zatoms) == 0:
            self.statusBar().showMessage("Molecule is empty. Nothing to copy.", 3000)
            return
        try:
            from .chem_identifiers import get_inchi_and_key

            symbols = [a.symbol for a in self.zatoms]
            bonds = self._current_explicit_bonds()
            bo = self._current_bond_orders()
            _, inchikey = get_inchi_and_key(symbols, self.coords, bonds, bo)
            QtWidgets.QApplication.clipboard().setText(inchikey)
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), f"Copied InChIKey: {inchikey}", self)
            self.statusBar().showMessage(f"Copied InChIKey: {inchikey}", 4500)
        except Exception as e:
            log.exception("Failed to generate InChIKey")
            QtWidgets.QMessageBox.warning(
                self, "InChIKey Generation Error", f"Could not generate InChIKey:\n{str(e)}"
            )

    def _on_copy_supporting_info(self, style: str = "acs"):
        """Format and copy a publication-ready Supporting Information (SI) entry (ACS, Markdown, or LaTeX) to clipboard."""
        if len(self.zatoms) == 0:
            self.statusBar().showMessage("Molecule is empty. Nothing to copy.", 3000)
            return
        from .chem_identifiers import format_supporting_information_entry

        symbols = [a.symbol for a in self.zatoms]
        pt_grp = getattr(self.viewer, "current_point_group_label", "") or "C1"
        title = getattr(self, "title_override", "") or "Optimized Structure"
        qm_res = getattr(self, "_last_qm_res", None)
        e_ha = None
        zpe_ha = None
        h_ha = None
        g_ha = None
        dip = None
        homo = None
        lumo = None
        n_imag = None
        low_freq = None
        if qm_res is not None:
            if getattr(qm_res, "trajectory_energies", None):
                e_ha = float(qm_res.trajectory_energies[-1]) / 27.211386245988
            zpe_ha = getattr(qm_res, "zpe_ha", None)
            h_ha = getattr(qm_res, "enthalpy_ha", None)
            g_ha = getattr(qm_res, "gibbs_ha", None)
            dip = getattr(qm_res, "dipole_debye", None)
            homo = getattr(qm_res, "homo_ev", None)
            lumo = getattr(qm_res, "lumo_ev", None)
            vib = getattr(qm_res, "vibrational_analysis", None)
            if vib and getattr(vib, "frequencies", None):
                freqs = list(vib.frequencies)
                n_imag = sum(1 for f in freqs if f < 0.0)
                low_freq = float(min(freqs)) if freqs else None

        si_text = format_supporting_information_entry(
            symbols=symbols,
            coords=self.coords,
            title=title,
            point_group=pt_grp,
            energy_ha=e_ha,
            zpe_ha=zpe_ha,
            enthalpy_ha=h_ha,
            gibbs_ha=g_ha,
            dipole_debye=dip,
            homo_ev=homo,
            lumo_ev=lumo,
            n_imag=n_imag,
            lowest_freq_cm1=low_freq,
            style=style,
        )
        QtWidgets.QApplication.clipboard().setText(si_text)
        style_label = {
            "acs": "ACS/RSC Plain Text",
            "markdown": "Markdown",
            "latex": "LaTeX Table",
        }.get(style, style)
        QtWidgets.QToolTip.showText(
            QtGui.QCursor.pos(),
            f"Copied Supporting Information ({style_label}) to clipboard!",
            self,
        )
        self.statusBar().showMessage(
            f"📋 Copied Supporting Information ({style_label}, {len(symbols)} atoms) to clipboard!",
            4500,
        )

    def _on_open_steric_descriptors_dialog(self):
        """Open the Catalysis & Organometallic Steric Descriptors Inspector (%V_bur, Sterimol, Tolman Cone Angle)."""
        if len(self.zatoms) == 0:
            QtWidgets.QMessageBox.information(
                self, "Steric Descriptors", "Please load or build a molecule first."
            )
            return

        from .dialog_steric_descriptors import StericDescriptorsDialog

        symbols = [a.symbol for a in self.zatoms]
        coords = np.array(self.coords, dtype=np.float64, copy=True)
        sel = self._get_ordered_selection()
        center_idx = sel[0] if len(sel) >= 1 else 0
        attached_idx = (
            sel[1] if len(sel) >= 2 else (1 if len(symbols) > 1 and center_idx == 0 else 0)
        )

        dlg = StericDescriptorsDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            center_idx=center_idx,
            attached_idx=attached_idx,
            viewer=getattr(self, "viewer", None),
        )
        dlg.exec()

    def _on_open_ring_aromaticity_dialog(self):
        """Open the Ring Aromaticity (HOMA Index) & Planarity Inspector Dialog (Multiwfn / Krygowski style)."""
        from .controllers import RingController

        RingController(self).open_ring_aromaticity_dialog()

    def _on_open_pbc_dialog(self):
        """Open the Periodic Boundary Conditions (PBC) & Supercell Generator dialog."""
        from .dialog_pbc import PBCDialog
        from .forcefield import detect_connectivity
        from .topology import norm_bond
        from .zmatrix import cartesian_to_zmatrix

        symbols = [a.symbol for a in self.zatoms]
        coords = np.array(self.coords, dtype=np.float64, copy=True)
        unit_cell = getattr(self, "unit_cell", None) or getattr(self.viewer, "unit_cell", None)

        dlg = PBCDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            unit_cell=unit_cell,
            viewer=self.viewer,
        )

        def _on_cell_changed(new_cell):
            self.unit_cell = new_cell
            if self.viewer:
                self.viewer.unit_cell = new_cell
                self.viewer.update()

        def _on_supercell_applied(new_symbols, new_coords, new_unit_cell):
            self._push_undo_state()
            self.unit_cell = new_unit_cell
            detected_bonds = detect_connectivity(new_symbols, new_coords, strict=False)
            detected_bo = detect_bond_orders(new_symbols, new_coords, detected_bonds)
            zatoms = cartesian_to_zmatrix(
                new_symbols, new_coords, user_bonds=detected_bonds, strict_bonds=True
            )
            tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
            self.cross_bonds = {
                norm_bond(u, v) for u, v in detected_bonds if norm_bond(u, v) not in tree
            }
            self.strict_topology = True
            self.set_molecule_from_zatoms(zatoms, exact_coords=new_coords)
            if self.viewer:
                self.viewer.unit_cell = new_unit_cell
                self.viewer.show_unit_cell = True
                self.viewer.bond_orders = {
                    norm_bond(u, v): o for (u, v), o in detected_bo.items() if o != 1
                }
                self.viewer.auto_center()
                self.viewer.update()
            self.statusBar().showMessage(
                f"Generated {len(new_symbols)}-atom supercell (a={new_unit_cell.a:.2f}, b={new_unit_cell.b:.2f}, c={new_unit_cell.c:.2f} Å).",
                5000,
            )

        dlg.cellChanged.connect(_on_cell_changed)
        dlg.supercellApplied.connect(_on_supercell_applied)
        dlg.exec()

    def _on_flush_memory(self):
        """
        Flush clipboard / memory state (Ctrl+K).
        Clears stored fragments, last added elements and fragments.
        Subsequent double-clicks on empty canvas will open option 1:
        Periodic Table or Add Fragment/Molecule picker.
        """
        self.last_added_element = None
        self.stored_fragment = None
        self.last_added_fragment = None
        self.last_item_type = None
        self._update_viewer_drag_label()
        self.statusBar().showMessage(
            "Flushed memory clipboard (Ctrl+K). Double-click canvas to choose new element/fragment.",
            4000,
        )

    def _get_ordered_selection(self) -> List[int]:
        """Return currently selected atom indices in selection order."""
        n = len(self.zatoms)
        sel = [i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < n]
        if not sel:
            prim = getattr(self.viewer, "selected_atom_idx", None)
            if prim is not None and 0 <= prim < n:
                sel = [prim]
        return sel

    def _apply_rigid_coords_transform(self, new_coords: np.ndarray, status_msg: str):
        """
        Apply a rigid 3D coordinate transformation (translation/rotation) to self.coords,
        update _rigid_frame so subsequent Z-matrix edits preserve this exact orientation,
        refresh the 3D viewport and measurements, and automatically refresh symmetry operations
        if symmetry was already detected or if the Symmetry tab is active.
        """
        from .alignment import capture_rigid_frame

        self.coords = np.asarray(new_coords, dtype=np.float64)
        self._rigid_frame = capture_rigid_frame(self.zatoms, self.coords)
        user_bonds = self._current_explicit_bonds()
        self.viewer.update_coords(self.coords, user_bonds=user_bonds)
        self.viewer.fit_camera()
        self.viewer._update_measurement_info()
        self.viewer.update()

        # If symmetry analysis is active or Symmetry tab is visible, refresh symmetry matrices in the new frame!
        if getattr(self, "_current_sym_res", None) is not None or (
            hasattr(self, "tabs")
            and self.tabs.currentWidget() is getattr(self, "tab_symmetry", None)
        ):
            try:
                prev_sym = (
                    self._current_sym_res.symbol
                    if getattr(self, "_current_sym_res", None)
                    else None
                )
                self._on_detect_symmetry(switch_tab=False, preferred_symbol=prev_sym)
            except Exception:
                log.warning("Could not refresh symmetry after alignment", exc_info=True)

        self.statusBar().showMessage(status_msg, 5000)

    def _on_recenter(self):
        """
        Center molecule to origin (0, 0, 0):
        - If 1 atom is selected: places that atom at (0, 0, 0).
        - If >1 atoms are selected: places the centroid of the selected atoms at (0, 0, 0).
        - If 0 atoms are selected: places the molecular Center of Mass (COM) at (0, 0, 0).
        """
        if len(self.zatoms) == 0:
            self.viewer.auto_center()
            return
        sel = self._get_ordered_selection()
        if len(sel) == 1:
            self._on_center_molecule_mode("atom")
        elif len(sel) > 1:
            self._push_undo_state()
            sub_centroid = np.mean(self.coords[sel], axis=0)
            new_coords = self.coords - sub_centroid
            self._apply_rigid_coords_transform(
                new_coords,
                f"Centered centroid of {len(sel)} selected atoms at origin (0, 0, 0).",
            )
        else:
            self._on_center_molecule_mode("com")

    def _on_center_molecule_mode(self, mode: str = "com"):
        """
        Center molecule at origin (0, 0, 0) using:
          - mode='com': Center of Mass (COM)
          - mode='centroid': Geometric Centroid
          - mode='atom': Currently selected atom
        """
        from .alignment import center_at_atom, center_at_centroid, center_at_com

        if len(self.zatoms) == 0:
            return
        symbols = [a.symbol for a in self.zatoms]
        if mode == "atom":
            sel = self._get_ordered_selection()
            if not sel:
                QtWidgets.QMessageBox.information(
                    self,
                    "Center Atom at Origin",
                    "Please click an atom in the 3D viewport or Z-matrix table first to place it at (0, 0, 0).",
                )
                return
            idx = sel[0]
            self._push_undo_state()
            new_coords, _ = center_at_atom(self.coords, idx)
            self._apply_rigid_coords_transform(
                new_coords,
                f"Centered atom {symbols[idx]}{idx + 1} at origin (0.000, 0.000, 0.000).",
            )
        elif mode == "centroid":
            self._push_undo_state()
            new_coords, _ = center_at_centroid(self.coords)
            self._apply_rigid_coords_transform(
                new_coords,
                "Centered molecular geometric centroid at origin (0.000, 0.000, 0.000).",
            )
        else:
            self._push_undo_state()
            new_coords, _ = center_at_com(symbols, self.coords)
            self._apply_rigid_coords_transform(
                new_coords,
                "Centered molecular Center of Mass (COM) at origin (0.000, 0.000, 0.000).",
            )

    def _on_align_to_axis(self, target_axis: str = "+Z"):
        """Align selected 2-atom bond/vector, 1-atom position vector, or principal axis along target_axis."""
        from .alignment import align_atoms_to_axis

        if len(self.zatoms) == 0:
            return
        symbols = [a.symbol for a in self.zatoms]
        sel = self._get_ordered_selection()
        self._push_undo_state()
        rot_coords, _, desc = align_atoms_to_axis(
            symbols, self.coords, sel, target_axis=target_axis
        )
        self._apply_rigid_coords_transform(rot_coords, desc)

    def _on_align_to_plane(self, target_plane: str = "XZ"):
        """Align plane of 3 selected atoms (or whole molecule best-fit plane) into XY, XZ, or YZ."""
        from .alignment import align_plane_to_cartesian

        if len(self.zatoms) < 2:
            return
        symbols = [a.symbol for a in self.zatoms]
        sel = self._get_ordered_selection()
        self._push_undo_state()
        rot_coords, _, desc = align_plane_to_cartesian(
            symbols, self.coords, sel, target_plane=target_plane
        )
        self._apply_rigid_coords_transform(rot_coords, desc)

    def _on_open_structure_overlay(self):
        """Open Multi-Structure 3D Superposition & RMSD Alignment Dialog."""
        from .dialog_structure_overlay import StructureOverlayDialog

        if len(self.zatoms) == 0:
            QtWidgets.QMessageBox.information(
                self, "No Molecule", "Please open or build a molecule first."
            )
            return

        symbols = [a.symbol for a in self.zatoms]
        traj = getattr(self, "trajectory_coords", None)
        energies = getattr(self, "trajectory_energies", None)

        dlg = StructureOverlayDialog(
            parent=self,
            symbols=symbols,
            coords=self.coords,
            trajectory=traj,
            trajectory_energies=energies,
            viewer=self.viewer,
        )
        dlg.exec()

    def _on_open_reaction_path_dialog(self):
        """Open Reaction Path & Transition State (TS) Guess Interpolator Dialog (IDPP / QST2 / NEB-TS)."""
        from .dialog_reaction_path import ReactionPathDialog
        from .zmatrix import cartesian_to_zmatrix

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        coords = self.coords if len(self.coords) > 0 else None

        def _on_adopted(adopted_syms, adopted_coords):
            self._push_undo_state()
            curr_bonds = (
                self._current_explicit_bonds() if hasattr(self, "_current_explicit_bonds") else None
            )
            new_zatoms = cartesian_to_zmatrix(
                adopted_syms, adopted_coords, user_bonds=curr_bonds, strict_bonds=True
            )
            self.set_molecule_from_zatoms(new_zatoms, exact_coords=adopted_coords)
            self.statusBar().showMessage(
                "🎯 Adopted IDPP Transition State (TS) Guess into 3D Editor", 4000
            )

        def _on_preview_traj(p_syms, p_frames, p_energies=None):
            if hasattr(self, "trajectory_coords"):
                self.trajectory_coords = p_frames
                if p_energies and len(p_energies) == len(p_frames):
                    self.trajectory_energies = list(p_energies)
                else:
                    self.trajectory_energies = [0.0] * len(p_frames)
                if hasattr(self, "slider_trajectory"):
                    self.slider_trajectory.setEnabled(True)
                    self.slider_trajectory.setRange(0, len(p_frames) - 1)
                    self.slider_trajectory.setValue(0)
                if hasattr(self, "grp_trajectory"):
                    self.grp_trajectory.setVisible(True)
                if hasattr(self, "sparkline_trajectory"):
                    self.sparkline_trajectory.set_data(self.trajectory_energies, active_step=0)
                if hasattr(self, "lbl_trajectory_step"):
                    self.lbl_trajectory_step.setText(f"1/{len(p_frames)}")
                if len(p_frames) > 0:
                    self.viewer.set_molecule(p_syms, p_frames[0])
            self.statusBar().showMessage(
                f"Loaded {len(p_frames)} reaction path frames into player with energy profile", 4000
            )

        if hasattr(self, "dock_manager"):
            dock = self.dock_manager.open_reaction_path(
                initial_symbols=symbols,
                initial_coords=coords,
                on_adopted=_on_adopted,
                on_preview_traj=_on_preview_traj,
            )
        else:
            dlg = ReactionPathDialog(
                parent=self,
                initial_symbols=symbols,
                initial_coords=coords,
            )
            dlg.path_adopted.connect(_on_adopted)
            dlg.trajectory_preview.connect(_on_preview_traj)
            dlg.exec()

    def _on_open_crest_explorer(self, filepath: Optional[str] = None):
        """Open CREST & Conformer Ensemble Explorer Dialog (Ctrl+Shift+E)."""
        from .dialog_conformer_ensemble import ConformerEnsembleDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else self.symbols
        traj_coords = getattr(self, "trajectory_coords", None)
        traj_energies = getattr(self, "trajectory_energies", None)
        orig_coords = np.array(self.coords, copy=True) if len(self.coords) > 0 else None

        dlg = ConformerEnsembleDialog(
            parent=self,
            filepath=filepath,
            symbols=symbols if traj_coords else None,
            trajectory_coords=traj_coords,
            trajectory_energies=traj_energies,
        )

        def _on_preview(p_syms, p_coords):
            if hasattr(self, "viewer") and self.viewer and len(p_coords) > 0:
                self.viewer.update_coords(p_coords)

        dlg.conformer_preview.connect(_on_preview)
        res = dlg.exec()
        # If user closed or rejected dialog without adopting, restore original active coordinates
        if (
            res != QtWidgets.QDialog.DialogCode.Accepted
            and orig_coords is not None
            and hasattr(self, "viewer")
            and self.viewer
        ):
            self.viewer.update_coords(orig_coords)

    def _on_open_irc_sweeper(self, pathway: Optional[Any] = None):
        """Open Interactive IRC Reaction Sweeper & Energy Profile Dialog (Ctrl+Shift+I)."""
        if isinstance(pathway, bool):
            pathway = None
        from .dialog_irc_sweeper import IRCReactionSweeperDialog
        from .irc_sweeper import assemble_irc_pathway

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else getattr(self, "symbols", [])
        traj_coords = getattr(self, "trajectory_coords", None)
        traj_energies = getattr(self, "trajectory_energies", None)
        qm_res = getattr(self, "_last_qm_res", None)

        if pathway is None:
            # Check if cached on last QM result
            pathway = getattr(qm_res, "irc_pathway", None)

        if pathway is None and traj_coords and len(traj_coords) > 1:
            # Build pathway from currently loaded trajectory
            e_ha = (
                [e / 27.211386245988 for e in traj_energies]
                if traj_energies
                else [float(i) for i in range(len(traj_coords))]
            )
            irc_pts = getattr(qm_res, "irc_path_points", None)
            pathway = assemble_irc_pathway(
                symbols=symbols,
                coords_list=traj_coords,
                energies_ha=e_ha,
                rxn_coords=irc_pts,
            )

        dlg = IRCReactionSweeperDialog(parent=self, viewer=self.viewer, pathway=pathway)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        self._irc_sweeper_dlg = dlg

    def _on_invert_chiral_center_at(self, atom_idx: int):
        """Select the target stereocenter atom and invert its chirality."""
        if 0 <= atom_idx < len(self.zatoms):
            self.viewer.selected_atom_idx = atom_idx
            self.viewer.multi_selected = [atom_idx]
            self._on_invert_stereocenter()

    def _on_invert_chirality(self):
        if not self.zatoms:
            return
        self._push_undo_state()
        for a in self.zatoms:
            a.dihedral = -a.dihedral
        self.table_widget.load_zatoms(self.zatoms)
        self.update_geometry_live()
        self.statusBar().showMessage("Inverted all dihedrals (enantiomer/chirality flipped)", 3000)

    def _on_invert_stereocenter(self):
        """Invert the chiral stereocenter configuration at selected atom or active selection."""
        from .controllers import FragmentController

        FragmentController(self).invert_stereocenter()

    def _on_fragment_category_changed(self, category: str):
        """Filter the fragment combo box by the chosen category."""
        from .controllers import FragmentController

        FragmentController(self).on_fragment_category_changed(category)

    def _on_save_custom_fragment(self):
        """Save the selected subgraph (or entire molecule) to the persistent Custom User Library."""
        from .controllers import FragmentController

        FragmentController(self).save_custom_fragment()

    def _update_frozen_buttons_ui(self):
        froz = set(getattr(self, "frozen_atoms", set()) or set())
        n_f = len(froz)
        if hasattr(self, "btn_unfreeze_all"):
            self.btn_unfreeze_all.setText(f"🔥 Unfreeze All ({n_f} frozen)")
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.frozen_atoms = froz
            self.viewer.update()

    def _on_freeze_selected_atoms(self):
        """Pin/freeze currently selected atoms during geometry optimization."""
        sel = self._get_ordered_selection()
        if not sel:
            QtWidgets.QMessageBox.information(
                self,
                "Freeze Selected Atoms",
                "Select one or more atoms in the 3D viewport (Click or Shift+Click) to freeze their coordinates during optimization.",
            )
            return
        if not hasattr(self, "frozen_atoms"):
            self.frozen_atoms = set()
        self.frozen_atoms.update(sel)
        self._update_frozen_buttons_ui()
        labels = ", ".join(f"{self.zatoms[i].symbol}{i + 1}" for i in sel)
        self.statusBar().showMessage(
            f"Frozen {len(self.frozen_atoms)} atom(s) ({labels}) for constrained geometry optimization.",
            4500,
        )

    def _on_unfreeze_all_atoms(self):
        """Clear all frozen atom constraints."""
        self.frozen_atoms = set()
        self._update_frozen_buttons_ui()
        self.statusBar().showMessage("Cleared all frozen atom constraints.", 3500)

    def _on_open_dihedral_scan_dialog(self):
        """Open interactive 1D Dihedral Rotor Conformer Scan dialog with embedded PES plotter."""
        from .controllers import FragmentController

        FragmentController(self).open_dihedral_scan_dialog()

    def _on_add_hydrogens(self):
        """Complete valence of selected atoms (or all atoms if none selected) by adding hydrogens geometrically."""
        if len(self.zatoms) == 0:
            QtWidgets.QMessageBox.information(
                self, "Add Hydrogens", "Please add at least one atom before completing valence."
            )
            return

        current_symbols = [a.symbol for a in self.zatoms]
        user_bonds = self._current_explicit_bonds()

        # Check if user has specific atoms selected (via 3D viewer or table widget)
        selected_indices = set()
        if getattr(self.viewer, "multi_selected", None):
            selected_indices.update(self.viewer.multi_selected)
        if getattr(self.viewer, "selected_atom_idx", None) is not None:
            selected_indices.add(self.viewer.selected_atom_idx)

        # Filter to valid indices
        target_indices = [i for i in sorted(list(selected_indices)) if 0 <= i < len(self.zatoms)]
        if len(target_indices) == 0:
            target_indices = None  # None indicates whole molecule

        old_bo = dict(getattr(self.viewer, "bond_orders", {}))
        new_symbols, new_coords, count_added = add_hydrogens_to_valence(
            current_symbols,
            self.coords,
            user_bonds=user_bonds,
            target_atom_indices=target_indices,
            user_bond_orders=old_bo,
        )
        if count_added == 0:
            if target_indices:
                selected_labels = ", ".join(f"{current_symbols[i]}{i + 1}" for i in target_indices)
                self.statusBar().showMessage(
                    f"Selected atom(s) ({selected_labels}) already have their valence fully satisfied!",
                    3500,
                )
            else:
                self.statusBar().showMessage(
                    "All atoms in the molecule already have their valence fully satisfied!", 3500
                )
            return

        self._push_undo_state()
        new_zatoms = cartesian_to_zmatrix(new_symbols, new_coords, user_bonds=user_bonds)
        self.set_molecule_from_zatoms(new_zatoms, exact_coords=new_coords)
        if old_bo:
            self.viewer.bond_orders = old_bo
            self.viewer.update()
        if target_indices:
            selected_labels = ", ".join(f"{current_symbols[i]}{i + 1}" for i in target_indices)
            self.statusBar().showMessage(
                f"Added {count_added} hydrogen(s) to selected atom(s) ({selected_labels})!", 4000
            )
        else:
            self.statusBar().showMessage(
                f"Completed valence: added {count_added} hydrogen atoms to molecule!", 4000
            )

    def _on_open_cycle_welder(self):
        """Open Molecular Cycle Welder & Ring Fusion Studio (Ctrl+Shift+W)."""
        from .controllers import RingController

        RingController(self).open_cycle_welder()

    def _on_open_cycle_welder_for_bond(self, u: int, v: int):
        """Select bond (u, v) and open Cycle Welder Dialog."""
        from .controllers import RingController

        RingController(self).open_cycle_welder_for_bond(u, v)
