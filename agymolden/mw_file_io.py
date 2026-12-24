"""Mixin modules extracted from MainWindow for clean separation of concerns."""

import copy
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore, QtWidgets

from .dialog_service import dialog_service
from .forcefield import (
    detect_bond_orders,
    detect_connectivity,
)
from .topology import (
    norm_bond,
)
from .zmatrix import (
    ZAtom,
    cartesian_to_zmatrix,
    parse_zmatrix_text,
)

log = logging.getLogger(__name__)


from .mw_file_io_export import FileIOFormatsMixin
from .mw_file_io_qm import FileIOQMAndTrajectoryMixin


class FileIOMixin(FileIOQMAndTrajectoryMixin, FileIOFormatsMixin):
    def _settings(self):
        from .session_state import get_settings

        return get_settings("AgyMol")

    def _last_dir(self) -> str:
        from .session_state import get_last_dir

        sess_dir = get_last_dir("")
        if sess_dir and os.path.isdir(sess_dir):
            return sess_dir
        val = self._settings().value("last_dir", "")
        if val and os.path.isdir(str(val)) and not str(val).startswith("/tmp"):
            return str(val)
        return os.path.abspath(".")

    def _remember_file(self, path: str):
        abs_path = os.path.abspath(path)
        self.current_file_path = abs_path
        from .session_state import set_last_dir

        set_last_dir(abs_path)
        s = self._settings()
        s.setValue("last_dir", os.path.dirname(abs_path))
        recent = s.value("recent_files", [])
        if not isinstance(recent, list):
            recent = []
        recent = [abs_path] + [p for p in recent if p != abs_path]
        s.setValue("recent_files", recent[:10])
        self._update_recent_files_menu()
        if hasattr(self, "mol_tab_bar") and self.mol_tab_bar is not None:
            idx = getattr(self, "_active_mol_tab_idx", 0)
            if 0 <= idx < self.mol_tab_bar.count():
                self.mol_tab_bar.setTabText(idx, os.path.basename(abs_path))

    def set_molecule_from_cartesian(
        self,
        symbols: List[str],
        coords: np.ndarray,
        user_bonds: Optional[List[Tuple[int, int]]] = None,
        strict_bonds: bool = False,
    ):
        """Convert Cartesian symbols and coordinates into Z-Matrix and update viewer/model."""
        arr = np.asarray(coords, dtype=np.float64)
        bonds = user_bonds if user_bonds is not None else detect_connectivity(symbols, arr)
        bo = detect_bond_orders(symbols, arr, bonds)
        zatoms = cartesian_to_zmatrix(symbols, arr, user_bonds=bonds, strict_bonds=strict_bonds)
        tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
        self.cross_bonds = {norm_bond(u, v) for u, v in bonds if norm_bond(u, v) not in tree}
        self.strict_topology = strict_bonds
        self.set_molecule_from_zatoms(zatoms, exact_coords=arr)
        self.viewer.bond_orders = bo
        self.viewer.auto_center()
        self.viewer.update()

    load_cartesian_molecule = set_molecule_from_cartesian

    def _update_recent_files_menu(self):
        menu = getattr(self, "menu_recent", None)
        if menu is None:
            return
        menu.clear()
        recent = self._settings().value("recent_files", [])
        if not isinstance(recent, list):
            recent = []
        existing = [p for p in recent if isinstance(p, str) and os.path.isfile(p)]
        if not existing:
            act = menu.addAction("(No recent files)")
            act.setEnabled(False)
            return
        for p in existing[:10]:
            act = menu.addAction(os.path.basename(p))
            act.setToolTip(p)
            act.triggered.connect(lambda checked=False, path=p: self.open_path(path))

    def _clear_stale_surfaces_and_qm_state(self, clear_molden: bool = True):
        """Clear 3D volumetric/orbital isosurfaces and stale QM metadata when starting or loading a new molecule."""
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.active_isosurfaces = []
            self.viewer.clear_surface_rect = None
            self.viewer.clear_surface_hovered = False
            self.viewer.custom_charges = None
            self.viewer.nuclear_forces = None
            if hasattr(self.viewer, "bond_orders"):
                self.viewer.bond_orders = {}
            self.viewer.update()
        self._current_rendered_mo_vol = None
        self._semiempirical_qm_props = None
        self._nonbonded_tree_edges = set()
        if clear_molden:
            self._active_molden_path = None
            self._active_molden_data = None
            self._companion_positron_molden_path = None
            if (
                hasattr(self, "_traj_timer")
                and self._traj_timer is not None
                and self._traj_timer.isActive()
            ):
                self._traj_timer.stop()
            if hasattr(self, "btn_traj_play") and self.btn_traj_play:
                self.btn_traj_play.setText("▶ Play")
            self.trajectory_coords = []
            self.trajectory_energies = []
            self.trajectory_symbols = []
            if hasattr(self, "slider_trajectory") and self.slider_trajectory:
                self.slider_trajectory.blockSignals(True)
                self.slider_trajectory.setRange(0, 0)
                self.slider_trajectory.setValue(0)
                self.slider_trajectory.blockSignals(False)
            if hasattr(self, "lbl_trajectory_step") and self.lbl_trajectory_step:
                self.lbl_trajectory_step.setText("Step 0/0")
            if hasattr(self, "lbl_trajectory_energy") and self.lbl_trajectory_energy:
                self.lbl_trajectory_energy.setText("")
            if hasattr(self, "sparkline_trajectory") and self.sparkline_trajectory:
                self.sparkline_trajectory.set_data([])
            if hasattr(self, "table_orbitals"):
                self.table_orbitals.setRowCount(0)
            if hasattr(self, "mo_ladder_widget") and self.mo_ladder_widget:
                self.mo_ladder_widget.set_orbitals([], homo_idx=None)
            if hasattr(self, "dos_widget") and self.dos_widget:
                self.dos_widget.set_orbitals([], homo_idx=None)
            if hasattr(self, "lbl_mo_status") and self.lbl_mo_status:
                self.lbl_mo_status.setText("No Molecular Orbitals loaded.")
            if hasattr(self, "lbl_mo_gap_badge") and self.lbl_mo_gap_badge:
                self.lbl_mo_gap_badge.setVisible(False)
            if hasattr(self, "grp_qm_summary") and self.grp_qm_summary:
                self.grp_qm_summary.setVisible(False)
            if hasattr(self, "grp_trajectory") and self.grp_trajectory:
                self.grp_trajectory.setVisible(False)

    def _on_new_molecule(self):
        """File > New: open an empty molecule in a new tab (reuse the current tab if it is already empty)."""
        if self.zatoms and hasattr(self, "mol_tab_bar") and self.mol_tab_bar is not None:
            self._on_new_mol_tab()
            self.statusBar().showMessage("New molecule tab", 3000)
            return
        self._on_clear_molecule()

    def _on_clear_molecule(self):
        """Clear the molecule in the current tab (undoable)."""
        if self.zatoms:
            self._push_undo_state()
        self.variables = {}
        self.cross_bonds = set()
        self.strict_topology = False
        self._clear_stale_surfaces_and_qm_state()
        self.set_molecule_from_zatoms([])
        self.statusBar().showMessage("Cleared molecule (empty workspace, ready for Add Line)", 3000)

    def _on_open_universal_file(self):
        """Universal file opener supporting Project bundles, QM logs, XYZ, Molden, ORCA (.molden.input, .gbw), Cube, and Z-Matrix files sorted newest-first."""
        dlg = QtWidgets.QFileDialog(
            self,
            "Open File (All Supported Molecular & QM Formats)",
            self._last_dir(),
            "All Supported Files (*.agyproj *.out *.log *.xyz *.pdb *.sdf *.mol *.sd *.mol2 *.cif *.molden.input *.molden *.molf *.gbw *.fchk *.fch *.cube *.gjf *.com *.lowdin *.zmat *.dat *.inp *.in *.py *.txt *.smi *.smiles *.inchi);;"
            "AgyMol Project Bundles (*.agyproj);;"
            "QM Output Logs & Checkpoints (*.out *.log *.output *.fchk *.fch);;"
            "Molden & ORCA Wavefunctions (*.molden.input *.molden *.molf *.gbw);;"
            "Molecular Structures & Crystals (*.xyz *.pdb *.sdf *.mol *.sd *.mol2 *.cif);;"
            "QM Input Decks (*.inp *.in *.gjf *.com *.lowdin *.py);;"
            "Gaussian Volumetric Grids (*.cube);;"
            "Z-Matrix & Input Files (*.zmat *.dat *.inp *.txt);;"
            "All Files (*)",
        )
        dlg.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
        dlg.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog, True)
        for proxy in dlg.findChildren(QtCore.QSortFilterProxyModel):
            proxy.sort(3, QtCore.Qt.SortOrder.DescendingOrder)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            selected = dlg.selectedFiles()
            if selected:
                self.open_path(selected[0])

    def _on_open_zmat(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Z-Matrix File",
            self._last_dir(),
            "Z-Matrix Files (*.zmat *.dat *.inp *.txt);;All Files (*)",
        )
        if path:
            self._load_zmat_path(path)

    def _load_zmat_path(self, path: str):
        try:
            with open(path, "r") as f:
                content = f.read()
            zatoms, vars_dict = parse_zmatrix_text(content)
            self._push_undo_state()
            self.cross_bonds = set()
            self.strict_topology = False
            self.variables = vars_dict
            self.set_molecule_from_zatoms(zatoms)
            self._remember_file(path)
            self.statusBar().showMessage(f"Loaded {os.path.basename(path)}", 4000)
        except (OSError, IOError, ValueError) as e:
            dialog_service.error(self, "Error Opening File", str(e), exc=e)

    def open_path(self, path: str):
        """Open a molecule file, choosing the loader from its extension."""
        low = path.lower()
        if not low.endswith((".cube", ".molden", ".molden.input", ".molf", ".gbw", ".agyproj")):
            self._clear_stale_surfaces_and_qm_state()
        if low.endswith(".agyproj"):
            self._load_project_bundle_path(path)
        elif low.endswith(".xyz"):
            self._load_xyz_path(path)
        elif low.endswith(".pdb"):
            self._load_pdb_path(path)
        elif low.endswith((".sdf", ".mol", ".sd")):
            self._load_sdf_path(path)
        elif low.endswith(".mol2"):
            self._load_mol2_path(path)
        elif low.endswith(".cif"):
            self._load_cif_path(path)
        elif low.endswith((".log", ".out", ".fchk", ".fch")):
            self._load_qm_log_path(path)
        elif low.endswith((".smi", ".smiles")):
            self._load_smiles_path(path)
        elif low.endswith(".inchi"):
            self._load_inchi_path(path)
        elif low.endswith(".cube"):
            self._load_cube_path(path)
        elif low.endswith((".molden", ".molden.input", ".molf", ".gbw")):
            self._load_molden_path(path)
        elif low.endswith((".gjf", ".com")):
            self._load_gaussian_input_path(path)
        elif low.endswith(".lowdin"):
            self._load_openlowdin_input_path(path)
        elif low.endswith(".py"):
            self._load_pyscf_script_path(path)
        elif low.endswith((".inp", ".in")):
            self._load_brorsen_inp_path(path)
        else:
            self._load_zmat_path(path)

    def _load_smiles_path(self, path: str):
        try:
            with open(path, "r") as f:
                content = f.read().strip().split()[0]
            self.load_from_smiles_or_inchi(content, name=os.path.basename(path))
            self._remember_file(path)
        except (OSError, IOError, ValueError) as e:
            dialog_service.error(self, "Error Opening SMILES", str(e), exc=e)

    def _load_inchi_path(self, path: str):
        try:
            with open(path, "r") as f:
                content = f.read().strip()
            self.load_from_smiles_or_inchi(content, name=os.path.basename(path))
            self._remember_file(path)
        except (OSError, IOError, ValueError) as e:
            dialog_service.error(self, "Error Opening InChI", str(e), exc=e)

    def load_from_smiles_or_inchi(self, text: str, name: str = "Structure"):
        """Generate 3D Cartesian + Z-matrix coordinates from a SMILES or InChI string."""
        from .chem_identifiers import parse_smiles_or_inchi_to_3d

        symbols, coords, bonds, bo = parse_smiles_or_inchi_to_3d(text)
        self._push_undo_state()
        self._clear_stale_surfaces_and_qm_state()
        self.variables = {}
        zatoms = cartesian_to_zmatrix(symbols, coords, user_bonds=bonds, strict_bonds=True)
        tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
        self.cross_bonds = {norm_bond(u, v) for u, v in bonds if norm_bond(u, v) not in tree}
        self.strict_topology = True
        self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
        self.viewer.bond_orders = bo
        self.viewer.update()
        self.statusBar().showMessage(
            f"Generated 3D structure for {name} ({len(symbols)} atoms).", 5000
        )

    def _on_prompt_smiles_or_inchi(self):
        """Prompt user for a chemical name, SMILES, or InChI and generate 3D structure."""
        text, ok = QtWidgets.QInputDialog.getText(
            self,
            "Build 3D Molecule from Chemical Name / SMILES / InChI",
            "Enter Chemical Name (e.g. ferrocene, aspirin, caffeine, bipyridine),\n"
            "SMILES (e.g. c1ccccc1, CC(=O)O), or InChI (Ctrl+I):",
            QtWidgets.QLineEdit.EchoMode.Normal,
            "",
        )
        if ok and text.strip():
            try:
                self.load_from_smiles_or_inchi(text.strip(), name=text.strip()[:30])
            except Exception as e:
                dialog_service.error(self, "Chemical Name / Identifier Error", str(e), exc=e)

    def _apply_2d_sketch_to_3d(self, syms, coords, bonds, bo):
        """Apply a 2D sketcher structure to the 3D viewport and Z-matrix/model state."""
        from .zmatrix import cartesian_to_zmatrix

        self._push_undo_state()
        self._clear_stale_surfaces_and_qm_state()
        self.variables = {}
        try:
            zatoms = cartesian_to_zmatrix(syms, coords, user_bonds=bonds, strict_bonds=bool(bonds))
            tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
            self.cross_bonds = {norm_bond(u, v) for u, v in bonds if norm_bond(u, v) not in tree}
            self.strict_topology = bool(bonds)
            self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
        except Exception:
            fallback_zatoms = [ZAtom(sym) for sym in syms]
            self.cross_bonds = {norm_bond(u, v) for u, v in bonds}
            self.strict_topology = bool(bonds)
            self.zatoms = fallback_zatoms
            self.coords = np.copy(coords)
            self.viewer.set_molecule(syms, coords, user_bonds=bonds)
            if hasattr(self, "table_widget"):
                self.table_widget.load_zatoms(fallback_zatoms)
            if hasattr(self, "model") and self.model is not None:
                self.model.zatoms = list(fallback_zatoms)
                self.model.coords = np.copy(coords)
                self.model.cross_bonds = set(self.cross_bonds)
                self.model.strict_topology = self.strict_topology
                self.model.structure_changed.emit()
                self.model.topology_changed.emit()
            self._sync_raw_text()
            self._update_chemical_summary()

        if hasattr(self.viewer, "bond_orders"):
            self.viewer.bond_orders = bo
        self.viewer.auto_center()
        self.viewer.update()
        self.statusBar().showMessage(
            f"Converted 2D sketch to 3D structure ({len(syms)} atoms).", 4000
        )

    def _sync_3d_to_2d_pane(self):
        """Project the current 3D molecule into the embedded 2D sketcher pane."""
        if not hasattr(self, "sketcher_2d_pane") or self.sketcher_2d_pane is None:
            return
        if not getattr(self, "zatoms", None) or len(self.zatoms) == 0:
            return
        syms = [a.symbol for a in self.zatoms]
        coords = np.asarray(self.coords, dtype=np.float64)
        bonds = list(getattr(self.viewer, "bonds", []))
        bo = dict(getattr(self.viewer, "bond_orders", {}))
        if self.sketcher_2d_pane.canvas.load_from_3d(syms, coords, bonds, bond_orders=bo):
            self.sketcher_2d_pane._update_live_smiles()

    def _on_auto_h_toggled(self, checked: bool):
        """Sync the left-pane Adjust H toggle with the 2D sketcher and viewer status."""
        self._update_viewer_drag_label()
        pane = getattr(self, "sketcher_2d_pane", None)
        if (
            pane is not None
            and hasattr(pane, "chk_add_hs")
            and pane.chk_add_hs.isChecked() != bool(checked)
        ):
            pane.chk_add_hs.setChecked(bool(checked))

    def _on_2d_add_hs_toggled(self, checked: bool):
        """Sync the 2D sketcher hydrogen toggle back to the left-pane Adjust H checkbox."""
        if hasattr(self, "chk_auto_h") and self.chk_auto_h.isChecked() != bool(checked):
            self.chk_auto_h.blockSignals(True)
            self.chk_auto_h.setChecked(bool(checked))
            self.chk_auto_h.blockSignals(False)
            self._update_viewer_drag_label()

    def _on_toggle_2d_3d_split(self, checked: Optional[bool] = None):
        """Toggle MolView-style two-pane 3D (left) + 2D Sketcher (right) view inside the right stack."""
        from .dialog_2d_sketcher import Sketcher2DPane

        if not hasattr(self, "sketcher_2d_pane") or self.sketcher_2d_pane is None:
            self.sketcher_2d_pane = Sketcher2DPane(self, embedded=True)
            if hasattr(self, "chk_auto_h"):
                self.sketcher_2d_pane.chk_add_hs.setChecked(self.chk_auto_h.isChecked())
            self.sketcher_2d_pane.chk_add_hs.toggled.connect(self._on_2d_add_hs_toggled)
            self.sketcher_2d_pane.structure_generated.connect(self._apply_2d_sketch_to_3d)
            self.sketcher_2d_pane.sync_from_3d_requested.connect(self._sync_3d_to_2d_pane)
            self.sketcher_2d_pane.switch_to_inspector_requested.connect(
                lambda: self._on_toggle_2d_3d_split(False)
            )
            if hasattr(self, "right_stack") and self.right_stack is not None:
                self.right_stack.addWidget(self.sketcher_2d_pane)

        is_currently_2d = (
            hasattr(self, "right_stack")
            and self.right_stack is not None
            and not self.right_stack.isHidden()
            and self.right_stack.currentWidget() is self.sketcher_2d_pane
        )
        show = (not is_currently_2d) if checked is None else bool(checked)

        if hasattr(self, "right_stack") and self.right_stack is not None:
            if show:
                self._on_toggle_right_pane(True)
                self.right_stack.setCurrentWidget(self.sketcher_2d_pane)
                if len(self.sketcher_2d_pane.canvas.atoms) == 0 and getattr(self, "zatoms", None):
                    self._sync_3d_to_2d_pane()
                if hasattr(self, "main_splitter") and self.main_splitter is not None:
                    total_w = max(900, self.main_splitter.width(), self.width() - 20)
                    self.main_splitter.setSizes([total_w // 2, total_w // 2])
            else:
                self.right_stack.setCurrentWidget(self.right_container)

        if hasattr(self, "btn_2d_3d_split") and self.btn_2d_3d_split.isChecked() != show:
            self.btn_2d_3d_split.blockSignals(True)
            self.btn_2d_3d_split.setChecked(show)
            self.btn_2d_3d_split.blockSignals(False)

    def _on_toggle_right_pane(self, checked: Optional[bool] = None):
        """Show Z-Matrix/Inspector panel (switching back from 2D Sketcher if active) or hide/show it."""
        target = getattr(self, "right_stack", None) or getattr(self, "right_container", None)
        if target is None:
            return
        pane_2d = getattr(self, "sketcher_2d_pane", None)
        if (
            getattr(self, "right_stack", None) is not None
            and pane_2d is not None
            and self.right_stack.currentWidget() is pane_2d
            and checked is not True
        ):
            # User clicked ◧ Z-Mat while 2D Sketcher was active: switch back to Z-Matrix/Inspector & keep visible
            self.right_stack.setCurrentWidget(self.right_container)
            self.right_stack.setVisible(True)
            if hasattr(self, "btn_2d_3d_split"):
                self.btn_2d_3d_split.blockSignals(True)
                self.btn_2d_3d_split.setChecked(False)
                self.btn_2d_3d_split.blockSignals(False)
            if hasattr(self, "btn_toggle_right_pane"):
                self.btn_toggle_right_pane.blockSignals(True)
                self.btn_toggle_right_pane.setChecked(True)
                self.btn_toggle_right_pane.blockSignals(False)
            return

        show = target.isHidden() if checked is None else bool(checked)
        if show and hasattr(self, "dock_manager"):
            for dock in getattr(self.dock_manager, "docks", {}).values():
                if (
                    not dock.isFloating()
                    and self.dockWidgetArea(dock) == QtCore.Qt.DockWidgetArea.RightDockWidgetArea
                ):
                    dock.hide()
        target.setVisible(show)
        if show and hasattr(self, "splitter") and self.splitter is not None:
            sizes = self.splitter.sizes()
            if len(sizes) >= 2 and sizes[-1] < 120:
                total = max(600, sum(sizes))
                right_w = max(360, int(total * 0.36))
                self.splitter.setSizes([max(240, total - right_w), right_w])
        if (
            hasattr(self, "btn_toggle_right_pane")
            and self.btn_toggle_right_pane.isChecked() != show
        ):
            self.btn_toggle_right_pane.blockSignals(True)
            self.btn_toggle_right_pane.setChecked(show)
            self.btn_toggle_right_pane.blockSignals(False)
        detached = getattr(self, "_detached_right_window", None)
        if detached is not None:
            if show:
                detached.show()
                detached.raise_()
            else:
                detached.hide()
        if (
            not os.environ.get("PYTEST_CURRENT_TEST")
            or os.environ.get("AGYMOLDEN_TEST_PERSIST_UI") == "1"
        ):
            try:
                from .session_state import get_settings

                get_settings("Preferences").setValue("ui/show_right_pane", bool(show))
            except Exception:
                pass

    def _on_toggle_detach_right_pane(self):
        """Detach the Z-Matrix / Inspector pane into a floating window, or re-dock it back into the main splitter."""
        stack = getattr(self, "right_stack", None)
        splitter = getattr(self, "main_splitter", None)
        if stack is None or splitter is None:
            return

        detached = getattr(self, "_detached_right_window", None)
        if detached is not None:
            # Re-dock into main_splitter
            self._detached_right_window = None
            try:
                detached.layout().removeWidget(stack)
            except Exception:
                pass
            splitter.addWidget(stack)
            stack.setVisible(True)
            detached.close()
            detached.deleteLater()
            if hasattr(self, "btn_detach_inspector"):
                self.btn_detach_inspector.setText("↗")
                self.btn_detach_inspector.setToolTip(
                    "Detach Inspector panel into a floating window (click again to re-dock)"
                )
            return

        # Detach into a resizable non-modal floating window with full minimize/maximize/fullscreen support
        win = QtWidgets.QDialog(self)
        win.setWindowTitle("AgyMol — Z-Matrix & Inspector")
        win.setWindowFlags(
            win.windowFlags()
            | QtCore.Qt.WindowType.WindowMinimizeButtonHint
            | QtCore.Qt.WindowType.WindowMaximizeButtonHint
        )
        win.setModal(False)
        win.resize(max(420, stack.width()), max(560, stack.height()))
        lay = QtWidgets.QVBoxLayout(win)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(stack)
        stack.setVisible(True)

        def _redock_on_close(_res=0):
            if getattr(self, "_detached_right_window", None) is win:
                self._on_toggle_detach_right_pane()

        win.finished.connect(_redock_on_close)
        self._detached_right_window = win
        if hasattr(self, "btn_detach_inspector"):
            self.btn_detach_inspector.setText("↙")
            self.btn_detach_inspector.setToolTip(
                "Re-dock Inspector panel back into the main window"
            )
        win.show()

    def _open_inspector_tab(self, tab_name: str) -> bool:
        """Ensure the Inspector pane is visible and switch directly to the tab matching *tab_name*."""
        self._on_toggle_right_pane(True)
        if (
            getattr(self, "right_stack", None) is not None
            and getattr(self, "right_container", None) is not None
        ):
            self.right_stack.setCurrentWidget(self.right_container)
        tabs = getattr(self, "tabs", None)
        if tabs is None:
            return False
        needle = tab_name.strip().lower()
        for i in range(tabs.count()):
            if needle in tabs.tabText(i).lower():
                tabs.setCurrentIndex(i)
                return True
        return False

    def _on_copy_camera_view(self):
        """Copy the current 3D camera orientation, zoom, and pan as JSON to clipboard."""
        import json

        if not hasattr(self, "viewer") or not hasattr(self.viewer, "get_camera_state"):
            return
        payload = json.dumps(self.viewer.get_camera_state())
        QtWidgets.QApplication.clipboard().setText(payload)
        self.statusBar().showMessage("Copied 3D camera view to clipboard.", 3000)

    def _on_paste_camera_view(self):
        """Restore a copied 3D camera orientation, zoom, and pan from clipboard."""
        import json

        if not hasattr(self, "viewer") or not hasattr(self.viewer, "set_camera_state"):
            return
        txt = QtWidgets.QApplication.clipboard().text().strip()
        try:
            state = json.loads(txt)
        except Exception:
            self.statusBar().showMessage(
                "Clipboard does not contain a valid AgyMol camera view.", 3500
            )
            return
        if self.viewer.set_camera_state(state):
            if hasattr(self, "btn_camera_proj"):
                self.btn_camera_proj.setText("Ortho" if self.viewer.is_orthographic else "Persp")
            self.statusBar().showMessage("Applied copied 3D camera view.", 3000)
        else:
            self.statusBar().showMessage("Clipboard camera data was invalid.", 3500)

    def _on_open_user_manual(self):
        """Display USER_MANUAL.md (or STUDENT_GUIDE.md) inside a clean scrollable viewer."""
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        doc_path = None
        for fname in ("USER_MANUAL.md", "STUDENT_GUIDE.md"):
            cand = os.path.join(root_dir, fname)
            if os.path.isfile(cand):
                doc_path = cand
                break
        if not doc_path:
            QtWidgets.QMessageBox.information(
                self, "User Manual", "USER_MANUAL.md was not found in the application directory."
            )
            return
        with open(doc_path, "r", encoding="utf-8", errors="replace") as f:
            md_text = f.read()
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"AgyMol — {os.path.basename(doc_path)}")
        dlg.resize(820, 620)
        layout = QtWidgets.QVBoxLayout(dlg)
        browser = QtWidgets.QTextBrowser(dlg)
        browser.setOpenExternalLinks(True)
        browser.setMarkdown(md_text)
        layout.addWidget(browser, 1)
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        layout.addWidget(btn_close, alignment=QtCore.Qt.AlignmentFlag.AlignRight)
        dlg.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        self._user_manual_dlg = dlg
        dlg.show()
        dlg.raise_()

    def _on_toggle_simple_mode(self, checked: Optional[bool] = None):
        """Toggle Simple Mode to hide advanced QM toolbars and specialist ribbon controls."""
        simple = (not getattr(self, "_simple_mode", False)) if checked is None else bool(checked)
        self._simple_mode = simple
        if hasattr(self, "toolbar_qm") and self.toolbar_qm is not None:
            self.toolbar_qm.setVisible(not simple)
        for attr in (
            "btn_ribbon_tweezers",
            "btn_auto_relax",
            "chk_impose_symmetry",
            "combo_view_sym_group",
            "btn_orient_sym",
        ):
            w = getattr(self, attr, None)
            if w is not None:
                w.setVisible(not simple)
        for m in getattr(self, "_advanced_menus", []):
            try:
                m.menuAction().setVisible(not simple)
            except Exception:
                pass
        if hasattr(self, "act_simple_mode") and self.act_simple_mode.isChecked() != simple:
            self.act_simple_mode.blockSignals(True)
            self.act_simple_mode.setChecked(simple)
            self.act_simple_mode.blockSignals(False)
        try:
            from .session_state import get_settings

            get_settings("Preferences").setValue("ui/simple_mode", simple)
        except Exception:
            pass
        self.statusBar().showMessage(
            "Simple Mode enabled (advanced QM panels hidden)." if simple else "Full Mode enabled.",
            3000,
        )

    def _update_welcome_banner(self):
        """Keep the redundant Get Started banner hidden so the 3D canvas is always full-height."""
        if hasattr(self, "welcome_banner") and self.welcome_banner is not None:
            self.welcome_banner.setVisible(False)

    def _snapshot_current_mol_tab(self) -> Dict[str, Any]:
        """Capture deep state of the active molecule workspace tab."""

        zatoms_copy = [copy.copy(a) for a in getattr(self, "zatoms", [])]
        cam = self.viewer.get_camera_state() if hasattr(self.viewer, "get_camera_state") else None
        return {
            "zatoms": zatoms_copy,
            "coords": np.array(self.coords, copy=True)
            if getattr(self, "coords", None) is not None
            else np.empty((0, 3)),
            "variables": dict(getattr(self, "variables", {})),
            "cross_bonds": set(getattr(self, "cross_bonds", set())),
            "strict_topology": bool(getattr(self, "strict_topology", False)),
            "bond_orders": dict(getattr(self.viewer, "bond_orders", {})),
            "file_path": getattr(self, "current_file_path", None),
            "last_qm_log_path": getattr(self, "_last_loaded_qm_log_path", None),
            "trajectory_coords": [
                np.array(c, copy=True) for c in (getattr(self, "trajectory_coords", None) or [])
            ],
            "trajectory_energies": list(getattr(self, "trajectory_energies", None) or []),
            "trajectory_symbols": list(getattr(self, "trajectory_symbols", None) or []),
            "trajectory_step": self.slider_trajectory.value()
            if hasattr(self, "slider_trajectory")
            else 0,
            "camera": cam,
        }

    def _restore_mol_tab(self, snap: Dict[str, Any]):
        """Restore a molecule workspace tab snapshot."""
        self._clear_stale_surfaces_and_qm_state()
        zatoms = snap.get("zatoms", [])
        coords = snap.get("coords")
        self.variables = dict(snap.get("variables", {}))
        self.cross_bonds = set(snap.get("cross_bonds", set()))
        self.strict_topology = bool(snap.get("strict_topology", False))
        self.current_file_path = snap.get("file_path")
        self._last_loaded_qm_log_path = snap.get("last_qm_log_path")

        if zatoms:
            self.set_molecule_from_zatoms(
                zatoms,
                exact_coords=coords if coords is not None and len(coords) == len(zatoms) else None,
            )
            if hasattr(self.viewer, "bond_orders"):
                self.viewer.bond_orders = dict(snap.get("bond_orders", {}))
        else:
            self.zatoms = []
            self.coords = np.empty((0, 3), dtype=np.float64)
            self.viewer.set_molecule([], np.empty((0, 3), dtype=np.float64))
            if hasattr(self, "table_widget"):
                self.table_widget.load_zatoms([])
            self._sync_raw_text()
            self._update_chemical_summary()

        traj_coords = snap.get("trajectory_coords") or []
        traj_energies = snap.get("trajectory_energies") or []
        traj_symbols = snap.get("trajectory_symbols") or []
        if (
            len(traj_coords) > 1
            and hasattr(self, "grp_trajectory")
            and hasattr(self, "slider_trajectory")
        ):
            self.trajectory_coords = [np.array(c, copy=True) for c in traj_coords]
            self.trajectory_energies = list(traj_energies)
            self.trajectory_symbols = list(traj_symbols)
            n_steps = len(self.trajectory_coords)
            step = max(0, min(n_steps - 1, int(snap.get("trajectory_step", n_steps - 1))))
            self.grp_trajectory.setVisible(True)
            self.slider_trajectory.blockSignals(True)
            self.slider_trajectory.setRange(0, n_steps - 1)
            self.slider_trajectory.setValue(step)
            self.slider_trajectory.blockSignals(False)
            if hasattr(self, "lbl_trajectory_step"):
                self.lbl_trajectory_step.setText(f"Step {step + 1}/{n_steps}")
            if hasattr(self, "sparkline_trajectory"):
                self.sparkline_trajectory.set_data(self.trajectory_energies, active_step=step)
            self._on_trajectory_slider_changed(step)

        cam = snap.get("camera")
        if cam and hasattr(self.viewer, "set_camera_state"):
            self.viewer.set_camera_state(cam)
        self._update_welcome_banner()
        if (
            hasattr(self, "sketcher_2d_pane")
            and self.sketcher_2d_pane is not None
            and hasattr(self, "right_stack")
            and self.right_stack is not None
            and not self.right_stack.isHidden()
            and self.right_stack.currentWidget() is self.sketcher_2d_pane
        ):
            if zatoms:
                self._sync_3d_to_2d_pane()
            else:
                self.sketcher_2d_pane.canvas.atoms.clear()
                self.sketcher_2d_pane.canvas.bonds.clear()
                self.sketcher_2d_pane.canvas.update()
                self.sketcher_2d_pane._update_live_smiles()

    def _on_new_mol_tab(self):
        """Create and switch to a new empty molecule workspace tab."""
        if not hasattr(self, "mol_tab_bar") or self.mol_tab_bar is None:
            return
        cur_idx = getattr(self, "_active_mol_tab_idx", 0)
        if 0 <= cur_idx < len(self._mol_tabs):
            self._mol_tabs[cur_idx] = self._snapshot_current_mol_tab()
        self._mol_tabs.append({})
        new_idx = len(self._mol_tabs) - 1
        self.mol_tab_bar.blockSignals(True)
        self.mol_tab_bar.addTab(f"Molecule {new_idx + 1}")
        self.mol_tab_bar.setCurrentIndex(new_idx)
        self.mol_tab_bar.blockSignals(False)
        self._active_mol_tab_idx = new_idx
        self._restore_mol_tab({})

    def _on_switch_mol_tab(self, idx: int):
        """Switch between open molecule workspace tabs."""
        if not hasattr(self, "_mol_tabs") or idx < 0 or idx >= len(self._mol_tabs):
            return
        cur_idx = getattr(self, "_active_mol_tab_idx", 0)
        if idx == cur_idx:
            return
        if 0 <= cur_idx < len(self._mol_tabs):
            self._mol_tabs[cur_idx] = self._snapshot_current_mol_tab()
        self._active_mol_tab_idx = idx
        self._restore_mol_tab(self._mol_tabs[idx])

    def _on_close_mol_tab(self, idx: int):
        """Close a molecule workspace tab (keeping at least 1 tab open)."""
        if not hasattr(self, "_mol_tabs") or idx < 0 or idx >= len(self._mol_tabs):
            return
        if len(self._mol_tabs) <= 1:
            self._mol_tabs[0] = {}
            self.mol_tab_bar.setTabText(0, "Molecule 1")
            self._restore_mol_tab({})
            return
        cur_idx = getattr(self, "_active_mol_tab_idx", 0)
        self._mol_tabs.pop(idx)
        self.mol_tab_bar.blockSignals(True)
        self.mol_tab_bar.removeTab(idx)
        new_idx = min(cur_idx if idx > cur_idx else max(0, cur_idx - 1), len(self._mol_tabs) - 1)
        self.mol_tab_bar.setCurrentIndex(new_idx)
        self.mol_tab_bar.blockSignals(False)
        self._active_mol_tab_idx = new_idx
        if idx == cur_idx:
            self._restore_mol_tab(self._mol_tabs[new_idx])

    def _on_open_2d_sketcher(self):
        """Open 2D Molecular Bond-Line Sketcher (Ctrl+Shift+K)."""
        from .dialog_2d_sketcher import MoleculeSketcher2DDialog

        dlg = MoleculeSketcher2DDialog(self)
        if hasattr(self, "chk_auto_h"):
            dlg._pane.chk_add_hs.setChecked(self.chk_auto_h.isChecked())
        dlg._pane.chk_add_hs.toggled.connect(self._on_2d_add_hs_toggled)
        dlg.structure_generated.connect(self._apply_2d_sketch_to_3d)
        dlg.exec()

    def _on_open_esp_2d_dialog(self):
        """Open 2D Electrostatic Potential (ESP) Contour Slicer Dialog."""
        from .dialog_esp_2d import ESP2DContourDialog

        molden_path = getattr(self, "_active_molden_path", None)
        if not molden_path:
            last_res = getattr(self, "_last_calculation_results", {})
            if last_res.get("molden_file") and os.path.isfile(last_res["molden_file"]):
                molden_path = last_res["molden_file"]
                self._active_molden_path = molden_path
        if not molden_path and hasattr(self, "_volumetric_dlg") and self._volumetric_dlg:
            molden_path = getattr(self._volumetric_dlg, "current_molden_path", None) or getattr(
                self._volumetric_dlg, "_active_molden_path", None
            )
        if (
            not molden_path
            and hasattr(self, "current_file_path")
            and self.current_file_path
            and self.current_file_path.endswith((".molden", ".molden.input"))
        ):
            molden_path = self.current_file_path

        if not molden_path or not os.path.isfile(molden_path):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Select Molden Wavefunction File for 2D ESP",
                self._last_dir(),
                "Molden Files (*.molden *.molden.input);;All Files (*)",
            )
            if not path:
                return
            molden_path = path

        try:
            dlg = ESP2DContourDialog(self, molden_path)
            dlg.setWindowModality(QtCore.Qt.WindowModality.NonModal)
            self._esp_2d_dlg = dlg
            dlg.show()
            dlg.raise_()
        except Exception as e:
            log.exception("Error launching 2D ESP Contour Dialog")
            QtWidgets.QMessageBox.critical(
                self, "2D ESP Error", f"Failed to compute 2D ESP slice:\n{e}"
            )

    def _on_open_multiwfn_dialog(self):
        """Open the Multiwfn Electronic Structure & Wavefunction Analysis Dialog."""
        from .dialog_multiwfn import MultiwfnAnalysisDialog

        molden_path = getattr(self, "_active_molden_path", None)
        if not molden_path:
            last_res = getattr(self, "_last_calculation_results", {})
            if last_res.get("molden_file") and os.path.isfile(last_res["molden_file"]):
                molden_path = last_res["molden_file"]
                self._active_molden_path = molden_path
        if not molden_path and hasattr(self, "_volumetric_dlg") and self._volumetric_dlg:
            molden_path = self._volumetric_dlg.current_molden_path
        if not molden_path:
            # Check last loaded qm log for matching molden
            last_log = getattr(self, "_last_loaded_qm_log_path", None)
            if last_log and os.path.isfile(last_log):
                stem = os.path.splitext(last_log)[0]
                for ext in (".molden.input", ".molden", "_electrons.molden"):
                    if os.path.isfile(stem + ext):
                        molden_path = stem + ext
                        break

        dlg = MultiwfnAnalysisDialog(self, molden_path=molden_path, viewer=self.viewer)
        dlg.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        self._multiwfn_dlg = dlg
        dlg.show()
        dlg.raise_()

    def _on_open_volumetric_dialog(self, target_tab: Optional[str] = None):
        """Open Volumetric Grid & Isosurface Controller Dialog."""
        if target_tab == "esp":
            from .controllers import OrbitalController

            if getattr(self, "_active_molden_path", None) and os.path.isfile(
                str(self._active_molden_path)
            ):
                OrbitalController(self).quick_view_esp_map()
                return
        from .dialog_volumetric import VolumetricSurfaceDialog

        dlg = getattr(self, "_volumetric_dlg", None)
        if dlg is None:
            dlg = VolumetricSurfaceDialog(self, viewer=self.viewer)
            self._volumetric_dlg = dlg

            def on_surface_updated(meshes, opacity):
                self.viewer.active_isosurfaces = meshes
                self.viewer.surface_opacity = opacity
                self.viewer.update()

            def on_load_mol(syms, crds):
                self._push_undo_state()
                bonds = detect_connectivity(syms, crds)
                bo = detect_bond_orders(syms, crds, bonds)
                zatoms = cartesian_to_zmatrix(syms, crds, user_bonds=bonds, strict_bonds=True)
                self.set_molecule_from_zatoms(zatoms, exact_coords=crds)
                self.viewer.bond_orders = bo
                self.viewer.update()

            dlg.surface_updated.connect(on_surface_updated)
            dlg.load_molecule_requested.connect(on_load_mol)

        dlg.setModal(False)
        dlg.setWindowFlags(
            dlg.windowFlags()
            | QtCore.Qt.WindowType.Window
            | QtCore.Qt.WindowType.WindowMinimizeButtonHint
            | QtCore.Qt.WindowType.WindowMaximizeButtonHint
        )
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_open_preferences(self):
        """Open user Preferences configuration dialog."""
        from .dialog_preferences import PreferencesDialog

        dlg = PreferencesDialog(self)
        dlg.exec()

    def _load_cube_path(self, path: str):
        if hasattr(self, "set_interaction_mode"):
            self.set_interaction_mode("inspect")
        self._on_open_volumetric_dialog()
        if hasattr(self, "_volumetric_dlg"):
            self._volumetric_dlg.load_cube_path(path)
            self._remember_file(path)

    def _load_molden_path(self, path: str):
        if hasattr(self, "set_interaction_mode"):
            self.set_interaction_mode("inspect")
        self._on_open_volumetric_dialog()
        if hasattr(self, "_volumetric_dlg"):
            self._volumetric_dlg.load_molden_path(path)
            self._remember_file(path)
            actual_path = path
            if os.path.isfile(actual_path):
                try:
                    self.load_orbitals_from_molden(actual_path, auto_render=False)
                except Exception:
                    log.debug("Ignored exception loading orbitals into MO tab", exc_info=True)
                try:
                    from .volumetric import parse_molden_file

                    m_data = parse_molden_file(actual_path)
                    if m_data:
                        if (
                            getattr(m_data, "vibrations", None) is not None
                            and m_data.vibrations.n_modes > 0
                        ):
                            self._apply_vibrations((m_data.coords, m_data.vibrations))
                        orbitals_list = getattr(m_data, "orbitals", None) or getattr(
                            m_data, "mos", None
                        )
                        if hasattr(self, "_update_qm_summary_banner") and orbitals_list:
                            occ_mos = [
                                mo
                                for mo in orbitals_list
                                if getattr(mo, "occupancy", getattr(mo, "occup", 0.0)) > 0.1
                            ]
                            virt_mos = [
                                mo
                                for mo in orbitals_list
                                if getattr(mo, "occupancy", getattr(mo, "occup", 0.0)) <= 0.1
                            ]
                            homo_ev = occ_mos[-1].energy * 27.211386245988 if occ_mos else None
                            lumo_ev = virt_mos[0].energy * 27.211386245988 if virt_mos else None
                            from .qm_log_parser import QMLogParseResult

                            m_res = QMLogParseResult(
                                program_name="Molden",
                                symbols=m_data.symbols,
                                trajectory_coords=[m_data.coords],
                                trajectory_energies=[],
                                vibrational_analysis=getattr(m_data, "vibrations", None),
                                homo_ev=homo_ev,
                                lumo_ev=lumo_ev,
                            )
                            self._update_qm_summary_banner(m_res)
                except Exception:
                    log.debug("Ignored exception loading vibrations from Molden", exc_info=True)

    def open_paths(self, paths: List[str]):
        """Open one or more dropped/selected files, loading structures before surface/orbital overlays."""
        valid = [p for p in paths if p and os.path.isfile(p)]
        if not valid:
            return
        overlay_exts = (".cube", ".molden", ".molden.input", ".molf", ".gbw")
        primary = [p for p in valid if not p.lower().endswith(overlay_exts)]
        overlays = [p for p in valid if p.lower().endswith(overlay_exts)]
        ordered = primary + overlays
        for p in ordered:
            self.open_path(p)
        if len(ordered) > 1 and hasattr(self, "statusBar"):
            self.statusBar().showMessage(f"Loaded {len(ordered)} files via drag & drop.", 4500)

    def _extract_dropped_paths(self, mime_data) -> List[str]:
        """Extract existing local file paths from Qt QMimeData (URLs or file:// text)."""
        paths: List[str] = []
        if mime_data is None:
            return paths
        if mime_data.hasUrls():
            for url in mime_data.urls():
                if url.isLocalFile():
                    lp = url.toLocalFile()
                    if lp and os.path.isfile(lp) and lp not in paths:
                        paths.append(lp)
        elif mime_data.hasText():
            for raw_line in mime_data.text().splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("file://"):
                    lp = QtCore.QUrl(line).toLocalFile()
                else:
                    lp = line
                if lp and os.path.isfile(lp) and lp not in paths:
                    paths.append(lp)
        return paths

    def dragEnterEvent(self, event):
        if self._extract_dropped_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._extract_dropped_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = self._extract_dropped_paths(event.mimeData())
        if paths:
            self.open_paths(paths)
            event.acceptProposedAction()
        else:
            event.ignore()
