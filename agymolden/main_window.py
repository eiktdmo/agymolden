"""Main application window for AgyMol: Modern Molden-inspired Z-Matrix Generator & Editor."""

import copy
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

log = logging.getLogger(__name__)

from .alignment import (
    RigidFrame,
    apply_rigid_frame,
    capture_rigid_frame,
)
from .elements import ELEMENT_DATA, get_atomic_number
from .forcefield import (
    adjust_hydrogens_to_valence,
    detect_bond_orders,
    get_cov_radius,
)
from .fragments import FRAGMENTS, SAMPLE_MOLECULES
from .molecule_model import MoleculeModel
from .mw_calculations import CalculationsMixin
from .mw_editing import EditingMixin
from .mw_file_io import FileIOMixin
from .mw_geometry_sliders import GeometrySlidersMixin
from .mw_reorder import ReorderMixin
from .mw_theme_and_shortcuts import ThemeAndShortcutsMixin
from .mw_ui import DARK_THEME_QSS, UIMixin
from .symmetry import (
    PointGroupResult,
    find_available_symmetries,
)
from .table_view import ZMatrixTableWidget
from .vibrations import VibrationalAnalysis
from .zmatrix import (
    ZAtom,
    _split_var,
    apply_variables,
    calculate_angle,
    calculate_bond_distance,
    calculate_dihedral,
    cartesian_to_zmatrix,
    format_zmatrix_text,
    parse_zmatrix_text,
    sync_variables_from_atoms,
    zmatrix_to_cartesian,
)


class MainWindow(
    UIMixin,
    EditingMixin,
    CalculationsMixin,
    FileIOMixin,
    ReorderMixin,
    GeometrySlidersMixin,
    ThemeAndShortcutsMixin,
    QtWidgets.QMainWindow,
):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AgyMol - Z-Matrix Molecular Builder")
        self.setWindowFlags(
            self.windowFlags()
            | QtCore.Qt.WindowType.WindowMinimizeButtonHint
            | QtCore.Qt.WindowType.WindowMaximizeButtonHint
        )
        # Screen-bounded initial size without finite maximumSize so Windows Maximize remains enabled
        screen = QtWidgets.QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1280, 850)
        self.resize(min(1280, avail.width()), min(850, avail.height()))
        self.setAcceptDrops(True)
        # Theme stylesheet is applied once in _restore_window_state() at end of __init__

        # Core molecule state (delegated to self.model as single source of truth)
        self.model = MoleculeModel(self)
        self.zatoms: List[ZAtom] = []
        self.coords: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.variables: Dict[str, float] = {}

        # Undo / Redo stacks
        self.undo_stack: List[Tuple[List[ZAtom], np.ndarray, Dict[str, float]]] = []
        self.redo_stack: List[Tuple[List[ZAtom], np.ndarray, Dict[str, float]]] = []

        # Vibrational modes analysis state
        self.vibrational_analysis: Optional[VibrationalAnalysis] = None

        # Cross-bonds / ring closures outside the Z-matrix spanning tree
        self.cross_bonds: set = set()
        # When True, the bond graph is exactly tree bonds + cross_bonds (no distance guessing)
        self.strict_topology: bool = False
        # Optional rigid-body coordinate frame (preserves XYZ or user-aligned orientation)
        self._rigid_frame: Optional[RigidFrame] = None
        # Frozen atom indices (pinned in 3D space during geometry optimization)
        self.frozen_atoms: set = set()
        # Last selected coordination / hybridization template from Periodic Table
        self.last_coordination_template: str = "auto"

        # State for atom and fragment addition
        self.pending_new_element: Optional[str] = None
        self.pending_picks_needed: int = 0
        # Memory state for clipboard / last selected item to paste on double-click
        self.last_added_element: Optional[str] = None
        self.stored_fragment: Optional[Dict] = None
        self.last_added_fragment: Optional[Dict] = None
        self.last_item_type: Optional[str] = None  # None, "element", or "fragment"
        self.pending_add_atom_mode: bool = False
        self._current_sym_res: Optional[PointGroupResult] = None
        self.symmetry_imposed: bool = False
        self.imposed_sym_res: Optional[PointGroupResult] = None
        self.reorder_mode_active: bool = False
        self.reorder_picks: List[int] = []
        self.partial_reorder_mode: Optional[str] = None
        self.partial_reorder_picks: List[int] = []

        self._init_ui()
        self._create_menus()
        self._create_toolbar()
        self._update_viewer_drag_label()
        if hasattr(self, "apply_custom_shortcuts"):
            self.apply_custom_shortcuts()
        try:
            from .session_state import get_settings

            prefs = get_settings("Preferences")
            imp = prefs.value("viewport/impostors", prefs.value("viewport/modern_shaders", True, type=bool), type=bool)
            ssao = prefs.value("viewport/ssao", True, type=bool)
            dcue = prefs.value("viewport/depth_cue", True, type=bool)
            sym_ov = prefs.value("viewport/symmetry_overlay", False, type=bool)
            self.viewer.enable_impostors = bool(imp)
            self.viewer.enable_ssao = bool(ssao)
            self.viewer.depth_cue = bool(dcue)
            self.viewer.show_symmetry_elements = bool(sym_ov)
            for attr, val in (
                ("act_toggle_impostors", imp),
                ("act_toggle_ssao", ssao),
                ("act_toggle_depth_cue", dcue),
                ("act_toggle_symmetry_overlay", sym_ov),
            ):
                act = getattr(self, attr, None)
                if act is not None:
                    act.blockSignals(True)
                    act.setChecked(bool(val))
                    act.blockSignals(False)
        except Exception:
            pass

        # Install event filter on this window so Ctrl+Z / Ctrl+Y always fire regardless of focused child widget
        self.installEventFilter(self)

        # Agemacs-style Ctrl+Arrow pane width/height shortcuts across all child widgets
        self._pane_resize_shortcuts = []
        for seq, direction in (
            ("Ctrl+Left", "left"),
            ("Ctrl+Right", "right"),
            ("Ctrl+Up", "up"),
            ("Ctrl+Down", "down"),
        ):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.setContext(QtCore.Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(lambda d=direction: self._on_ctrl_arrow_resize(d))
            self._pane_resize_shortcuts.append(sc)

        # Restore window geometry & state from previous session
        self._restore_window_state()
        # Default to clean canvas-only startup (Inspector pane collapsed; F9 or Analyze menu opens it)
        if hasattr(self, "_on_toggle_right_pane"):
            self._on_toggle_right_pane(False)
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                from .session_state import get_settings

                if get_settings("Preferences").value("ui/simple_mode", False, type=bool):
                    self._on_toggle_simple_mode(True)
            except Exception:
                pass

        # Start with no molecule (empty workspace, like Molden)
        self.set_molecule_from_zatoms([])

        # Auto-save timer (every 60 seconds)
        self._autosave_timer = QtCore.QTimer(self)
        self._autosave_timer.setInterval(60000)
        self._autosave_timer.timeout.connect(self._auto_save_session)
        self._autosave_timer.start()

        # Check for previous crashed / unsaved session
        QtCore.QTimer.singleShot(600, self._check_and_prompt_crash_recovery)

        # Check for first-launch onboarding tour
        QtCore.QTimer.singleShot(1200, self._check_first_run_tour)

        # Start companion IPC server for agemacs <-> AgyMol integration
        from agymolden.companion import start_agymolden_ipc

        start_agymolden_ipc(self)

    @property
    def zatoms(self) -> List[ZAtom]:
        return self.model.zatoms

    @zatoms.setter
    def zatoms(self, val: List[ZAtom]):
        self.model.zatoms = val

    @property
    def coords(self) -> np.ndarray:
        return self.model.coords

    @coords.setter
    def coords(self, val: np.ndarray):
        self.model.coords = np.asarray(val, dtype=np.float64)

    @property
    def variables(self) -> Dict[str, float]:
        return self.model.variables

    @variables.setter
    def variables(self, val: Dict[str, float]):
        self.model.variables = val

    @property
    def cross_bonds(self) -> set:
        return self.model.cross_bonds

    @cross_bonds.setter
    def cross_bonds(self, val: set):
        self.model.cross_bonds = set(val)

    @property
    def strict_topology(self) -> bool:
        return self.model.strict_topology

    @strict_topology.setter
    def strict_topology(self, val: bool):
        self.model.strict_topology = bool(val)

    @property
    def event_bus(self):
        try:
            from .events import get_event_bus

            return get_event_bus()
        except Exception:
            return None

    def _auto_save_session(self):
        """Silently auto-save current molecule state and calculation history to a hidden project recovery file."""
        if not getattr(self, "zatoms", None):
            return
        try:
            cache_dir = QtCore.QStandardPaths.writableLocation(
                QtCore.QStandardPaths.StandardLocation.AppDataLocation
            )
            os.makedirs(cache_dir, exist_ok=True)
            recovery_path = os.path.join(cache_dir, "autosave_recovery.agyproj")

            from .project_bundle import save_project_bundle

            calc_hist = getattr(self, "calculation_history", [])
            viewer_st = {
                "theme": getattr(self, "current_theme", "white"),
                "style": getattr(self, "current_style", "Ball & Stick"),
                "show_labels": getattr(self.viewer, "show_atom_labels", False),
            }
            save_project_bundle(
                filepath=recovery_path,
                zatoms=self.zatoms,
                coords=self.coords,
                variables=self.variables,
                cross_bonds=list(self.cross_bonds),
                calculation_history=calc_hist,
                viewer_state=viewer_st,
                metadata={"title": "Autosave Recovery", "num_atoms": len(self.zatoms)},
            )
        except Exception as e:
            log.debug("Autosave recovery write failed: %s", e)

    def _check_and_prompt_crash_recovery(self):
        """Check if an autosaved session exists from an abnormal exit and prompt the user to recover."""
        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        ):
            return
        try:
            cache_dir = QtCore.QStandardPaths.writableLocation(
                QtCore.QStandardPaths.StandardLocation.AppDataLocation
            )
            recovery_path = os.path.join(cache_dir, "autosave_recovery.agyproj")
            legacy_recovery = os.path.join(cache_dir, "autosave_recovery.zmat")

            target_recovery = None
            if os.path.isfile(recovery_path) and os.path.getsize(recovery_path) > 10:
                target_recovery = recovery_path
            elif os.path.isfile(legacy_recovery) and os.path.getsize(legacy_recovery) > 10:
                target_recovery = legacy_recovery

            if target_recovery:
                settings = self._settings()
                if not settings.value("clean_shutdown", True, type=bool):
                    reply = QtWidgets.QMessageBox.question(
                        self,
                        "🔄 Recover Previous Session?",
                        "AgyMol detected an unsaved session from your previous run.\n\n"
                        "Would you like to restore your full molecular model, Z-matrix, and calculation history?",
                        QtWidgets.QMessageBox.StandardButton.Yes
                        | QtWidgets.QMessageBox.StandardButton.No,
                        QtWidgets.QMessageBox.StandardButton.Yes,
                    )
                    if reply == QtWidgets.QMessageBox.StandardButton.Yes:
                        self.open_path(target_recovery)
                        self.statusBar().showMessage(
                            "Recovered unsaved session from previous run.", 4000
                        )
            settings = self._settings()
            settings.setValue("clean_shutdown", False)
        except Exception as e:
            log.debug("Crash recovery check failed: %s", e)

    @property
    def annotation_overlay(self):
        if getattr(self, "_annotation_overlay", None) is None:
            from .annotation_overlay import AnnotationOverlay

            host = getattr(self, "_annotation_host", None) or self.centralWidget() or self
            self._annotation_overlay = AnnotationOverlay(host)
        return self._annotation_overlay

    @annotation_overlay.setter
    def annotation_overlay(self, value):
        self._annotation_overlay = value

    def _restore_window_state(self):
        settings = self._settings()
        geom = settings.value("main_window_geom")
        if geom:
            self.restoreGeometry(geom)
        if not self.isMaximized():
            screen = self.screen() or QtWidgets.QApplication.primaryScreen()
            if screen is not None:
                avail = screen.availableGeometry()
                if self.width() > avail.width() or self.height() > avail.height():
                    self.resize(
                        min(self.width(), avail.width()), min(self.height(), avail.height())
                    )
        state = settings.value("main_window_state")
        if state:
            self.restoreState(state)
        saved_theme = settings.value("color_theme", "white")
        self.set_color_theme(str(saved_theme) if saved_theme in ("dark", "white") else "dark")
        from .annotation_overlay import install_global_annotation_shortcut

        install_global_annotation_shortcut()
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                from .session_state import get_settings

                show_right = get_settings("Preferences").value(
                    "ui/show_right_pane", False, type=bool
                )
                self._on_toggle_right_pane(bool(show_right))
            except Exception:
                pass

    def closeEvent(self, event: QtGui.QCloseEvent):
        settings = self._settings()
        settings.setValue("main_window_geom", self.saveGeometry())
        settings.setValue("main_window_state", self.saveState())
        settings.setValue("clean_shutdown", True)
        super().closeEvent(event)

    def _push_undo_state(self):
        """Push current molecule state onto the undo stack and clear redo stack."""
        state = (
            [copy.deepcopy(a) for a in self.zatoms],
            np.copy(self.coords),
            dict(self.variables),
            self._topology_snapshot(),
        )
        self.undo_stack.append(state)
        # Limit stack size to 50
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self._update_undo_redo_actions()

    def _is_2d_sketcher_focused(self) -> bool:
        """Return True when the embedded 2D | 3D sketcher pane is active and holds keyboard focus."""
        pane = getattr(self, "sketcher_2d_pane", None)
        split_btn = getattr(self, "btn_2d_3d_split", None)
        if (
            pane is None
            or split_btn is None
            or not split_btn.isChecked()
            or not pane.isVisibleTo(self)
        ):
            return False
        focus_w = QtWidgets.QApplication.focusWidget()
        return bool(focus_w is not None and (focus_w is pane or pane.isAncestorOf(focus_w)))

    def undo(self):
        """Undo last molecular modification (routes to 2D sketcher when focused in 2D | 3D mode)."""
        if self._is_2d_sketcher_focused():
            self.sketcher_2d_pane._on_undo()
            self.statusBar().showMessage("2D Sketcher Undo.", 2500)
            return
        if not self.undo_stack:
            self.statusBar().showMessage("Nothing to undo.", 2500)
            return
        # Current state goes onto redo stack
        current_state = (
            [copy.deepcopy(a) for a in self.zatoms],
            np.copy(self.coords),
            dict(self.variables),
            self._topology_snapshot(),
        )
        self.redo_stack.append(current_state)
        if len(self.redo_stack) > 50:
            self.redo_stack.pop(0)

        prev_zatoms, prev_coords, prev_vars, *topo = self.undo_stack.pop()
        self._restore_state(prev_zatoms, prev_coords, prev_vars, topo[0] if topo else None)
        self._update_undo_redo_actions()
        self.statusBar().showMessage("Undo: Restored previous state.", 3000)

    def redo(self):
        """Redo last undone molecular modification (routes to 2D sketcher when focused in 2D | 3D mode)."""
        if self._is_2d_sketcher_focused():
            self.sketcher_2d_pane._on_redo()
            self.statusBar().showMessage("2D Sketcher Redo.", 2500)
            return
        if not self.redo_stack:
            self.statusBar().showMessage("Nothing to redo.", 2500)
            return
        current_state = (
            [copy.deepcopy(a) for a in self.zatoms],
            np.copy(self.coords),
            dict(self.variables),
            self._topology_snapshot(),
        )
        self.undo_stack.append(current_state)
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

        next_zatoms, next_coords, next_vars, *topo = self.redo_stack.pop()
        self._restore_state(next_zatoms, next_coords, next_vars, topo[0] if topo else None)
        self._update_undo_redo_actions()
        self.statusBar().showMessage("Redo: Restored next state.", 3000)

    def _topology_snapshot(self):
        rf = self._rigid_frame.copy() if getattr(self, "_rigid_frame", None) is not None else None
        return (
            set(self.cross_bonds),
            bool(getattr(self, "strict_topology", False)),
            dict(getattr(self.viewer, "bond_orders", {})),
            rf,
            set(getattr(self, "frozen_atoms", set())),
        )

    def _restore_state(
        self, zatoms: List[ZAtom], coords: np.ndarray, variables: Dict[str, float], topo=None
    ):
        if topo is not None:
            self.cross_bonds = set(topo[0])
            self.strict_topology = topo[1]
            self.viewer.bond_orders = dict(topo[2])
            self._rigid_frame = topo[3].copy() if len(topo) > 3 and topo[3] is not None else None
            self.frozen_atoms = set(topo[4]) if len(topo) > 4 and topo[4] is not None else set()
        else:
            self.cross_bonds, self.strict_topology, self._rigid_frame = set(), False, None
            self.frozen_atoms = set()
        if hasattr(self, "_update_frozen_buttons_ui"):
            self._update_frozen_buttons_ui()
        self.zatoms = zatoms
        self.coords = np.copy(coords)
        self.variables = variables
        symbols = [a.symbol for a in zatoms]
        self.viewer.selected_atom_idx = None
        self.viewer.multi_selected = []
        self.viewer.highlighted_feature_atoms = {}
        n_at = len(zatoms)
        ub = [(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None and a.ref1 < i]
        ub += [b for b in self.cross_bonds if b[0] < n_at and b[1] < n_at]
        self.viewer.strict_bonds = self.strict_topology
        self.viewer.set_molecule(symbols, self.coords, user_bonds=ub)
        self.table_widget.load_zatoms(zatoms)
        if hasattr(self, "model") and self.model is not None:
            self.model.zatoms = list(zatoms)
            self.model.coords = np.copy(self.coords)
            self.model.variables = dict(getattr(self, "variables", {}))
            self.model.cross_bonds = set(getattr(self, "cross_bonds", set()))
            self.model.strict_topology = bool(getattr(self, "strict_topology", False))
            self.model.structure_changed.emit()
            self.model.topology_changed.emit()
        self._sync_raw_text()
        self._update_adjust_panel()
        self._update_chemical_summary()
        if len(zatoms) > 0:
            try:
                tol = self.spin_sym_tol.value() if hasattr(self, "spin_sym_tol") else 0.15
                avail = find_available_symmetries(symbols, self.coords, base_tolerance=tol)
                prev_sym = None
                if (
                    getattr(self, "symmetry_imposed", False)
                    and getattr(self, "imposed_sym_res", None) is not None
                ):
                    prev_sym = self.imposed_sym_res.symbol
                elif getattr(self, "_current_sym_res", None) is not None:
                    prev_sym = self._current_sym_res.symbol
                chosen_entry = (
                    next((item for item in avail if item[0] == prev_sym), None)
                    if prev_sym
                    else None
                )
                if chosen_entry is None:
                    chosen_entry = next((item for item in avail if item[2] == "detected"), avail[0])
                res, role_tag = chosen_entry[1], chosen_entry[2]
                self._current_sym_res = res
                self._populate_available_symmetries(avail, selected_symbol=chosen_entry[0])
                self._refresh_symmetry_ui(res, role_tag=role_tag)
                if getattr(self, "symmetry_imposed", False):
                    self.imposed_sym_res = res
            except Exception as e:
                log.warning(
                    f"Failed to auto-detect/refresh symmetry on restore: {e}", exc_info=True
                )
        elif len(zatoms) == 0 and getattr(self, "symmetry_imposed", False):
            self.set_impose_symmetry(False)

        try:
            bus = getattr(self, "event_bus", None)
            if bus:
                if len(zatoms) > 0:
                    bus.molecule_loaded.emit(
                        symbols, self.coords, getattr(self, "current_file_path", "") or "Molecule"
                    )
                else:
                    bus.molecule_cleared.emit()
        except (RuntimeError, AttributeError):
            pass

    def _update_undo_redo_actions(self):
        can_undo = len(self.undo_stack) > 0
        can_redo = len(self.redo_stack) > 0
        if hasattr(self, "act_undo"):
            self.act_undo.setEnabled(can_undo)
        if hasattr(self, "act_redo"):
            self.act_redo.setEnabled(can_redo)
        if hasattr(self, "btn_undo"):
            self.btn_undo.setEnabled(can_undo)
        if hasattr(self, "btn_redo"):
            self.btn_redo.setEnabled(can_redo)

    @property
    def symbols(self) -> List[str]:
        """Convenience property returning element symbols for all atoms in the active molecule."""
        return [a.symbol for a in self.zatoms] if hasattr(self, "zatoms") and self.zatoms else []

    def set_molecule_from_zatoms(
        self,
        zatoms: List[ZAtom],
        exact_coords: Optional[np.ndarray] = None,
        preserve_frame: bool = False,
    ):
        prev_symbols = [a.symbol for a in getattr(self, "zatoms", [])]
        prev_coords = np.asarray(getattr(self, "coords", np.empty((0, 3))), dtype=np.float64)

        self.zatoms = zatoms
        if len(zatoms) == 0:
            self._rigid_frame = None
            self.coords = np.empty((0, 3), dtype=np.float64)
        elif exact_coords is not None and len(exact_coords) == len(zatoms):
            self.coords = np.array(exact_coords, dtype=np.float64)
            self._rigid_frame = capture_rigid_frame(zatoms, self.coords)
        else:
            local_coords = zmatrix_to_cartesian(zatoms)
            if preserve_frame and getattr(self, "_rigid_frame", None) is not None:
                self.coords = apply_rigid_frame(local_coords, self._rigid_frame)
            else:
                self._rigid_frame = None
                self.coords = local_coords
        symbols = [a.symbol for a in zatoms]

        structure_modified = (
            prev_symbols != symbols
            or prev_coords.shape != self.coords.shape
            or (len(self.coords) > 0 and float(np.max(np.abs(prev_coords - self.coords))) > 1e-4)
        )

        # Extract user bonds from Z-matrix (sanitized: no H-H bonds, no non-bonded distance references)
        user_bonds = []
        is_pure_h2 = len(zatoms) == 2 and symbols[0] == "H" and symbols[1] == "H"
        for idx, a in enumerate(zatoms):
            if a.ref1 is not None and a.ref1 < idx:
                s_ref = symbols[a.ref1]
                s_cur = symbols[idx]
                if s_ref == "X" or s_cur == "X":
                    continue
                if s_ref == "H" and s_cur == "H" and not is_pure_h2:
                    continue
                if (min(a.ref1, idx), max(a.ref1, idx)) in getattr(
                    self, "_nonbonded_tree_edges", set()
                ):
                    continue
                if not getattr(self, "strict_topology", False) and len(self.coords) == len(symbols):
                    d = float(np.linalg.norm(self.coords[a.ref1] - self.coords[idx]))
                    r_cov_max = (get_cov_radius(s_ref) + get_cov_radius(s_cur)) * 1.38 + 0.25
                    if d > r_cov_max:
                        continue
                user_bonds.append((a.ref1, idx))

        # Include persistent cross_bonds (filtered to valid atom indices)
        n_atoms = len(zatoms)
        if hasattr(self, "frozen_atoms"):
            self.frozen_atoms = {i for i in self.frozen_atoms if 0 <= i < n_atoms}
        if hasattr(self, "_update_frozen_buttons_ui"):
            self._update_frozen_buttons_ui()
        if hasattr(self, "cross_bonds"):
            valid_cross = set()
            for u, v in self.cross_bonds:
                if 0 <= u < n_atoms and 0 <= v < n_atoms and u != v:
                    valid_cross.add((min(u, v), max(u, v)))
                    b_pair = (min(u, v), max(u, v))
                    if b_pair not in user_bonds:
                        user_bonds.append(b_pair)
            self.cross_bonds = valid_cross

        self.vibrational_analysis = None
        if hasattr(self, "table_vibrations"):
            self.table_vibrations.setRowCount(0)
            self.btn_play_vibration.setEnabled(False)
            self.btn_stop_vibration.setEnabled(False)
            self.lbl_vib_info.setText("Click 'Calculate Frequencies' to analyze normal modes.")

        if structure_modified:
            if getattr(self.viewer, "active_isosurfaces", None):
                self.viewer.active_isosurfaces = []
                self.viewer.clear_surface_rect = None
                self.viewer.clear_surface_hovered = False
            self._current_rendered_mo_vol = None
            self._semiempirical_qm_props = None
            if prev_symbols != symbols:
                self._active_molden_path = None
                self._active_molden_data = None
                self._companion_positron_molden_path = None
                if hasattr(self, "table_orbitals"):
                    self.table_orbitals.setRowCount(0)
                if hasattr(self, "lbl_mo_status") and self.lbl_mo_status:
                    self.lbl_mo_status.setText("No Molecular Orbitals loaded.")
                if hasattr(self, "lbl_mo_gap_badge") and self.lbl_mo_gap_badge:
                    self.lbl_mo_gap_badge.setVisible(False)

        self.viewer.highlighted_feature_atoms = {}
        self.viewer.strict_bonds = bool(getattr(self, "strict_topology", False))
        self.viewer.set_molecule(symbols, self.coords, user_bonds=user_bonds)

        self.table_widget.load_zatoms(zatoms)
        if hasattr(self, "model") and self.model is not None:
            self.model.zatoms = list(zatoms)
            self.model.coords = np.copy(self.coords)
            self.model.variables = dict(getattr(self, "variables", {}))
            self.model.cross_bonds = set(getattr(self, "cross_bonds", set()))
            self.model.strict_topology = bool(getattr(self, "strict_topology", False))
            self.model.structure_changed.emit()
            self.model.topology_changed.emit()
        self._sync_raw_text()
        self._update_adjust_panel()
        self._update_chemical_summary()
        if len(zatoms) > 0:
            try:
                tol = self.spin_sym_tol.value() if hasattr(self, "spin_sym_tol") else 0.15
                avail = find_available_symmetries(symbols, self.coords, base_tolerance=tol)
                prev_sym = None
                if (
                    getattr(self, "symmetry_imposed", False)
                    and getattr(self, "imposed_sym_res", None) is not None
                ):
                    prev_sym = self.imposed_sym_res.symbol
                elif getattr(self, "_current_sym_res", None) is not None:
                    prev_sym = self._current_sym_res.symbol
                chosen_entry = (
                    next((item for item in avail if item[0] == prev_sym), None)
                    if prev_sym
                    else None
                )
                if chosen_entry is None:
                    chosen_entry = next((item for item in avail if item[2] == "detected"), avail[0])
                res, role_tag = chosen_entry[1], chosen_entry[2]
                self._current_sym_res = res
                self._populate_available_symmetries(avail, selected_symbol=chosen_entry[0])
                self._refresh_symmetry_ui(res, role_tag=role_tag)
                if getattr(self, "symmetry_imposed", False):
                    self.imposed_sym_res = res
            except Exception as e:
                log.warning(
                    f"Failed to auto-detect/refresh symmetry on restore: {e}", exc_info=True
                )
        elif len(zatoms) == 0 and getattr(self, "symmetry_imposed", False):
            self.set_impose_symmetry(False)

        try:
            bus = getattr(self, "event_bus", None)
            if bus:
                if len(zatoms) > 0:
                    bus.molecule_loaded.emit(
                        symbols, self.coords, getattr(self, "current_file_path", "") or "Molecule"
                    )
                else:
                    bus.molecule_cleared.emit()
        except (RuntimeError, AttributeError):
            pass

    def update_geometry_live(self):
        """Recompute 3D coordinates from zatoms and refresh viewport without camera reset."""
        local_coords = zmatrix_to_cartesian(self.zatoms)
        if getattr(self, "_rigid_frame", None) is not None and len(local_coords) > 0:
            self.coords = apply_rigid_frame(local_coords, self._rigid_frame)
        else:
            self.coords = local_coords
        self.viewer.symbols = [a.symbol for a in self.zatoms]
        user_bonds = []
        is_pure_h2 = (
            len(self.zatoms) == 2
            and self.viewer.symbols[0] == "H"
            and self.viewer.symbols[1] == "H"
        )
        for idx, a in enumerate(self.zatoms):
            if a.ref1 is not None and a.ref1 < idx:
                s_ref = self.viewer.symbols[a.ref1]
                s_cur = self.viewer.symbols[idx]
                if s_ref == "X" or s_cur == "X":
                    continue
                if s_ref == "H" and s_cur == "H" and not is_pure_h2:
                    continue
                if (min(a.ref1, idx), max(a.ref1, idx)) in getattr(
                    self, "_nonbonded_tree_edges", set()
                ):
                    continue
                if len(self.coords) == len(self.viewer.symbols):
                    d = float(np.linalg.norm(self.coords[a.ref1] - self.coords[idx]))
                    r_cov_max = (get_cov_radius(s_ref) + get_cov_radius(s_cur)) * 1.38 + 0.25
                    if d > r_cov_max:
                        continue
                user_bonds.append((a.ref1, idx))
        if hasattr(self, "cross_bonds"):
            n_at = len(self.zatoms)
            for u, v in self.cross_bonds:
                if 0 <= u < n_at and 0 <= v < n_at:
                    b_pair = (min(u, v), max(u, v))
                    if b_pair not in user_bonds:
                        user_bonds.append(b_pair)
        self.viewer.update_coords(self.coords, user_bonds=user_bonds)
        self._sync_raw_text()
        self._update_chemical_summary()
        try:
            bus = getattr(self, "event_bus", None)
            if bus:
                bus.geometry_changed.emit(self.coords)
        except (RuntimeError, AttributeError):
            pass

    def _update_chemical_summary(self):
        """Update the permanent molecular formula and weight status in real time."""
        if hasattr(self, "_update_welcome_banner"):
            self._update_welcome_banner()
        if not hasattr(self, "lbl_chem_summary"):
            return
        symbols = [a.symbol for a in self.zatoms if a.symbol != "X"]
        if not symbols:
            self.lbl_chem_summary.setText("Empty Molecule")
            return

        from collections import Counter

        counts = Counter(symbols)
        # Hill system: C first, then H, then alphabetical
        hill_order = []
        if "C" in counts:
            hill_order.append("C")
        if "H" in counts:
            hill_order.append("H")
        for sym in sorted(counts.keys()):
            if sym not in ("C", "H"):
                hill_order.append(sym)

        subscript_map = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
        formula_parts = []
        for sym in hill_order:
            cnt = counts[sym]
            cnt_str = str(cnt).translate(subscript_map) if cnt > 1 else ""
            formula_parts.append(f"{sym}{cnt_str}")
        formula = "".join(formula_parts)

        # Molecular Weight & Total Electrons
        mw = 0.0
        n_electrons = 0
        for sym, cnt in counts.items():
            if sym == "X":
                continue
            info = ELEMENT_DATA.get(sym, {})
            m = info.get("mass", info.get("atomic_mass", 0.0))
            mw += cnt * float(m)
            n_electrons += cnt * get_atomic_number(sym)

        # Aromaticity detection
        aro_str = ""
        try:
            from .aromatic import find_aromatic_rings

            bonds_list = list(getattr(self.viewer, "bonds", []))
            if not bonds_list:
                n_b = len(self.zatoms)
                for idx, a in enumerate(self.zatoms):
                    if a.ref1 is not None and a.ref1 < idx:
                        bonds_list.append((a.ref1, idx))
                if hasattr(self, "cross_bonds"):
                    for u, v in self.cross_bonds:
                        if u < n_b and v < n_b:
                            bonds_list.append((min(u, v), max(u, v)))
                for i in range(min(n_b, len(self.coords))):
                    for j in range(i + 1, min(n_b, len(self.coords))):
                        if (i, j) not in bonds_list and (j, i) not in bonds_list:
                            d = float(np.linalg.norm(self.coords[i] - self.coords[j]))
                            sum_r = get_cov_radius(self.zatoms[i].symbol) + get_cov_radius(
                                self.zatoms[j].symbol
                            )
                            if d <= sum_r * 1.25:
                                bonds_list.append((i, j))
            aro_rings = find_aromatic_rings(
                [a.symbol for a in self.zatoms], self.coords, bonds_list
            )
            if aro_rings:
                r_cnt = len(aro_rings)
                aro_str = f"  |  <span style='color: #10b981; font-weight: bold;'>🌿 Aromatic ({r_cnt} ring{'s' if r_cnt > 1 else ''})</span>"
        except Exception:
            aro_str = ""

        # Fast steric clash detection (atoms closer than 58% of covalent radii sum or < 0.70 A)
        from .spatial_index import find_steric_clashes

        symbols_all = [a.symbol for a in self.zatoms]
        active_bonds = (
            set(self._current_explicit_bonds())
            if hasattr(self, "_current_explicit_bonds")
            else None
        )
        raw_clashes = find_steric_clashes(
            symbols_all,
            self.coords,
            bonds=active_bonds,
            threshold_ratio=0.58,
            min_absolute_dist=0.70,
        )
        clashes = [(c[0], c[1], c[2], c[3], c[4]) for c in raw_clashes]

        clash_str = ""
        if clashes:
            c_lead = clashes[0]
            clash_str = f"  <span style='color: #ef4444; font-weight: bold;'>⚠️ {len(clashes)} Clash! ({c_lead[2]}{c_lead[0] + 1}-{c_lead[3]}{c_lead[1] + 1}: {c_lead[4]:.2f}Å)</span>"
            self.lbl_chem_summary.setToolTip(
                "Steric clashes detected! Atoms are unphysically close, which may cause QM or force field calculations to fail.\n"
                + "\n".join(
                    f"  • {c[2]}{c[0] + 1} and {c[3]}{c[1] + 1}: distance {c[4]:.3f} Å"
                    for c in clashes[:5]
                )
            )
            if hasattr(self, "btn_preflight_badge"):
                self.btn_preflight_badge.setText("⚠️ Clash")
                self.btn_preflight_badge.setStyleSheet(
                    "background-color: #dc2626; color: white; font-size: 11px; font-weight: bold; border-radius: 3px; padding: 2px 4px;"
                )
                self.btn_preflight_badge.setToolTip(
                    f"Pre-flight Warning: {len(clashes)} severe atomic clash(es) detected (< 0.70 Å). Click to inspect."
                )
        else:
            self.lbl_chem_summary.setToolTip(
                f"{formula} ({len(symbols)} atoms, {n_electrons} electrons, molecular weight {mw:.3f} g/mol)"
            )
            if hasattr(self, "btn_preflight_badge"):
                if len(symbols) == 0:
                    self.btn_preflight_badge.setText("⚪ Empty")
                    self.btn_preflight_badge.setStyleSheet(
                        "background-color: #0284c7; color: white; font-size: 11px; font-weight: bold; border-radius: 3px; padding: 2px 4px;"
                    )
                    self.btn_preflight_badge.setToolTip("Pre-flight: No atoms in molecule.")
                else:
                    self.btn_preflight_badge.setText("🟢 Ready")
                    self.btn_preflight_badge.setStyleSheet(
                        "background-color: #15803d; color: white; font-size: 11px; font-weight: bold; border-radius: 3px; padding: 2px 4px;"
                    )
                    self.btn_preflight_badge.setToolTip(
                        f"Pre-flight OK: {formula} ready for calculations (No clashes detected)."
                    )

        self.lbl_chem_summary.setText(
            f"{formula}  |  MW: {mw:.2f} g/mol  |  {n_electrons} e⁻  |  {len(symbols)} atoms{aro_str}{clash_str}"
        )
        self._update_env_badge()

    def _update_env_badge(self):
        """Update the status bar QM engine / Python environment badge."""
        if not hasattr(self, "lbl_active_env"):
            return
        from .qm_detect import detect_qm_executable

        orca_info = detect_qm_executable("orca")
        if orca_info.found:
            self.lbl_active_env.setText("⚡ ORCA: Ready")
            self.lbl_active_env.setStyleSheet(
                "background-color: #064e3b; color: #34d399; border: 1px solid #059669; "
                "border-radius: 3px; padding: 1px 6px; font-weight: bold; font-size: 11px; margin-right: 6px;"
            )
            self.lbl_active_env.setToolTip(
                f"Active QM: ORCA found at {orca_info.resolved_path}. Click to configure engines."
            )
        else:
            self.lbl_active_env.setText("⚠️ QM: No Local ORCA")
            self.lbl_active_env.setStyleSheet(
                "background-color: #451a03; color: #fbbf24; border: 1px solid #d97706; "
                "border-radius: 3px; padding: 1px 6px; font-weight: bold; font-size: 11px; margin-right: 6px;"
            )
            self.lbl_active_env.setToolTip(
                "ORCA not found in PATH. Click to select path or configure remote SSH execution."
            )

    def load_preset_molecule(self, name: str):
        if name in SAMPLE_MOLECULES:
            self._push_undo_state()
            if hasattr(self, "_clear_stale_surfaces_and_qm_state"):
                self._clear_stale_surfaces_and_qm_state()
            if hasattr(self.viewer, "bond_orders"):
                self.viewer.bond_orders = {}
            self.cross_bonds = set()
            self.strict_topology = False
            text = SAMPLE_MOLECULES[name]
            zatoms, vars_dict = parse_zmatrix_text(text)
            self.variables = vars_dict
            self.set_molecule_from_zatoms(zatoms)
            if len(zatoms) > 0 and hasattr(self.viewer, "bond_orders"):
                syms = [a.symbol for a in zatoms]
                detected_bo = detect_bond_orders(syms, self.coords, list(self.viewer.bonds))
                self.viewer.bond_orders = {
                    (min(u, v), max(u, v)): o for (u, v), o in detected_bo.items() if o != 1
                }
                if hasattr(self.viewer, "_sanitize_bond_orders"):
                    self.viewer._sanitize_bond_orders()
                self.viewer.update()
            self.statusBar().showMessage(f"Loaded preset: {name}", 4000)

    def _sync_raw_text(self):
        if self.variables:
            self.variables = sync_variables_from_atoms(self.zatoms, self.variables)
        txt = format_zmatrix_text(self.zatoms, self.variables)
        if hasattr(self, "text_raw_zmat"):
            self.text_raw_zmat.blockSignals(True)
            self.text_raw_zmat.setPlainText(txt)
            self.text_raw_zmat.blockSignals(False)

        if (
            hasattr(self, "text_raw_xyz")
            and len(self.zatoms) > 0
            and len(self.coords) == len(self.zatoms)
        ):
            from .chem_identifiers import format_xyz_string

            symbols = [a.symbol for a in self.zatoms]
            xyz_txt = format_xyz_string(symbols, self.coords, comment="AgyMol structure")
            self.text_raw_xyz.blockSignals(True)
            self.text_raw_xyz.setPlainText(xyz_txt)
            self.text_raw_xyz.blockSignals(False)
        elif hasattr(self, "text_raw_xyz") and len(self.zatoms) == 0:
            self.text_raw_xyz.blockSignals(True)
            self.text_raw_xyz.clear()
            self.text_raw_xyz.blockSignals(False)

    def _on_table_data_changed(self):
        # A value or variable name edited on a coordinate updates or creates the variable (and all linked coords)
        edit = getattr(self.table_widget, "last_edit", None)
        self.table_widget.last_edit = None
        edited_row = edit[0] if (edit and 0 <= edit[0] < len(self.zatoms)) else None
        edited_attr = edit[1] if edit else None
        if edited_row is not None and edited_attr in ("dist", "angle", "dihedral"):
            atom = self.zatoms[edited_row]
            base, sgn = _split_var(getattr(atom, edited_attr + "_var"))
            if base:
                if base in self.variables:
                    # If user edited a numeric value on an existing variable, or assigned an existing variable name
                    self.variables[base] = sgn * getattr(atom, edited_attr)
                else:
                    # Newly typed variable name in the table
                    self.variables[base] = sgn * getattr(atom, edited_attr)
                apply_variables(self.zatoms, self.variables)
                self.table_widget.load_zatoms(self.zatoms)
                self.update_geometry_live()
            else:
                if self.variables:
                    self.variables = sync_variables_from_atoms(self.zatoms, self.variables)
                mode = self._get_smart_mode()
                sym_res = self._get_active_imposed_symmetry()
                if (mode in ("group", "symmetric") or sym_res is not None) and len(
                    self.coords
                ) == len(self.zatoms):
                    from .smartslides import modify_angle, modify_dihedral

                    symbols = [a.symbol for a in self.zatoms]
                    bonds = self._current_explicit_bonds()
                    new_c = None
                    if edited_attr == "dist" and edited_row >= 1 and atom.ref1 is not None:
                        new_c = self._modify_distance_with_imposed_symmetry(
                            atom.ref1, edited_row, atom.dist, mode=mode
                        )
                    elif (
                        edited_attr == "angle"
                        and edited_row >= 2
                        and atom.ref1 is not None
                        and atom.ref2 is not None
                    ):
                        new_c = modify_angle(
                            symbols,
                            self.coords,
                            bonds,
                            atom.ref2,
                            atom.ref1,
                            edited_row,
                            atom.angle,
                            mode=mode,
                        )
                    elif (
                        edited_attr == "dihedral"
                        and edited_row >= 3
                        and atom.ref1 is not None
                        and atom.ref2 is not None
                        and atom.ref3 is not None
                    ):
                        new_c = modify_dihedral(
                            symbols,
                            self.coords,
                            bonds,
                            atom.ref3,
                            atom.ref2,
                            atom.ref1,
                            edited_row,
                            atom.dihedral,
                            mode=mode,
                        )
                    if new_c is not None:
                        self._apply_smartslide_coords(new_c, list(self.viewer.multi_selected))
                    else:
                        self.table_widget.load_zatoms(self.zatoms)
                        self.update_geometry_live()
                else:
                    self.table_widget.load_zatoms(self.zatoms)
                    self.update_geometry_live()
        else:
            raw_sym = getattr(self.table_widget, "last_raw_sym_text", "") or ""
            old_sym = getattr(self.table_widget, "last_old_sym", None)
            self.table_widget.last_raw_sym_text = ""
            self.table_widget.last_old_sym = None
            if edited_row is not None and edited_attr == "symbol":
                frag_shortcuts = {
                    "-CO": "Carbonyl Ligand (-CO)",
                    "CO": "Carbonyl Ligand (-CO)" if raw_sym == "CO" else None,
                    "-CN": "Cyano (-CN)",
                    "CN": "Cyano (-CN)",
                    "-OH": "Hydroxyl (-OH)",
                    "OH": "Hydroxyl (-OH)",
                    "-CH3": "Methyl (-CH3)",
                    "CH3": "Methyl (-CH3)",
                    "-NH2": "Amino (-NH2)",
                    "NH2": "Amino (-NH2)",
                    "-NO2": "Nitro (-NO2)",
                    "NO2": "Nitro (-NO2)",
                }
                shortcut_frag_name = frag_shortcuts.get(raw_sym.strip()) or frag_shortcuts.get(
                    raw_sym.strip().upper() if raw_sym.strip() != "Co" else ""
                )
                if shortcut_frag_name and shortcut_frag_name in FRAGMENTS and old_sym is not None:
                    # Restore original symbol on edited_row so _attach_fragment_to_atom_or_orbit sees the pre-edit state
                    self.zatoms[edited_row].symbol = old_sym
                    frag = FRAGMENTS[shortcut_frag_name]
                    n_sites = self._attach_fragment_to_atom_or_orbit(
                        edited_row, frag, conn_idx=int(frag.get("connect_idx", 0)), relax_iters=120
                    )
                    self._update_adjust_panel()
                    sym_note = f" across {n_sites} symmetry-equivalent sites" if n_sites > 1 else ""
                    self.statusBar().showMessage(
                        f"Replaced {old_sym} with {shortcut_frag_name}{sym_note}!", 4500
                    )
                    return

                sym_res = self._get_active_imposed_symmetry()
                if (
                    sym_res is not None
                    and old_sym is not None
                    and len(self.coords) == len(self.zatoms)
                ):
                    new_sym = self.zatoms[edited_row].symbol
                    self.zatoms[edited_row].symbol = old_sym
                    atom_frag = {
                        "name": new_sym,
                        "symbols": [new_sym],
                        "coords": [(0.0, 0.0, 0.0)],
                        "connect_idx": 0,
                    }
                    n_sites = self._attach_fragment_to_atom_or_orbit(
                        edited_row, atom_frag, conn_idx=0, relax_iters=80
                    )
                    self._update_adjust_panel()
                    self.statusBar().showMessage(
                        f"Replaced {n_sites} symmetry-equivalent {old_sym} atoms with {new_sym}!",
                        4500,
                    )
                    return

            self.update_geometry_live()
        # Only run automatic hydrogen adjustment if a symbol was changed to a real heavy element (not 'X' or 'H')
        if (
            edited_row is not None
            and edited_attr == "symbol"
            and self.zatoms[edited_row].symbol not in ("X", "H")
            and getattr(self, "chk_auto_h", None)
            and self.chk_auto_h.isChecked()
        ):
            curr_symbols = [a.symbol for a in self.zatoms]
            curr_coords = np.copy(self.coords)
            adj_symbols, adj_coords = adjust_hydrogens_to_valence(
                curr_symbols,
                curr_coords,
                target_atom_indices=[edited_row],
                user_bonds=list(self.cross_bonds),
            )
            if len(adj_symbols) != len(curr_symbols):
                new_zatoms = cartesian_to_zmatrix(
                    adj_symbols,
                    adj_coords,
                    existing_zatoms=self.zatoms,
                    user_bonds=list(self.cross_bonds),
                )
                self.set_molecule_from_zatoms(new_zatoms)
                return
        self._update_adjust_panel()

    def _on_table_atom_selected(self, row: int):
        self.viewer.smartslide_selection_active = False
        self.viewer.selected_atom_idx = row
        self.viewer.multi_selected = [row]
        self.viewer.update()
        self._update_adjust_panel()

    def _on_table_cell_selected(self, row: int, col: int):
        """Highlight atoms involved in bond, angle, or dihedral when clicking corresponding box."""
        if row < 0 or row >= len(self.zatoms):
            return

        self.viewer.smartslide_selection_active = False

        atom = self.zatoms[row]
        feature_map = {row: "target"}
        msg = f"Atom {atom.symbol}{row + 1} selected."

        # Col 2 or 3: Bond (Ref 1 or Length)
        if col in (ZMatrixTableWidget.COL_REF1, ZMatrixTableWidget.COL_DIST):
            if atom.ref1 is not None and atom.ref1 < len(self.zatoms):
                r1 = atom.ref1
                feature_map[r1] = "bond"
                d_val = f"{atom.dist:.3f} Å"
                r1_sym = f"{self.zatoms[r1].symbol}{r1 + 1}"
                t_sym = f"{atom.symbol}{row + 1}"
                msg = f"Bond: {t_sym} - {r1_sym} (Length: {d_val})"

        # Col 4 or 5: Angle (Ref 2 or Angle deg)
        elif col in (ZMatrixTableWidget.COL_REF2, ZMatrixTableWidget.COL_ANG):
            if atom.ref1 is not None and atom.ref1 < len(self.zatoms):
                feature_map[atom.ref1] = "bond"
            if atom.ref2 is not None and atom.ref2 < len(self.zatoms):
                feature_map[atom.ref2] = "angle"
                r1 = atom.ref1
                r2 = atom.ref2
                r1_sym = f"{self.zatoms[r1].symbol}{r1 + 1}" if r1 is not None else ""
                r2_sym = f"{self.zatoms[r2].symbol}{r2 + 1}"
                t_sym = f"{atom.symbol}{row + 1}"
                msg = f"Angle: {t_sym} - {r1_sym} - {r2_sym} ({atom.angle:.2f}°)"

        # Col 6 or 7: Dihedral (Ref 3 or Dihedral deg)
        elif col in (ZMatrixTableWidget.COL_REF3, ZMatrixTableWidget.COL_DIH):
            if atom.ref1 is not None and atom.ref1 < len(self.zatoms):
                feature_map[atom.ref1] = "bond"
            if atom.ref2 is not None and atom.ref2 < len(self.zatoms):
                feature_map[atom.ref2] = "angle"
            if atom.ref3 is not None and atom.ref3 < len(self.zatoms):
                feature_map[atom.ref3] = "dihedral"
                r1 = atom.ref1
                r2 = atom.ref2
                r3 = atom.ref3
                r1_sym = f"{self.zatoms[r1].symbol}{r1 + 1}" if r1 is not None else ""
                r2_sym = f"{self.zatoms[r2].symbol}{r2 + 1}" if r2 is not None else ""
                r3_sym = f"{self.zatoms[r3].symbol}{r3 + 1}"
                t_sym = f"{atom.symbol}{row + 1}"
                msg = f"Dihedral: {t_sym} - {r1_sym} - {r2_sym} - {r3_sym} ({atom.dihedral:.2f}°)"

        self.viewer.highlighted_feature_atoms = feature_map
        self.viewer.selected_atom_idx = row
        self.viewer.multi_selected = list(feature_map.keys())
        self.viewer.update()
        self._update_adjust_panel()
        self.statusBar().showMessage(msg, 6000)

    def _on_viewport_atom_clicked(self, atom_idx: int, button: QtCore.Qt.MouseButton):
        self.table_widget.highlight_row(atom_idx)
        self._update_adjust_panel()

    def _on_measurement_updated(self, msg: str):
        self.lbl_measurement.setText(msg)
        self.statusBar().showMessage(msg, 5000)
        self._update_adjust_panel()
        self._update_live_geom_spinbox()

    def _on_toggle_interaction_mode(self, checked: bool):
        """Toggle between Build mode (False -> 'build') and Inspect mode (True -> 'inspect')."""
        self.set_interaction_mode("inspect" if checked else "build")

    def set_interaction_mode(self, mode: str):
        """Set viewport interaction mode to 'build' or 'inspect' and sync the ribbon button."""
        mode = "inspect" if mode == "inspect" else "build"
        self.viewer.interaction_mode = mode
        if hasattr(self, "btn_mode_toggle"):
            self.btn_mode_toggle.blockSignals(True)
            if mode == "inspect":
                self.btn_mode_toggle.setChecked(True)
                self.btn_mode_toggle.setText("🔍 Inspect")
                self.btn_mode_toggle.setStyleSheet(
                    "background-color: #2563eb; color: white; font-weight: bold; padding: 2px 8px;"
                )
            else:
                self.btn_mode_toggle.setChecked(False)
                self.btn_mode_toggle.setText("✏️ Build")
                self.btn_mode_toggle.setStyleSheet(
                    "background-color: #059669; color: white; font-weight: bold; padding: 2px 8px;"
                )
            self.btn_mode_toggle.blockSignals(False)
        self.statusBar().showMessage(
            "🔍 Inspect / Measure Mode: Clicking atoms selects/measures; dragging orbits the camera."
            if mode == "inspect"
            else "✏️ Build / Draw Mode: Dragging from an atom sprouts a new bond/atom; double-clicking mutates/attaches.",
            3500,
        )

    def _update_live_geom_spinbox(self):
        """Show/sync the inline live Distance / Angle / Dihedral spinbox next to the measurement bar when 2, 3, or 4 atoms are selected."""
        if not hasattr(self, "spin_live_geom") or not hasattr(self, "lbl_live_geom"):
            return
        n = len(self.zatoms)
        sel = [i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < n]
        k = len(sel)
        self.spin_live_geom.blockSignals(True)
        if k == 2:
            d_val = calculate_bond_distance(self.coords[sel[0]], self.coords[sel[1]])
            self.lbl_live_geom.setText("Set d:")
            self.spin_live_geom.setRange(0.10, 15.00)
            self.spin_live_geom.setSingleStep(0.02)
            self.spin_live_geom.setDecimals(3)
            self.spin_live_geom.setSuffix(" Å")
            self.spin_live_geom.setValue(d_val)
            self.lbl_live_geom.setVisible(True)
            self.spin_live_geom.setVisible(True)
        elif k == 3:
            a_val = calculate_angle(self.coords[sel[0]], self.coords[sel[1]], self.coords[sel[2]])
            self.lbl_live_geom.setText("Set ∠:")
            self.spin_live_geom.setRange(0.0, 180.0)
            self.spin_live_geom.setSingleStep(1.0)
            self.spin_live_geom.setDecimals(2)
            self.spin_live_geom.setSuffix("°")
            self.spin_live_geom.setValue(a_val)
            self.lbl_live_geom.setVisible(True)
            self.spin_live_geom.setVisible(True)
        elif k == 4:
            dih_val = calculate_dihedral(
                self.coords[sel[0]], self.coords[sel[1]], self.coords[sel[2]], self.coords[sel[3]]
            )
            self.lbl_live_geom.setText("Set φ:")
            self.spin_live_geom.setRange(-180.0, 180.0)
            self.spin_live_geom.setSingleStep(2.0)
            self.spin_live_geom.setDecimals(2)
            self.spin_live_geom.setSuffix("°")
            self.spin_live_geom.setValue(dih_val)
            self.lbl_live_geom.setVisible(True)
            self.spin_live_geom.setVisible(True)
        else:
            self.lbl_live_geom.setVisible(False)
            self.spin_live_geom.setVisible(False)
        if hasattr(self, "btn_scan_selected_coord"):
            self.btn_scan_selected_coord.setVisible(k in (2, 3, 4))
        if hasattr(self, "slider_live_geom"):
            self.slider_live_geom.blockSignals(True)
            self.slider_live_geom.setVisible(k in (2, 3, 4))
            if k in (2, 3, 4):
                lo, hi = self.spin_live_geom.minimum(), self.spin_live_geom.maximum()
                if hi > lo:
                    self.slider_live_geom.setValue(
                        int(round(1000.0 * (self.spin_live_geom.value() - lo) / (hi - lo)))
                    )
            self.slider_live_geom.blockSignals(False)
        self.spin_live_geom.blockSignals(False)

    def _on_live_geom_spin_changed(self, val: float):
        """Apply direct Distance (2 atoms), Angle (3 atoms), or Dihedral (4 atoms) edit from the inline spinbox."""
        n = len(self.zatoms)
        sel = [i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < n]
        self.viewer.smartslide_selection_active = len(sel) >= 2
        if len(sel) == 2:
            self._on_spin_bond_changed(val)
        elif len(sel) == 3:
            self._on_spin_angle_changed(val)
        elif len(sel) == 4:
            self._on_spin_dihedral_changed(val)

    def _update_qm_summary_banner(self, res):
        """Populate and display the GaussView-style QM Calculation Summary banner."""
        if not hasattr(self, "grp_qm_summary") or not hasattr(self, "lbl_qm_summary"):
            return
        parts_html = [f"<b>{res.program_name} Summary:</b>"]
        parts_tsv = [f"Program: {res.program_name}"]

        if res.trajectory_energies:
            e_ev = res.trajectory_energies[-1]
            e_ha = e_ev / 27.211386245988
            parts_html.append(f"<b>E:</b> {e_ha:.6f} Ha ({e_ev:.3f} eV)")
            parts_tsv.append(f"E_Ha={e_ha:.8f}\tE_eV={e_ev:.4f}")

        homo = getattr(res, "homo_ev", None)
        lumo = getattr(res, "lumo_ev", None)
        if homo is not None and lumo is not None:
            gap = lumo - homo
            parts_html.append(f"<b>Gap:</b> {gap:.2f} eV (HOMO {homo:.2f}, LUMO {lumo:.2f})")
            parts_tsv.append(f"HOMO_eV={homo:.4f}\tLUMO_eV={lumo:.4f}\tGap_eV={gap:.4f}")

        dip = getattr(res, "dipole_debye", None)
        if dip is not None:
            parts_html.append(f"<b>|μ|:</b> {dip:.3f} D")
            parts_tsv.append(f"Dipole_D={dip:.4f}")

        if res.vibrational_analysis and res.vibrational_analysis.frequencies:
            freqs = res.vibrational_analysis.frequencies
            imag = [f for f in freqs if f < 0.0]
            if imag:
                parts_html.append(
                    f"<span style='color:#f87171;'><b>⚠️ {len(imag)} Imaginary ({imag[0]:.1f} cm⁻¹)</b></span>"
                )
                parts_tsv.append(f"Imaginary_Modes={len(imag)} ({imag[0]:.2f} cm-1)")
            else:
                parts_html.append(
                    f"<span style='color:#4ade80;'><b>✅ 0 Imaginary ({len(freqs)} modes)</b></span>"
                )
                parts_tsv.append("Imaginary_Modes=0")

        thermo_bits = []
        for label, attr in (("ZPE", "zpe_ha"), ("H", "enthalpy_ha"), ("G", "gibbs_ha")):
            v = getattr(res, attr, None)
            if v is not None:
                thermo_bits.append(f"{label}={v:.6f} Ha")
                parts_tsv.append(f"{label}_Ha={v:.8f}")
        if thermo_bits:
            parts_html.append("<b>Thermo:</b> " + ", ".join(thermo_bits))

        self._last_qm_summary_tsv = "\t".join(parts_tsv)
        self.lbl_qm_summary.setText(" &nbsp;|&nbsp; ".join(parts_html))
        self.grp_qm_summary.setVisible(True)

    def _on_copy_qm_summary(self):
        txt = getattr(self, "_last_qm_summary_tsv", "") or self.lbl_qm_summary.text()
        QtWidgets.QApplication.clipboard().setText(txt)
        self.statusBar().showMessage("Copied QM Calculation Summary to clipboard!", 3500)
