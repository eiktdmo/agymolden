"""Toolbar creation, command palette, workspace modes, and Agemacs companion actions for UIMixin."""

import logging
import os
from typing import List, Tuple

from PyQt6 import QtCore, QtGui, QtWidgets

from .zmatrix import (
    format_zmatrix_text,
)

log = logging.getLogger(__name__)


class UIActionsAndCompanionMixin:
    def _create_toolbar(self):
        toolbar = QtWidgets.QToolBar("File & Editing")
        toolbar.setObjectName("MainControlsToolbar")
        toolbar.setIconSize(QtCore.QSize(18, 18))
        self.addToolBar(toolbar)

        btn_new = QtWidgets.QToolButton()
        btn_new.setText("📄 New")
        btn_new.clicked.connect(self._on_new_molecule)
        toolbar.addWidget(btn_new)

        btn_open = QtWidgets.QToolButton()
        btn_open.setText("📂 Open")
        btn_open.setToolTip(
            "Open any supported file sorted newest-first: .out, .log, .xyz, .molden.input, .molden, .gbw, .cube, .zmat (Ctrl+O)"
        )
        btn_open.clicked.connect(self._on_open_universal_file)
        toolbar.addWidget(btn_open)

        self.btn_agemacs_menu = QtWidgets.QToolButton()
        self.btn_agemacs_menu.setText("🚀 Agemacs ▾")
        self.btn_agemacs_menu.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_agemacs_menu.setToolTip(
            "Open or export inputs, outputs, XYZ, Z-Matrix, or any file directly into Agemacs (Alt+Shift+A)"
        )
        self.btn_agemacs_menu.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; padding: 2px 8px; border-radius: 4px;"
        )
        menu_agemacs = QtWidgets.QMenu(self)
        for label, handler in (
            ("📄 Open Active File / Geometry in Agemacs", self._on_open_in_agemacs),
            ("📐 Export Cartesian XYZ to Agemacs", self._on_send_xyz_to_agemacs),
            ("📋 Export Z-Matrix to Agemacs", self._on_send_zmat_to_agemacs),
            ("📊 Open Active QM Log / Molden in Agemacs", self._on_send_qm_output_to_agemacs),
        ):
            menu_agemacs.addAction(
                label, lambda _checked=False, fn=handler: QtCore.QTimer.singleShot(0, fn)
            )
        menu_agemacs.addSeparator()
        menu_agemacs.addAction(
            "📂 Browse & Open Any File in Agemacs...",
            lambda _checked=False, fn=self._on_send_any_file_to_agemacs: QtCore.QTimer.singleShot(
                0, fn
            ),
        )
        self.btn_agemacs_menu.setMenu(menu_agemacs)
        toolbar.addWidget(self.btn_agemacs_menu)

        btn_export = QtWidgets.QToolButton()
        btn_export.setText("📤 Export ▾")
        btn_export.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        btn_export.setToolTip(
            "Save Z-Matrix or export XYZ, high-resolution PNG, or interactive 3D HTML"
        )
        export_menu = QtWidgets.QMenu(btn_export)
        export_menu.addAction("💾 Save ZMAT...", self._on_save_zmat)
        export_menu.addSeparator()
        export_menu.addAction("📤 Export XYZ...", self._on_export_xyz)
        export_menu.addAction("📷 Export Image (PNG)...", self._on_export_image)
        export_menu.addAction("🌐 Export Interactive 3D HTML...", self._on_export_html)
        btn_export.setMenu(export_menu)
        toolbar.addWidget(btn_export)

        toolbar.addSeparator()

        self.btn_undo = QtWidgets.QToolButton()
        self.btn_undo.setText("↶ Undo")
        self.btn_undo.setToolTip("Undo last action (Ctrl+Z)")
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self.undo)
        toolbar.addWidget(self.btn_undo)

        self.btn_redo = QtWidgets.QToolButton()
        self.btn_redo.setText("↷ Redo")
        self.btn_redo.setToolTip("Redo last undone action (Ctrl+Y)")
        self.btn_redo.setEnabled(False)
        self.btn_redo.clicked.connect(self.redo)
        toolbar.addWidget(self.btn_redo)

        toolbar_qm = QtWidgets.QToolBar("Calculations & Surfaces")
        self.toolbar_qm = toolbar_qm
        toolbar_qm.setObjectName("QMAndSurfacesToolbar")
        toolbar_qm.setIconSize(QtCore.QSize(18, 18))
        self.addToolBar(toolbar_qm)

        # Pre-flight Calculation Health Status Badge
        self.btn_preflight_badge = QtWidgets.QPushButton("🟢 Ready")
        self.btn_preflight_badge.setFixedWidth(78)
        self.btn_preflight_badge.setStyleSheet(
            "background-color: #15803d; color: #ffffff; font-size: 11px; font-weight: bold; border-radius: 3px; padding: 2px 4px;"
        )
        self.btn_preflight_badge.setToolTip(
            "Pre-flight status: Checks for steric clashes and electron parity before launching calculations."
        )
        self.btn_preflight_badge.clicked.connect(self._on_open_preflight_check_dialog)
        toolbar_qm.addWidget(self.btn_preflight_badge)

        btn_qm = QtWidgets.QToolButton()
        btn_qm.setText("⚛️ QM Setup")
        btn_qm.setToolTip(
            "Generate calculation input for Gaussian, ORCA, PySCF, openLOWDIN, xTB (Ctrl+G)"
        )
        btn_qm.clicked.connect(self._on_open_qm_dialog)
        toolbar_qm.addWidget(btn_qm)
        self.btn_toolbar_qm_setup = btn_qm

        toolbar_qm.addSeparator()

        btn_view_log_tb = QtWidgets.QToolButton()
        btn_view_log_tb.setText("📄 Output Viewer")
        btn_view_log_tb.setToolTip("Open QM Calculation Output Log & Results Viewer (F2)")
        btn_view_log_tb.clicked.connect(self._on_view_qm_output_file)
        toolbar_qm.addWidget(btn_view_log_tb)

        # Consolidated Analysis dropdown (Orbitals/Grid, ESP Map, Vibrations, Symmetry, Character Table)
        btn_analyze = QtWidgets.QToolButton()
        btn_analyze.setText("🔬 Analyze ▾")
        btn_analyze.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        btn_analyze.setToolTip(
            "Open Orbitals/Grid, ESP Map, Vibrations, Symmetry, or Character Table"
        )
        analyze_menu = QtWidgets.QMenu(btn_analyze)
        analyze_menu.addAction("🌐 Orbitals / Grid...", self._on_open_volumetric_dialog)
        analyze_menu.addAction("🌈 ESP Map", self._on_quick_view_esp_map)
        analyze_menu.addAction("🎵 Vibrations", lambda: self._open_inspector_tab("Vibrations"))
        analyze_menu.addAction("🔮 Symmetry", lambda: self._on_detect_symmetry(switch_tab=True))
        analyze_menu.addSeparator()
        analyze_menu.addAction("📊 Character Table...", lambda: self._on_open_character_table())
        btn_analyze.setMenu(analyze_menu)
        toolbar_qm.addWidget(btn_analyze)
        self.btn_toolbar_esp = btn_analyze
        self.btn_toolbar_sym = btn_analyze

        self.btn_unit_conv_tb = QtWidgets.QToolButton()
        self.btn_unit_conv_tb.setText("⚡ Units")
        self.btn_unit_conv_tb.setToolTip(
            "Quantum Chemistry Unit Converter (Hartree, eV, kcal/mol, kJ/mol, cm⁻¹, Bohr, Å, Debye) (Ctrl+U)"
        )
        self.btn_unit_conv_tb.clicked.connect(self._open_unit_converter)
        toolbar_qm.addWidget(self.btn_unit_conv_tb)

        # Consolidated Onboarding / Learning dropdown (Example Gallery + Quick Tour)
        btn_learn = QtWidgets.QToolButton()
        btn_learn.setText("🎓 Learn ▾")
        btn_learn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        btn_learn.setToolTip("Example Molecule Gallery and Interactive Quick Tour")
        learn_menu = QtWidgets.QMenu(btn_learn)
        learn_menu.addAction("🏛️ Example Gallery...", self._on_open_example_gallery)
        learn_menu.addAction("🧭 Quick Tour...", self._on_open_onboarding_tour)
        btn_learn.setMenu(learn_menu)
        toolbar_qm.addWidget(btn_learn)

        toolbar_qm.addSeparator()

        btn_cmd_palette = QtWidgets.QToolButton()
        btn_cmd_palette.setText("⚡ Command Palette")
        btn_cmd_palette.setToolTip("Search all tools, calculation engines, and dialogs (Ctrl+K)")
        btn_cmd_palette.setStyleSheet(
            "background-color: #4f46e5; color: #ffffff; font-weight: bold; padding: 2px 8px; border: 1px solid #4338ca; border-radius: 4px;"
        )
        btn_cmd_palette.clicked.connect(self._on_open_command_palette)
        toolbar_qm.addWidget(btn_cmd_palette)

        toolbar_qm.addSeparator()

        # Workspace Mode Switcher (Action 2: Modern Build / Calculate / Analyze workflows)
        lbl_mode = QtWidgets.QLabel("Mode:")
        lbl_mode.setStyleSheet(
            "font-size: 11px; font-weight: bold; color: #94a3b8; margin-left: 4px;"
        )
        toolbar_qm.addWidget(lbl_mode)

        self.combo_workspace_mode = QtWidgets.QComboBox()
        self.combo_workspace_mode.addItem("🎓 Student / Essentials", "student")
        self.combo_workspace_mode.addItem("🔨 Build & Edit (Full)", "build")
        self.combo_workspace_mode.addItem("⚛️ Calculate (QM)", "calculate")
        self.combo_workspace_mode.addItem("📊 Analyze Results", "analyze")
        self.combo_workspace_mode.setCurrentIndex(1)
        self.combo_workspace_mode.setToolTip(
            "Workspace Perspective Switcher:\n"
            "• Student / Essentials: Decluttered workspace with instant Semiempirical QM (GFN0-xTB) for newcomers.\n"
            "• Build & Edit (Full): Full Z-matrix, 3D builder, and geometry editing suite.\n"
            "• Calculate (QM): Focuses on ORCA, Gaussian, multiwfn, PBC, and pre-flight checks.\n"
            "• Analyze Results: Focuses on Vibrations, Spectra (IR/UV/NMR/DOS), and Molecular Orbitals."
        )
        self.combo_workspace_mode.setStyleSheet(
            "QComboBox { background-color: #0f172a; color: #38bdf8; font-weight: bold; border: 1px solid #334155; border-radius: 4px; padding: 2px 6px; }"
            "QComboBox::drop-down { border: none; }"
        )
        self.combo_workspace_mode.currentIndexChanged.connect(self._on_workspace_mode_changed)
        toolbar_qm.addWidget(self.combo_workspace_mode)

        # Permanent Chemical Summary Label on Status Bar
        self.lbl_chem_summary = QtWidgets.QLabel("Empty Molecule")
        self.lbl_chem_summary.setStyleSheet("color: #38bdf8; font-weight: bold; padding: 0 10px;")
        self.statusBar().addPermanentWidget(self.lbl_chem_summary)

        # Permanent Active Engine / Python Environment Badge on Status Bar
        self.lbl_active_env = QtWidgets.QLabel("QM: Ready")
        self.lbl_active_env.setToolTip(
            "Active Quantum Chemistry Engine & Python Environment. Click to configure routes."
        )
        self.lbl_active_env.setStyleSheet(
            "background-color: #0f172a; color: #10b981; border: 1px solid #334155; "
            "border-radius: 3px; padding: 1px 6px; font-weight: bold; font-size: 11px; margin-right: 6px;"
        )
        self.lbl_active_env.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.lbl_active_env.mousePressEvent = lambda ev: self._on_configure_qm_engines()
        self.statusBar().addPermanentWidget(self.lbl_active_env)

        self.btn_status_theme = QtWidgets.QPushButton("🌙 Dark")
        self.btn_status_theme.setToolTip("Toggle between White (light) and Dark color themes")
        self.btn_status_theme.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.btn_status_theme.clicked.connect(
            lambda: self.set_color_theme(
                "dark" if getattr(self.viewer, "bg_color_mode", "white") == "white" else "white"
            )
        )
        self.statusBar().addPermanentWidget(self.btn_status_theme)

    def _collect_command_palette_actions(self) -> List[Tuple[str, str, QtGui.QAction]]:
        """Collect all menu actions as (clean_label, shortcut_str, QAction) tuples for the Command Palette."""
        items: List[Tuple[str, str, QtGui.QAction]] = []
        seen = set()
        for act in self.findChildren(QtGui.QAction):
            if act.isSeparator() or act.menu() is not None:
                continue
            raw_txt = act.text() or ""
            clean_txt = raw_txt.replace("&&", "\x00").replace("&", "").replace("\x00", "&").strip()
            if not clean_txt or clean_txt.startswith("(No recent") or clean_txt in seen:
                continue
            seen.add(clean_txt)
            sc = act.shortcut().toString() if not act.shortcut().isEmpty() else ""
            items.append((clean_txt, sc, act))
        return items

    def _on_open_command_palette(self):
        """Open a fast, searchable Quick Command Palette (Ctrl+Shift+P) to trigger any AgyMol tool or action."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("🚀 Quick Command Palette (Ctrl+Shift+P)")
        dlg.resize(560, 400)
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        search_edit = QtWidgets.QLineEdit()
        search_edit.setPlaceholderText(
            "🔍 Type a command (e.g. 'orca', 'symmetry', 'smiles', 'esp', 'outline', 'copy')..."
        )
        layout.addWidget(search_edit)

        list_widget = QtWidgets.QListWidget()
        list_widget.setAlternatingRowColors(True)
        layout.addWidget(list_widget, stretch=1)

        all_items = self._collect_command_palette_actions()

        def _populate(query: str = ""):
            q_tokens = query.strip().lower().split()
            list_widget.clear()
            for label, sc, act in all_items:
                tip = (act.toolTip() or "").lower()
                haystack = f"{label.lower()} {sc.lower()} {tip}"
                if all(tok in haystack for tok in q_tokens):
                    disp = f"{label}   [{sc}]" if sc else label
                    item = QtWidgets.QListWidgetItem(disp)
                    if act.toolTip():
                        item.setToolTip(act.toolTip())
                    item.setData(QtCore.Qt.ItemDataRole.UserRole, act)
                    if not act.isEnabled():
                        item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEnabled)
                    list_widget.addItem(item)
            if list_widget.count() > 0:
                list_widget.setCurrentRow(0)

        def _trigger_selected():
            cur = list_widget.currentItem()
            if cur is None:
                return
            act = cur.data(QtCore.Qt.ItemDataRole.UserRole)
            if isinstance(act, QtGui.QAction) and act.isEnabled():
                dlg.accept()
                QtCore.QTimer.singleShot(0, act.trigger)

        class SearchKeyFilter(QtCore.QObject):
            def eventFilter(self, obj, ev):
                if ev.type() == QtCore.QEvent.Type.KeyPress:
                    if ev.key() == QtCore.Qt.Key.Key_Down:
                        c_row = list_widget.currentRow()
                        if c_row < list_widget.count() - 1:
                            list_widget.setCurrentRow(c_row + 1)
                        return True
                    elif ev.key() == QtCore.Qt.Key.Key_Up:
                        c_row = list_widget.currentRow()
                        if c_row > 0:
                            list_widget.setCurrentRow(c_row - 1)
                        return True
                    elif ev.key() == QtCore.Qt.Key.Key_Escape:
                        dlg.reject()
                        return True
                return super().eventFilter(obj, ev)

        search_key_filter = SearchKeyFilter(search_edit)
        search_edit.installEventFilter(search_key_filter)

        search_edit.textChanged.connect(_populate)
        search_edit.returnPressed.connect(_trigger_selected)
        list_widget.itemActivated.connect(lambda _item: _trigger_selected())

        _populate()
        search_edit.setFocus()
        dlg.exec()

    def _on_workspace_mode_changed(self, index: int):
        """Switches active workspace perspective (Student/Essentials, Build, Calculate, Analyze) for streamlined workflows."""
        mode_data = self.combo_workspace_mode.currentData()
        if not hasattr(self, "tabs"):
            return

        is_student = mode_data == "student"
        for adv_btn_attr in ("btn_toolbar_brorsen", "btn_toolbar_qm_setup"):
            btn = getattr(self, adv_btn_attr, None)
            if btn is not None:
                btn.setVisible(not is_student)

        if is_student:
            # Automatically select Semiempirical QM (GFN0-xTB) so students get instant orbitals, ESP & frequencies
            if hasattr(self, "combo_opt_method"):
                for i in range(self.combo_opt_method.count()):
                    if self.combo_opt_method.itemData(i) == "semiempirical":
                        self.combo_opt_method.setCurrentIndex(i)
                        break
            builder_idx = getattr(self, "tab_builder", None)
            if builder_idx is not None:
                idx = self.tabs.indexOf(builder_idx)
                if idx >= 0:
                    self.tabs.setCurrentIndex(idx)
            else:
                self.tabs.setCurrentIndex(0)
            self.statusBar().showMessage(
                "🎓 Student / Essentials Mode active: Instant Semiempirical QM enabled (1-Click Optimize, HOMO/LUMO, ESP & IR)!",
                5000,
            )

        elif mode_data == "build":
            # Show builder tab or Z-matrix
            builder_idx = getattr(self, "tab_builder", None)
            if builder_idx is not None:
                idx = self.tabs.indexOf(builder_idx)
                if idx >= 0:
                    self.tabs.setCurrentIndex(idx)
            else:
                self.tabs.setCurrentIndex(0)
            self.statusBar().showMessage(
                "Workspace switched to: Build & Edit (Z-Matrix, 3D Builder)", 3500
            )

        elif mode_data == "calculate":
            # Focus on calculation or symmetry
            sym_tab = getattr(self, "tab_symmetry", None)
            if sym_tab is not None:
                idx = self.tabs.indexOf(sym_tab)
                if idx >= 0:
                    self.tabs.setCurrentIndex(idx)
            self.statusBar().showMessage(
                "Workspace switched to: Calculate (QM Setup, ORCA, Pre-flight)", 3500
            )

        elif mode_data == "analyze":
            # Focus on vibrations or MOs
            vib_tab = getattr(self, "tab_vibrations", None)
            mo_tab = getattr(self, "tab_orbitals", None)
            if vib_tab is not None:
                idx = self.tabs.indexOf(vib_tab)
                if idx >= 0:
                    self.tabs.setCurrentIndex(idx)
            elif mo_tab is not None:
                idx = self.tabs.indexOf(mo_tab)
                if idx >= 0:
                    self.tabs.setCurrentIndex(idx)
            self.statusBar().showMessage(
                "Workspace switched to: Analyze (Vibrations, Spectra, Orbitals)", 3500
            )

    def _on_show_shortcuts_cheat_sheet(self):
        """Show a concise keyboard & mouse shortcuts cheat sheet."""
        html = (
            "<h3>⌨️ AgyMol Quick Shortcuts</h3>"
            "<table>"
            "<tr><td><b>Tab</b></td><td>&nbsp;Toggle Build / Inspect Mode</td></tr>"
            "<tr><td><b>Space</b></td><td>&nbsp;Reset & Center 3D View</td></tr>"
            "<tr><td><b>Ctrl+H</b></td><td>&nbsp;Add Hydrogens (Complete Valence)</td></tr>"
            "<tr><td><b>Ctrl+M</b></td><td>&nbsp;Optimize Geometry (UFF / xTB)</td></tr>"
            "<tr><td><b>Ctrl+R</b></td><td>&nbsp;Run ORCA (1-Click)</td></tr>"
            "<tr><td><b>Ctrl+K</b></td><td>&nbsp;Quick Command Palette</td></tr>"
            "<tr><td><b>Shift+Click</b></td><td>&nbsp;Measure Distance (2), Angle (3), Dihedral (4)</td></tr>"
            "<tr><td><b>Del</b></td><td>&nbsp;Delete Selected Atom(s)</td></tr>"
            "</table>"
        )
        QtWidgets.QMessageBox.information(self, "Keyboard Shortcuts", html)

    def _on_test_qm_setup(self):
        """Check ORCA and xTB executable availability for students."""
        from .qm_detect import detect_qm_executable

        orca = detect_qm_executable("orca")
        xtb = detect_qm_executable("xtb")
        orca_line = (
            f"🟢 <b>ORCA:</b> Found ({orca.resolved_path})"
            if orca.found
            else "🔴 <b>ORCA:</b> Not found (use File → Configure QM Engines)"
        )
        xtb_line = (
            f"🟢 <b>xTB:</b> Found ({xtb.resolved_path})"
            if xtb.found
            else "🟡 <b>xTB:</b> Not found (optional; UFF/MMFF94 still works)"
        )
        QtWidgets.QMessageBox.information(self, "QM Setup Check", f"{orca_line}<br><br>{xtb_line}")

    def _on_copy_methods_paragraph(self):
        """Copy a ready-to-paste computational methods paragraph to clipboard."""
        text = (
            "All molecular geometries were built and visualized using AgyMol. "
            "Quantum chemical calculations were performed with ORCA at the B3LYP/def2-SVP level of theory, "
            "and harmonic vibrational frequency analyses were carried out to confirm true minima."
        )
        QtWidgets.QApplication.clipboard().setText(text)
        self.statusBar().showMessage("📋 Methods paragraph copied to clipboard!", 4000)

    def _on_quick_element_pill(self, sym: str):
        """Sync element pill buttons + combo brush and select *sym* for 3D drawing."""
        for s_key, btn in getattr(self, "btn_elem_pills", {}).items():
            btn.blockSignals(True)
            btn.setChecked(s_key == sym)
            btn.blockSignals(False)
        if hasattr(self, "combo_brush_element"):
            idx = self.combo_brush_element.findData(sym)
            if idx >= 0:
                self.combo_brush_element.blockSignals(True)
                self.combo_brush_element.setCurrentIndex(idx)
                self.combo_brush_element.blockSignals(False)
        self._on_select_brush_element(sym)

    def _on_quick_bond_order(self, order: int):
        """Set active bond order and apply immediately if 2 atoms are selected or molecule is diatomic."""
        self.active_draw_bond_order = order
        for o_val, btn in (
            (1, getattr(self, "btn_bo_1", None)),
            (2, getattr(self, "btn_bo_2", None)),
            (3, getattr(self, "btn_bo_3", None)),
        ):
            if btn is not None:
                btn.blockSignals(True)
                btn.setChecked(o_val == order)
                btn.blockSignals(False)
        sel = list(getattr(self.viewer, "multi_selected", None) or [])
        if not sel and getattr(self.viewer, "selected_atom_idx", -1) >= 0:
            sel = [self.viewer.selected_atom_idx]
        if len(sel) == 2 and hasattr(self, "set_bond_order"):
            self.set_bond_order(sel[0], sel[1], target_bo=order)
        elif len(getattr(self, "zatoms", []) or []) == 2 and hasattr(self, "set_bond_order"):
            self.set_bond_order(0, 1, target_bo=order)

    def _on_open_lab_exercise(self):
        """Open the self-contained Interactive Lab Exercise (.agylab) dialog."""
        from .dialog_lab_mode import LabExerciseDialog

        dlg = LabExerciseDialog(self)
        dlg.show()

    def _on_open_in_agemacs(self):
        """Open the current file or exported XYZ geometry in agemacs."""
        import os

        from .companion import send_text_to_agemacs, send_to_agemacs

        for attr in ("current_file_path", "_last_loaded_qm_log_path", "current_file"):
            cur = getattr(self, attr, None)
            if cur:
                cur_s = str(cur)
                if os.path.isfile(cur_s):
                    if not send_to_agemacs([cur_s], self):
                        QtWidgets.QMessageBox.information(
                            self,
                            "Open in agemacs",
                            f"Could not find 'agemacs' on PATH or in standard project folders.\n\nFile ready to open:\n{cur_s}",
                        )
                    return

        if (
            getattr(self, "zatoms", None)
            and getattr(self, "coords", None) is not None
            and len(self.coords) > 0
        ):
            lines = [f"{len(self.zatoms)}", "Exported from AgyMol"]
            for atom, xyz in zip(self.zatoms, self.coords):
                sym = getattr(atom, "symbol", getattr(atom, "element", "X"))
                lines.append(f"{sym:<3s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}")
            if not send_text_to_agemacs("agymolden_export.xyz", "\n".join(lines) + "\n", self):
                QtWidgets.QMessageBox.information(
                    self,
                    "Open in agemacs",
                    "Could not find 'agemacs' on PATH or in standard project folders.",
                )
            return

        QtWidgets.QMessageBox.information(
            self, "Open in agemacs", "No molecule or file is currently loaded to send to agemacs."
        )

    def _on_clear_all_3d_overlays(self):
        """1-click clear of all 3D overlays (orbital/density surfaces, vibrational arrows/animation, symmetry)."""
        if hasattr(self, "_on_clear_orbital_surface"):
            try:
                self._on_clear_orbital_surface()
            except Exception:
                pass
        if hasattr(self, "_on_stop_vibration"):
            try:
                self._on_stop_vibration()
            except Exception:
                pass
        if hasattr(self, "viewer") and self.viewer is not None:
            if hasattr(self.viewer, "vibration_vectors"):
                self.viewer.vibration_vectors = None
            if hasattr(self.viewer, "set_vibration_vectors"):
                try:
                    self.viewer.set_vibration_vectors(None)
                except Exception:
                    pass
            if hasattr(self.viewer, "symmetry_elements"):
                self.viewer.symmetry_elements = []
            self.viewer.update()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                "Cleared 3D orbital surfaces, vibrational arrows, and overlays.", 3500
            )

    def _on_send_xyz_to_agemacs(self):
        """Export current Cartesian XYZ coordinates directly to agemacs."""
        from .companion import send_text_to_agemacs

        txt = self.text_raw_xyz.toPlainText().strip() if hasattr(self, "text_raw_xyz") else ""
        if (
            not txt
            and getattr(self, "zatoms", None)
            and getattr(self, "coords", None) is not None
            and len(self.coords) > 0
        ):
            lines = [f"{len(self.zatoms)}", "Exported from AgyMol"]
            for atom, xyz in zip(self.zatoms, self.coords):
                sym = getattr(atom, "symbol", getattr(atom, "element", "X"))
                lines.append(f"{sym:<3s} {xyz[0]:14.8f} {xyz[1]:14.8f} {xyz[2]:14.8f}")
            txt = "\n".join(lines) + "\n"
        if not txt:
            QtWidgets.QMessageBox.information(self, "Export XYZ to Agemacs", "No molecule loaded.")
            return
        if not send_text_to_agemacs("agymolden_structure.xyz", txt + "\n", self):
            QtWidgets.QMessageBox.information(
                self, "Open in agemacs", "Could not launch 'agemacs'."
            )

    def _on_open_trajectory_pes_dialog(self):
        """Open (or raise) the non-modal Trajectory / Scan PES energy profile window."""
        from .dialog_trajectory_pes import TrajectoryPESDialog

        energies = getattr(self, "trajectory_energies", None) or []
        coords_list = getattr(self, "trajectory_coords", None) or []
        selected = list(getattr(self.viewer, "multi_selected", []) or [])
        if not selected and getattr(self.viewer, "selected_atom_idx", None) is not None:
            selected = [self.viewer.selected_atom_idx]
        if not selected:
            cur_path = getattr(self, "current_file_path", None)
            if cur_path and os.path.isfile(cur_path):
                import re

                try:
                    with open(cur_path, "r", encoding="utf-8", errors="replace") as f:
                        for idx_line, line in enumerate(f):
                            if idx_line > 400:
                                break
                            m_scan = re.search(
                                r"\b([BAD])\s+(\d+)\s+(\d+)(?:\s+(\d+))?(?:\s+(\d+))?\s*=", line
                            )
                            if m_scan:
                                selected = [int(g) for g in m_scan.groups()[1:] if g is not None]
                                break
                except OSError:
                    pass
        step = self.slider_trajectory.value() if hasattr(self, "slider_trajectory") else 0
        dlg = getattr(self, "_traj_pes_dialog", None)
        if dlg is None or not dlg.isVisible():
            dlg = TrajectoryPESDialog(
                self,
                energies_ev=energies,
                active_step=step,
                coords_list=coords_list,
                selected_atoms=selected,
            )
            dlg.step_selected.connect(self.slider_trajectory.setValue)
            self.slider_trajectory.valueChanged.connect(dlg.set_active_step)
            self._traj_pes_dialog = dlg
            dlg.show()
        else:
            dlg.set_data(energies, active_step=step, coords_list=coords_list)
            dlg.raise_()
            dlg.activateWindow()

    def _on_send_zmat_to_agemacs(self):
        """Export current Z-Matrix text directly to agemacs."""
        from .companion import send_text_to_agemacs

        txt = self.text_raw_zmat.toPlainText().strip() if hasattr(self, "text_raw_zmat") else ""
        if not txt and getattr(self, "zatoms", None):
            txt = format_zmatrix_text(self.zatoms).strip()
        if not txt:
            QtWidgets.QMessageBox.information(
                self, "Export Z-Matrix to Agemacs", "No Z-Matrix available."
            )
            return
        if not send_text_to_agemacs("agymolden_structure.zmat", txt + "\n", self):
            QtWidgets.QMessageBox.information(
                self, "Open in agemacs", "Could not launch 'agemacs'."
            )

    def _on_send_qm_output_to_agemacs(self):
        """Open active QM output log or Molden file in agemacs."""
        import os

        from .companion import send_to_agemacs

        candidates: List[str] = []
        for attr in (
            "_last_loaded_qm_log_path",
            "_active_molden_path",
            "_loaded_molden_path",
            "current_qm_output_file",
            "current_molden_file",
            "current_file_path",
            "current_file",
        ):
            p = getattr(self, attr, None)
            if p:
                p_s = str(p)
                if os.path.isfile(p_s):
                    candidates.append(p_s)

        monitors = []
        if hasattr(self, "dock_manager") and "job_monitor" in getattr(
            self.dock_manager, "docks", {}
        ):
            monitors.append(self.dock_manager.docks["job_monitor"].monitor)
        if getattr(self, "_job_monitor_dlg", None) is not None:
            monitors.append(self._job_monitor_dlg)
        for job_mon in monitors:
            runner = getattr(job_mon, "runner", None)
            if runner and getattr(runner, "log_file", None) and os.path.isfile(runner.log_file):
                candidates.append(runner.log_file)

        for p in candidates:
            if not send_to_agemacs([p], self):
                QtWidgets.QMessageBox.information(
                    self, "Open in agemacs", f"Could not launch 'agemacs'.\n\nFile: {p}"
                )
            return
        QtWidgets.QMessageBox.information(
            self, "Open QM Log in Agemacs", "No QM output, log, or Molden file is currently loaded."
        )

    def _on_send_any_file_to_agemacs(self):
        """Browse for any input, output, or coordinate file and open it in agemacs."""
        from .companion import send_to_agemacs

        start_dir = self._last_dir() if hasattr(self, "_last_dir") else ""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open File in Agemacs",
            start_dir,
            "Chemistry Files (*.inp *.gjf *.com *.out *.log *.xyz *.zmat *.molden *.molden.input);;All Files (*)",
        )
        if path and not send_to_agemacs([path], self):
            QtWidgets.QMessageBox.information(
                self, "Open in agemacs", f"Could not launch 'agemacs'.\n\nFile: {path}"
            )

    # Core logic
