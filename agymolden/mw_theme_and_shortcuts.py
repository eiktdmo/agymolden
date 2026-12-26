"""Theme switching, display toggles, keyboard shortcuts, pane resizing, and eventFilter for MainWindow."""

import logging
import os

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .native_style import build_breeze_palette
from .theme import DARK_THEME_QSS, LIGHT_THEME_QSS, NATIVE_BREEZE_MINIMAL_QSS

log = logging.getLogger(__name__)

from .elements import estimate_bond_length
from .forcefield import (
    adjust_hydrogens_to_valence,
    detect_connectivity,
)
from .periodic_table import PeriodicTableDialog
from .topology import (
    norm_bond,
)
from .zmatrix import (
    cartesian_to_zmatrix,
)


class ThemeAndShortcutsMixin:
    def _on_style_changed(self, style_name: str):
        self.viewer.style_mode = style_name
        self.viewer.update()

    def _on_theme_changed(self, index: int):
        theme_data = self.combo_theme.itemData(index) or "dark"
        self.set_color_theme(theme_data)

    def set_color_theme(self, theme: str):
        """Switch between dark and white themes for the entire UI, dialogs, and 3D viewport."""
        theme = theme.lower()
        self.current_theme = theme
        app = QtWidgets.QApplication.instance()
        pal = QtGui.QPalette()
        if theme == "white":
            # Switch icon theme to a light-compatible theme so standard icons (file dialogs, toolbuttons) are visible
            for light_icon_theme in ("breeze", "Breeze_Light", "Adwaita", "Tango", "hicolor"):
                if (
                    QtGui.QIcon.hasThemeIcon("go-previous")
                    or QtGui.QIcon.themeName() != light_icon_theme
                ):
                    QtGui.QIcon.setThemeName(light_icon_theme)
                    if not QtGui.QIcon.fromTheme("go-previous").isNull():
                        break

            qss = LIGHT_THEME_QSS
            self.viewer.bg_color_mode = "white"
            pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#f8fafc"))
            pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#0f172a"))
            pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor("#f1f5f9"))
            pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor("#0f172a"))
            pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#0f172a"))
            pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#0f172a"))
            pal.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor("#2563eb"))
            pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.Light, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.Midlight, QtGui.QColor("#f1f5f9"))
            pal.setColor(QtGui.QPalette.ColorRole.Dark, QtGui.QColor("#cbd5e1"))
            pal.setColor(QtGui.QPalette.ColorRole.Mid, QtGui.QColor("#94a3b8"))
            pal.setColor(QtGui.QPalette.ColorRole.Shadow, QtGui.QColor("#64748b"))
            if hasattr(self, "combo_theme"):
                idx = self.combo_theme.findData("white")
                if idx >= 0 and self.combo_theme.currentIndex() != idx:
                    self.combo_theme.blockSignals(True)
                    self.combo_theme.setCurrentIndex(idx)
                    self.combo_theme.blockSignals(False)
            if hasattr(self, "act_theme_white"):
                self.act_theme_white.setChecked(True)
        else:
            # Switch back to dark-compatible icon theme if available
            for dark_icon_theme in ("breeze-dark", "breeze", "Adwaita", "hicolor"):
                if (
                    QtGui.QIcon.hasThemeIcon("go-previous")
                    or QtGui.QIcon.themeName() != dark_icon_theme
                ):
                    QtGui.QIcon.setThemeName(dark_icon_theme)
                    if not QtGui.QIcon.fromTheme("go-previous").isNull():
                        break

            qss = DARK_THEME_QSS
            self.viewer.bg_color_mode = "dark"
            pal.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#1e1e24"))
            pal.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#fcfcfc"))
            pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor("#141618"))
            pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor("#1d1f22"))
            pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor("#292c30"))
            pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor("#fcfcfc"))
            pal.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor("#fcfcfc"))
            pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#292c30"))
            pal.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#fcfcfc"))
            pal.setColor(QtGui.QPalette.ColorRole.BrightText, QtGui.QColor("#4b4b4b"))
            pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor("#3daee9"))
            pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#ffffff"))
            pal.setColor(QtGui.QPalette.ColorRole.Light, QtGui.QColor("#151618"))
            pal.setColor(QtGui.QPalette.ColorRole.Midlight, QtGui.QColor("#1f2124"))
            pal.setColor(QtGui.QPalette.ColorRole.Dark, QtGui.QColor("#525860"))
            pal.setColor(QtGui.QPalette.ColorRole.Mid, QtGui.QColor("#373b40"))
            pal.setColor(QtGui.QPalette.ColorRole.Shadow, QtGui.QColor("#191919"))
            if hasattr(self, "combo_theme"):
                idx = self.combo_theme.findData("dark")
                if idx >= 0 and self.combo_theme.currentIndex() != idx:
                    self.combo_theme.blockSignals(True)
                    self.combo_theme.setCurrentIndex(idx)
                    self.combo_theme.blockSignals(False)
            if hasattr(self, "act_theme_dark"):
                self.act_theme_dark.setChecked(True)

        is_breeze = app is not None and app.style().objectName().lower() == "breeze"
        if is_breeze:
            breeze_pal = build_breeze_palette("light" if theme == "white" else "dark")
            if breeze_pal is not None:
                pal = breeze_pal
            if theme == "white":
                qss = (
                    NATIVE_BREEZE_MINIMAL_QSS
                    + "\nQMenuBar, QToolBar { background-color: #f1f5f9; color: #1e293b; border-bottom: 1px solid #cbd5e1; }\n"
                    + "QMenuBar::item { background-color: transparent; color: #1e293b; }\n"
                    + "QMenuBar::item:selected { background-color: #e2e8f0; color: #0f172a; }\n"
                    + "QToolButton { color: #1e293b; }\n"
                )
            else:
                qss = (
                    NATIVE_BREEZE_MINIMAL_QSS
                    + "\nQMenuBar, QToolBar { background-color: #202326; color: #fcfcfc; border-bottom: 1px solid #373b40; }\n"
                    + "QMenuBar::item { background-color: transparent; color: #fcfcfc; }\n"
                    + "QMenuBar::item:selected { background-color: #373b40; color: #ffffff; }\n"
                    + "QToolButton { color: #fcfcfc; }\n"
                )

        self.setPalette(pal)
        if app is not None:
            app.setPalette(pal)
            if self.styleSheet():
                self.setStyleSheet("")
            if app.styleSheet() != qss:
                app.setStyleSheet(qss)
        else:
            if self.styleSheet() != qss:
                self.setStyleSheet(qss)

        is_white = theme == "white"
        # Dynamic theme-sensitive label, welcome banner, and checkable ribbon toggle styles
        if hasattr(self, "welcome_banner"):
            if is_white:
                self.welcome_banner.setStyleSheet(
                    "QFrame { background-color: #eff6ff; border: 1px solid #93c5fd; border-radius: 6px; padding: 4px 8px; }"
                    "QPushButton { background-color: #2563eb; color: #ffffff; font-weight: 600; padding: 4px 10px; border-radius: 4px; }"
                    "QPushButton:hover { background-color: #1d4ed8; }"
                )
            else:
                self.welcome_banner.setStyleSheet(
                    "QFrame { background-color: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 4px 8px; }"
                    "QPushButton { background-color: #0284c7; color: #ffffff; font-weight: 600; padding: 4px 10px; border-radius: 4px; }"
                    "QPushButton:hover { background-color: #0369a1; }"
                )
        if hasattr(self, "lbl_welcome_banner"):
            self.lbl_welcome_banner.setStyleSheet(
                f"color: {'#1e293b' if is_white else '#e2e8f0'}; border: none;"
            )

        # Uniform toggle-button style: one clear OFF color (theme-aware) & one vivid ON color (#059669)
        off_bg, off_fg, off_bd, hov_bg = (
            ("#e2e8f0", "#475569", "#94a3b8", "#cbd5e1")
            if is_white
            else ("#1e293b", "#94a3b8", "#64748b", "#334155")
        )
        uniform_toggle_qss = (
            f"QPushButton {{ background-color: {off_bg}; color: {off_fg}; font-weight: 600; "
            f"padding: 4px 10px; border: 1px solid {off_bd}; border-radius: 4px; }}"
            f"QPushButton:hover {{ background-color: {hov_bg}; color: {'#0f172a' if is_white else '#f8fafc'}; }}"
            "QPushButton:checked { background-color: #059669; color: #ffffff; font-weight: bold; "
            "border: 2px solid #34d399; }"
            "QPushButton:checked:hover { background-color: #047857; }"
        )
        for attr in (
            "btn_ribbon_tweezers",
            "btn_auto_relax",
            "btn_2d_3d_split",
            "btn_toggle_right_pane",
            "btn_annotate_overlay",
            "chk_auto_h",
            "chk_impose_symmetry",
            "btn_toggle_build_sliders",
        ):
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.setStyleSheet(uniform_toggle_qss)

        if hasattr(self, "lbl_measurement"):
            self.lbl_measurement.setStyleSheet(
                f"color: {'#0369a1' if is_white else '#38bdf8'}; font-weight: bold;"
            )
        if hasattr(self, "lbl_live_geom"):
            self.lbl_live_geom.setStyleSheet(
                f"color: {'#0f172a' if is_white else '#e2e8f0'}; font-weight: bold;"
            )
        if hasattr(self, "grp_qm_summary"):
            self.grp_qm_summary.setStyleSheet(
                f"QFrame {{ background-color: {'#e2e8f0' if is_white else '#0f172a'}; "
                f"border: 1px solid {'#cbd5e1' if is_white else '#334155'}; border-radius: 5px; padding: 3px 6px; }}"
            )
        if hasattr(self, "lbl_qm_summary"):
            self.lbl_qm_summary.setStyleSheet(
                f"color: {'#0f172a' if is_white else '#f8fafc'}; font-size: 11px; border: none;"
            )
        if hasattr(self, "lbl_trajectory_step"):
            self.lbl_trajectory_step.setStyleSheet(
                f"font-weight: bold; color: {'#0369a1' if is_white else '#38bdf8'}; min-width: 65px;"
            )
        if hasattr(self, "lbl_trajectory_energy"):
            self.lbl_trajectory_energy.setStyleSheet(
                f"color: {'#047857' if is_white else '#a7f3d0'}; font-family: monospace;"
            )
        if hasattr(self, "lbl_chem_summary"):
            self.lbl_chem_summary.setStyleSheet(
                f"color: {'#0369a1' if is_white else '#38bdf8'}; font-weight: bold; padding: 0 10px;"
            )
        if hasattr(self, "lbl_choose_sym"):
            self.lbl_choose_sym.setStyleSheet(
                f"font-weight: bold; color: {'#0f172a' if is_white else '#e2e8f0'};"
            )
        if hasattr(self, "lbl_sym_group"):
            self.lbl_sym_group.setStyleSheet(
                f"font-size: 15px; font-weight: bold; color: {'#6d28d9' if is_white else '#a78bfa'}; padding: 4px;"
            )
        if hasattr(self, "lbl_sym_details"):
            self.lbl_sym_details.setStyleSheet(
                f"color: {'#475569' if is_white else '#cbd5e1'}; font-style: italic;"
            )
        if hasattr(self, "lbl_sym_reps"):
            self.lbl_sym_reps.setStyleSheet(
                f"font-family: monospace; font-size: 11px; color: {'#0f172a' if is_white else '#e2e8f0'}; "
                f"background: {'#f1f5f9' if is_white else '#0f172a'}; padding: 6px; border: 1px solid {'#cbd5e1' if is_white else '#334155'}; border-radius: 4px;"
            )
        if hasattr(self, "lbl_vib_info"):
            self.lbl_vib_info.setStyleSheet(
                f"color: {'#475569' if is_white else '#94a3b8'}; font-style: italic;"
            )
        if hasattr(self, "lbl_mo_status"):
            self.lbl_mo_status.setStyleSheet(
                f"color: {'#475569' if is_white else '#64748b'}; font-style: italic; font-size: 11px;"
            )
        if hasattr(self, "mo_ladder_widget"):
            self.mo_ladder_widget.update()
        if hasattr(self, "dock_manager") and "output_viewer" in getattr(
            self.dock_manager, "docks", {}
        ):
            ov_dock = self.dock_manager.docks["output_viewer"]
            if hasattr(ov_dock, "viewer_dlg") and hasattr(ov_dock.viewer_dlg, "refresh_theme"):
                ov_dock.viewer_dlg.refresh_theme(is_white)
        ov_win = getattr(self, "_output_viewer_win", None)
        if ov_win is not None and hasattr(ov_win, "refresh_theme"):
            ov_win.refresh_theme(is_white)
        if hasattr(self, "combo_workspace_mode"):
            if is_white:
                self.combo_workspace_mode.setStyleSheet(
                    "QComboBox { background-color: #ffffff; color: #0369a1; font-weight: bold; border: 1px solid #cbd5e1; border-radius: 4px; padding: 2px 6px; }"
                    "QComboBox::drop-down { border: none; }"
                )
            else:
                self.combo_workspace_mode.setStyleSheet(
                    "QComboBox { background-color: #0f172a; color: #38bdf8; font-weight: bold; border: 1px solid #334155; border-radius: 4px; padding: 2px 6px; }"
                    "QComboBox::drop-down { border: none; }"
                )
        if hasattr(self, "lbl_active_env"):
            if is_white:
                self.lbl_active_env.setStyleSheet(
                    "background-color: #f0fdf4; color: #047857; border: 1px solid #86efac; "
                    "border-radius: 3px; padding: 1px 6px; font-weight: bold; font-size: 11px; margin-right: 6px;"
                )
            else:
                self.lbl_active_env.setStyleSheet(
                    "background-color: #0f172a; color: #10b981; border: 1px solid #334155; "
                    "border-radius: 3px; padding: 1px 6px; font-weight: bold; font-size: 11px; margin-right: 6px;"
                )
        if hasattr(self, "btn_status_theme"):
            if is_white:
                self.btn_status_theme.setText("🌙 Dark")
                self.btn_status_theme.setStyleSheet(
                    "QPushButton { background-color: #e0f2fe; color: #0369a1; border: 1px solid #7dd3fc; "
                    "border-radius: 3px; padding: 1px 8px; font-weight: bold; font-size: 11px; margin-right: 4px; } "
                    "QPushButton:hover { background-color: #bae6fd; }"
                )
            else:
                self.btn_status_theme.setText("☀️ White")
                self.btn_status_theme.setStyleSheet(
                    "QPushButton { background-color: #1e293b; color: #fde68a; border: 1px solid #475569; "
                    "border-radius: 3px; padding: 1px 8px; font-weight: bold; font-size: 11px; margin-right: 4px; } "
                    "QPushButton:hover { background-color: #334155; }"
                )

        # Update embedded matplotlib figures if present
        fig_face = "#ffffff" if is_white else "#1e1e24"
        ax_face = "#f8fafc" if is_white else "#141418"
        text_color = "#0f172a" if is_white else "#cbd5e1"
        tick_color = "#475569" if is_white else "#94a3b8"
        grid_color = "#cbd5e1" if is_white else "#2e2e38"

        for comp_name in ("spectrum_widget", "ir_widget", "uvvis_widget"):
            w = getattr(self, comp_name, None)
            if w and getattr(w, "fig", None) is not None and getattr(w, "ax", None) is not None:
                w.fig.patch.set_facecolor(fig_face)
                w.ax.set_facecolor(ax_face)
                w.ax.tick_params(colors=tick_color)
                w.ax.xaxis.label.set_color(text_color)
                w.ax.yaxis.label.set_color(text_color)
                for spine in w.ax.spines.values():
                    spine.set_color(grid_color)
                w.ax.grid(True, color=grid_color, linestyle="--", alpha=0.6)
                if getattr(w, "canvas", None) is not None:
                    w.canvas.draw_idle()

        if hasattr(self, "_settings"):
            self._settings().setValue("color_theme", theme)
        self.viewer.update()
        try:
            bus = getattr(self, "event_bus", None)
            if bus:
                bus.theme_changed.emit(theme)
        except (RuntimeError, AttributeError):
            pass

    def apply_journal_preset(self, preset: str):
        """Apply publication-grade visual preset across viewer, theme actions, and status notification."""
        label = self.viewer.apply_journal_preset(preset)
        is_white = getattr(self.viewer, "bg_color_mode", "white") == "white"
        current_theme = getattr(self, "current_theme", "dark")
        if (is_white and current_theme != "white") or (not is_white and current_theme != "dark"):
            self.set_color_theme("white" if is_white else "dark")
        if hasattr(self, "chk_pub_outlines"):
            self.chk_pub_outlines.blockSignals(True)
            self.chk_pub_outlines.setChecked(self.viewer.show_publication_outlines)
            self.chk_pub_outlines.blockSignals(False)
        self.statusBar().showMessage(f"🎨 Applied Journal Figure Preset: {label}", 4000)

    def _on_toggle_labels(self, enabled: bool):
        self.viewer.show_labels = enabled
        self.viewer.update()

    def _on_toggle_indices(self, enabled: bool):
        self.viewer.show_indices = enabled
        self.viewer.update()

    def _on_toggle_dipole(self, enabled: bool):
        self.viewer.show_dipole = enabled
        self.viewer.update()

    def _on_toggle_charges(self, enabled: bool):
        self.viewer.show_charges = enabled
        self.viewer.update()

    def _on_toggle_hbonds(self, enabled: bool):
        self.viewer.show_hbonds = enabled
        self.viewer.update()

    def _on_toggle_nci(self, enabled: bool):
        self.viewer.show_nci = enabled
        self.viewer.update()
        state_str = "Enabled" if enabled else "Disabled"
        self.statusBar().showMessage(
            f"Non-Covalent Interactions (π-π, Halogen Bonds): {state_str}", 3000
        )

    def _on_toggle_forces(self, enabled: bool):
        self.viewer.show_forces = enabled
        self.viewer.update()

    def _on_toggle_camera_projection(self):
        """Toggle between Perspective and Orthographic camera projection."""
        is_ortho = self.viewer.toggle_orthographic()
        if hasattr(self, "btn_camera_proj"):
            self.btn_camera_proj.setText("Ortho" if is_ortho else "Persp")
            self.btn_camera_proj.setStyleSheet(
                "background-color: #0284c7; color: white; font-weight: bold;" if is_ortho else ""
            )
        mode_str = "Orthographic (Parallel)" if is_ortho else "Perspective"
        self.statusBar().showMessage(f"Camera Projection: {mode_str}", 2500)

    def _on_open_cluster_script_generator(self):
        """Open HPC cluster batch submission script generator (SLURM / PBS / LSF / SGE)."""
        from .dialog_cluster_script import ClusterScriptDialog

        dlg = ClusterScriptDialog(self, input_filename="calculation.inp")
        dlg.exec()

    def _on_open_qc_doctor(self):
        """Analyze calculation logs or output files with the AgyMol QC Doctor."""
        path = getattr(self, "_last_loaded_qm_log_path", None)
        log_text = ""
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    log_text = f.read()
            except Exception:
                logging.getLogger(__name__).debug("Ignored exception", exc_info=True)
        elif hasattr(self, "_job_monitor_dlg") and self._job_monitor_dlg:
            log_text = getattr(self._job_monitor_dlg, "raw_log_text", "")

        if not log_text:
            QtWidgets.QMessageBox.information(
                self,
                "QC Doctor",
                "Please load or run a Quantum Chemistry calculation log (.out / .log) first.",
            )
            return

        from .dialog_qc_doctor import QCDoctorDialog

        dlg = QCDoctorDialog(self, log_text=log_text)
        dlg.exec()

    def _on_open_workflow_pipeline_dialog(self):
        """Open Workflow Pipeline / Multi-Stage Recipe dialog."""
        from .calc_runner.dialog_pipeline import WorkflowPipelineDialog

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else ["O", "H", "H"]
        coords = (
            np.array(self.coords, dtype=np.float64, copy=True)
            if (self.coords is not None and len(self.coords) > 0)
            else np.zeros((3, 3))
        )
        dlg = WorkflowPipelineDialog(
            parent=self,
            symbols=symbols,
            coords=coords,
            work_dir=os.path.join(os.getcwd(), "workflow_run"),
        )
        dlg.exec()

    def _on_align_principal_axes(self):
        """Align molecule COM to origin and rotate onto principal inertial axes."""
        from .builtin_plugins.align_principal_axes import PrincipalAxesAlignerPlugin
        from .plugin_api import PluginContext

        plugin = PrincipalAxesAlignerPlugin()
        context = PluginContext(self)
        plugin.run(context)

    def _on_open_command_palette(self):
        """Open modern searchable Command Palette (Ctrl+K)."""
        from .dialog_command_palette import CommandItem, CommandPaletteDialog

        commands = [
            # Calculations & Execution
            CommandItem(
                "AgyMol QC Doctor (Crash Diagnostician)",
                "Calculate",
                "Ctrl+Alt+D",
                self._on_open_qc_doctor,
                "doctor diagnostic scf fix repair crash error",
            ),
            CommandItem(
                "Run ORCA Calculation",
                "Calculate",
                "Ctrl+R",
                self._on_quick_run_orca,
                "orca dft dft-d opt freq sp",
            ),
            CommandItem(
                "Open Universal Job Monitor & Convergence",
                "Calculate",
                "Ctrl+J",
                self._on_open_job_monitor,
                "monitor scf plot live logs",
            ),
            CommandItem(
                "HPC Batch Script Generator (SLURM / PBS)",
                "Calculate",
                "",
                self._on_open_cluster_script_generator,
                "cluster slurm pbs sge hpc submit",
            ),
            CommandItem(
                "Generate Quantum Chemistry Input Deck",
                "Calculate",
                "Ctrl+G",
                self._on_open_qm_dialog,
                "input deck orca gaussian pyscf psi4",
            ),
            CommandItem(
                "Optimize Geometry (Force Field / xTB)",
                "Calculate",
                "Ctrl+Shift+O",
                self._on_optimize_geometry,
                "minimize uff mmff xtb relax",
            ),
            CommandItem(
                "Workflow Pipeline / Multi-Stage Recipe",
                "Calculate",
                "",
                self._on_open_workflow_pipeline_dialog,
                "pipeline recipe sequence multistep",
            ),
            CommandItem(
                "Visual Workflow DAG Studio",
                "Calculate",
                "",
                self._on_open_workflow_dag,
                "dag graph workflow pipeline stages",
            ),
            # Wavefunction & Real-Space Surfaces
            CommandItem(
                "Volumetric Orbitals & Density Studio",
                "Surfaces",
                "Ctrl+Alt+O",
                self._on_open_volumetric_dialog,
                "orbitals homo lumo density cubes marching",
            ),
            CommandItem(
                "3D Electrostatic Potential (ESP) Map",
                "Surfaces",
                "Ctrl+Alt+P",
                lambda: self._on_open_volumetric_dialog(target_tab="esp"),
                "esp potential electrostatic charge surface",
            ),
            CommandItem(
                "2D Planar ESP Slice & Contours",
                "Surfaces",
                "",
                self._on_open_esp_2d_dialog,
                "esp 2d contour slice plane",
            ),
            CommandItem(
                "Multiwfn Real-Space Analysis (NCI / ELF / LOL)",
                "Surfaces",
                "",
                self._on_open_multiwfn_dialog,
                "multiwfn nci rdg elf lol basin",
            ),
            # Reaction Paths & Conformers
            CommandItem(
                "Interactive IRC Reaction Sweeper",
                "Reactivity",
                "",
                self._on_open_irc_sweeper,
                "irc sweeper reaction barrier mep path ts",
            ),
            CommandItem(
                "Transition State IDPP Path Interpolator",
                "Reactivity",
                "",
                self._on_open_reaction_path_dialog,
                "ts idpp transit interpolation saddle",
            ),
            CommandItem(
                "CREST Conformer Ensemble Explorer",
                "Conformers",
                "",
                self._on_open_crest_explorer,
                "crest ensemble boltzmann cluster conformers",
            ),
            CommandItem(
                "1D/2D Conformer PES Scan",
                "Conformers",
                "",
                self._on_conformer_search,
                "pes scan dihedral rigid relaxed",
            ),
            # Builder & Structure Tools
            CommandItem(
                "Cycle Welder & Ring Annulation",
                "Builder",
                "Ctrl+W",
                self._on_open_cycle_welder,
                "cycle ring welder fuse annulate benzene",
            ),
            CommandItem(
                "Add Hydrogens (Valence Fill)",
                "Builder",
                "Ctrl+H",
                self._on_add_hydrogens,
                "hydrogens add valency protonate",
            ),
            CommandItem(
                "Clean 3D Geometry (UFF / MMFF)",
                "Builder",
                "",
                self._on_optimize_geometry,
                "clean uff forcefield rough 3d minimize",
            ),
            CommandItem(
                "Periodic Table Element Picker",
                "Builder",
                "",
                lambda: PeriodicTableDialog(self).exec(),
                "element periodic table c n o",
            ),
            CommandItem(
                "Fragment Library Picker",
                "Builder",
                "",
                self._on_open_fragment_library,
                "fragments amino acid functional group",
            ),
            CommandItem(
                "Align Principal Axes / Moments of Inertia",
                "Geometry",
                "",
                self._on_align_principal_axes,
                "align inertia axes center orientation",
            ),
            # Export & Publishing
            CommandItem(
                "Export Scalable Vector Graphics (SVG)",
                "Export",
                "",
                self._on_export_svg,
                "svg vector export publication drawing image png",
            ),
            CommandItem(
                "Export High-DPI Publication Image",
                "Export",
                "Ctrl+Shift+E",
                self._on_export_image,
                "dpi png export figure resolution publication",
            ),
            CommandItem(
                "Export Supporting Information (SI) Bundle",
                "Export",
                "",
                self._on_export_reproducibility_bundle,
                "si bundle zip reproducibility supporting information",
            ),
            CommandItem(
                "Copy Image to Clipboard",
                "Export",
                "Ctrl+Shift+C",
                lambda: self.copy_image_to_clipboard(transparent=True, scale=2, clean_only=True),
                "copy clipboard figure image",
            ),
            CommandItem(
                "Export Molecular Coordinates (XYZ / PDB / SDF / Mol2 / CIF)",
                "Export",
                "",
                self._on_export_xyz,
                "export xyz pdb sdf mol2 cif coordinates",
            ),
            CommandItem(
                "Export Tripos Mol2 File",
                "Export",
                "",
                self._on_export_mol2,
                "export mol2 tripos docking",
            ),
            CommandItem(
                "Export Crystallographic CIF File",
                "Export",
                "",
                self._on_export_cif,
                "export cif crystal solid state",
            ),
            # App Settings & Help
            CommandItem(
                "Application Preferences & Rendering Options",
                "Settings",
                "",
                self._on_open_preferences,
                "preferences theme background color rendering",
            ),
            CommandItem(
                "Unit & Energy Converter",
                "Tools",
                "",
                self._open_unit_converter,
                "convert hartree kcal kj ev cm-1",
            ),
            CommandItem(
                "Interactive Onboarding Tour",
                "Help",
                "",
                self._on_open_onboarding_tour,
                "tour guide walkthrough welcome help",
            ),
        ]

        dlg = CommandPaletteDialog(self, commands=commands)
        dlg.exec()

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        key = event.key()

        # Handle 'b', 'a', 'd' partial reorder shortcuts when not typing in text editor or Z-matrix table
        focus_w = QtWidgets.QApplication.focusWidget()
        in_table = focus_w is self.table_widget or (
            focus_w is not None and self.table_widget.isAncestorOf(focus_w)
        )
        is_typing = isinstance(
            focus_w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)
        )

        # If the user clicked a cell in the Z-Matrix table and starts typing a letter/number,
        # let QTableWidget open its inline editor rather than triggering 3D viewport hotkeys!
        if in_table and not is_typing:
            modifiers = event.modifiers()
            is_ctrl = bool(modifiers & QtCore.Qt.KeyboardModifier.ControlModifier)
            if not is_ctrl and event.text() and event.text().isprintable():
                cur_item = self.table_widget.currentItem()
                if cur_item and (cur_item.flags() & QtCore.Qt.ItemFlag.ItemIsEditable):
                    self.table_widget.editItem(cur_item)
                    editor = QtWidgets.QApplication.focusWidget()
                    if isinstance(editor, QtWidgets.QLineEdit):
                        editor.setText(event.text())
                    return

        if not is_typing:
            modifiers = event.modifiers()
            is_ctrl = bool(modifiers & QtCore.Qt.KeyboardModifier.ControlModifier)
            is_shift = bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier)
            is_alt = bool(modifiers & QtCore.Qt.KeyboardModifier.AltModifier)

            if is_ctrl:
                if key == QtCore.Qt.Key.Key_K and not is_shift and not is_alt:
                    self._on_open_command_palette()
                    return
                elif key == QtCore.Qt.Key.Key_Z and not is_shift:
                    self.undo()
                    return
                elif key == QtCore.Qt.Key.Key_Y or (key == QtCore.Qt.Key.Key_Z and is_shift):
                    self.redo()
                    return
                elif key == QtCore.Qt.Key.Key_C and not is_shift:
                    self._copy_selected_fragment()
                    return
                elif key == QtCore.Qt.Key.Key_C and is_shift:
                    # Ctrl+Shift+C: Copy publication-quality image to clipboard
                    self.copy_image_to_clipboard(transparent=True, scale=2, clean_only=True)
                    return
                elif key == QtCore.Qt.Key.Key_V and not is_shift:
                    self._on_paste()
                    return
                elif key == QtCore.Qt.Key.Key_V and is_shift:
                    # Ctrl+Shift+V: Direct load XYZ coordinates from clipboard into program
                    self._on_paste_as_new_molecule()
                    return
                elif key == QtCore.Qt.Key.Key_A and not is_shift:
                    # Ctrl+A: Select all atoms in the 3D viewport
                    self.viewer.multi_selected = list(range(len(self.zatoms)))
                    self.viewer.selected_atom_idx = 0 if len(self.zatoms) > 0 else None
                    self.viewer.update()
                    self.statusBar().showMessage(f"Selected all {len(self.zatoms)} atoms", 2500)
                    return
                elif key == QtCore.Qt.Key.Key_D and not is_shift:
                    # Ctrl+D: Deselect all atoms
                    self.viewer.multi_selected = []
                    self.viewer.selected_atom_idx = None
                    self.viewer.update()
                    self.statusBar().showMessage("Deselected all atoms", 2000)
                    return

            # Center / Reset view with Spacebar
            if key == QtCore.Qt.Key.Key_Space and not is_ctrl and not is_shift:
                self.viewer.auto_center()
                self.statusBar().showMessage("Centered 3D view (Space)", 2000)
                return

            # F5: Toggle Perspective / Orthographic projection (VMD / GaussView style)
            if key == QtCore.Qt.Key.Key_F5 and not is_ctrl and not is_shift:
                self._on_toggle_camera_projection()
                return

            # Hotkeys for view planes: X (YZ plane), Y (XZ plane), Z (XY plane)
            if not is_ctrl and not is_alt and not is_shift:
                if key == QtCore.Qt.Key.Key_X:
                    self.viewer.set_camera_plane_view("YZ")
                    self.statusBar().showMessage("Snapped view to YZ plane (along X axis)", 2000)
                    return
                elif key == QtCore.Qt.Key.Key_Y:
                    self.viewer.set_camera_plane_view("XZ")
                    self.statusBar().showMessage("Snapped view to XZ plane (along Y axis)", 2000)
                    return
                elif key == QtCore.Qt.Key.Key_Z:
                    self.viewer.set_camera_plane_view("XY")
                    self.statusBar().showMessage("Snapped view to XY plane (along Z axis)", 2000)
                    return
                elif key in (QtCore.Qt.Key.Key_QuoteLeft, QtCore.Qt.Key.Key_AsciiTilde):
                    # Backquote / Tilde: 180 degree camera flip (Chemcraft style)
                    self.viewer.flip_camera_180()
                    self.statusBar().showMessage("Flipped 3D view 180° horizontally (`/~)", 2000)
                    return

            # Tab key toggles between ✏️ Build and 🔍 Inspect mode
            if key == QtCore.Qt.Key.Key_Tab and not is_ctrl and not is_shift:
                cur_m = getattr(self.viewer, "interaction_mode", "build")
                self.set_interaction_mode("inspect" if cur_m == "build" else "build")
                return

            # Alt+B / Alt+A / Alt+D: Molden Partial Z-Matrix Reorder
            if is_alt:
                if key == QtCore.Qt.Key.Key_B:
                    self._start_partial_reorder("bond")
                    return
                elif key == QtCore.Qt.Key.Key_A:
                    self._start_partial_reorder("angle")
                    return
                elif key == QtCore.Qt.Key.Key_D:
                    self._start_partial_reorder("dihedral")
                    return

            # Bond order change hotkeys: 1, 2, 3 (when a bond is selected or hovered)
            bond_order_map = {
                QtCore.Qt.Key.Key_1: 1,
                QtCore.Qt.Key.Key_2: 2,
                QtCore.Qt.Key.Key_3: 3,
            }
            if key in bond_order_map and not is_ctrl and not is_alt:
                target_bo = bond_order_map[key]
                sel_bond = getattr(self.viewer, "selected_bond", None)
                if sel_bond is not None:
                    u, v = sel_bond
                    self.set_bond_order(u, v, target_bo=target_bo)
                    return
                elif len(self.viewer.multi_selected) == 2:
                    u, v = self.viewer.multi_selected
                    # Verify if this pair is an existing bond
                    curr_bonds = self._current_explicit_bonds()
                    if norm_bond(u, v) in curr_bonds:
                        self.set_bond_order(u, v, target_bo=target_bo)
                        return

            if key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                self._on_delete_selected_atom()
                return

            # Quick-Element Hotkeys (Avogadro / GaussView style):
            # Keys: C, H, O, N, S, P, F, B, X, Si (Shift+S), Cl (Shift+C), Br (Shift+B), I
            elem_map = {
                QtCore.Qt.Key.Key_C: "Cl" if is_shift else "C",
                QtCore.Qt.Key.Key_H: "H",
                QtCore.Qt.Key.Key_O: "O",
                QtCore.Qt.Key.Key_N: "N",
                QtCore.Qt.Key.Key_S: "Si" if is_shift else "S",
                QtCore.Qt.Key.Key_P: "P",
                QtCore.Qt.Key.Key_F: "F",
                QtCore.Qt.Key.Key_B: "Br" if is_shift else "B",
                QtCore.Qt.Key.Key_I: "I",
                QtCore.Qt.Key.Key_X: "X",
            }
            if key in elem_map:
                chosen_elem = elem_map[key]
                # If an atom is currently selected in the viewport AND we are in Build mode, mutate its element!
                sel_idx = getattr(self.viewer, "selected_atom_idx", None)
                if (
                    getattr(self.viewer, "interaction_mode", "build") == "build"
                    and sel_idx is not None
                    and 0 <= sel_idx < len(self.zatoms)
                ):
                    old_sym = self.zatoms[sel_idx].symbol
                    if old_sym != chosen_elem:
                        self._push_undo_state()
                        sym_res = self._get_active_imposed_symmetry()
                        if sym_res is not None and len(self.coords) == len(self.zatoms):
                            atom_frag = {
                                "name": chosen_elem,
                                "symbols": [chosen_elem],
                                "coords": [(0.0, 0.0, 0.0)],
                                "connect_idx": 0,
                            }
                            n_sites = self._attach_fragment_to_atom_or_orbit(
                                sel_idx, atom_frag, conn_idx=0, relax_iters=80
                            )
                            self.statusBar().showMessage(
                                f"Mutated {n_sites} symmetry-equivalent atoms: {old_sym} ➔ {chosen_elem}",
                                4000,
                            )
                            return
                        # Detect connectivity before mutation to know neighbors
                        curr_bonds = detect_connectivity(
                            [a.symbol for a in self.zatoms], self.coords
                        )
                        neighbors = []
                        for u, v in curr_bonds:
                            if u == sel_idx:
                                neighbors.append(v)
                            elif v == sel_idx:
                                neighbors.append(u)

                        self.zatoms[sel_idx].symbol = chosen_elem
                        symbols = [a.symbol for a in self.zatoms]
                        coords = np.copy(self.coords)

                        # Adjust bond length to partner if mutating H to heavy atom (e.g. H -> O), not for X
                        if old_sym == "H" and chosen_elem not in ("H", "X") and neighbors:
                            partner = neighbors[0]
                            p_dir = coords[sel_idx] - coords[partner]
                            p_len = np.linalg.norm(p_dir)
                            if p_len > 1e-4:
                                new_d = estimate_bond_length(chosen_elem, symbols[partner])
                                coords[sel_idx] = coords[partner] + (p_dir / p_len) * new_d

                        if (
                            chosen_elem not in ("X", "H")
                            and getattr(self, "chk_auto_h", None)
                            and self.chk_auto_h.isChecked()
                        ):
                            targets_to_adjust = [sel_idx] + neighbors
                            adj_symbols, adj_coords = adjust_hydrogens_to_valence(
                                symbols, coords, target_atom_indices=targets_to_adjust
                            )
                            new_zatoms = cartesian_to_zmatrix(
                                adj_symbols, adj_coords, existing_zatoms=self.zatoms
                            )
                            self.set_molecule_from_zatoms(new_zatoms)
                        else:
                            self.coords = coords
                            self.table_widget.load_zatoms(self.zatoms)
                            self.update_geometry_live()
                        self.statusBar().showMessage(
                            f"Mutated atom #{sel_idx + 1}: {old_sym} ➔ {chosen_elem}", 3500
                        )
                else:
                    # No atom selected: switch drawing brush element
                    self.last_added_element = chosen_elem
                    self.viewer.brush_element = chosen_elem
                    self.last_item_type = "element"
                    self.stored_fragment = None
                    self.last_added_fragment = None
                    self._update_viewer_drag_label()
                    self.viewer.update()
                    self.statusBar().showMessage(
                        f"Active drawing brush switched to: {chosen_elem}", 3000
                    )
                return

        if key == QtCore.Qt.Key.Key_Escape:
            if getattr(self, "pending_add_atom_mode", False):
                self.pending_add_atom_mode = False
                self.statusBar().showMessage("Add atom mode cancelled", 2000)
                return
            if self.viewer.partial_reorder_mode:
                self._cancel_partial_reorder()
                return
            if self.viewer.reordering_active:
                self._cancel_reorder()
                return
            if self.viewer.picking_active:
                self.viewer.picking_active = False
                self.viewer.picking_banner = ""
                self.viewer.picked_references = []
                self.pending_new_element = None
                self.picked_references = []
                self.viewer.update()
                self.statusBar().showMessage("Atom selection aborted!", 3000)
                return
            if getattr(self.viewer, "active_isosurfaces", None):
                self._on_clear_orbital_surface()
                self.statusBar().showMessage("Cleared 3D orbital / isosurface (Esc)", 2500)
                return
        elif key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
            if self.viewer.reordering_active:
                self._apply_reorder()
                return

        super().keyPressEvent(event)

    def _on_ctrl_arrow_resize(self, direction: str) -> None:
        """Handle Window-wide Ctrl+Arrow pane resizing unless typing in an editable text box."""
        focus_w = QtWidgets.QApplication.focusWidget()
        if isinstance(
            focus_w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)
        ):
            if not focus_w.isReadOnly():
                return
        if self._resize_active_pane(direction):
            self.statusBar().showMessage(f"Resized active pane ({direction})", 1500)

    def equalize_panes(self) -> None:
        """Equalize visible pane sizes in main_splitter and zmat_splitter (Agemacs-style)."""
        for sp_name in ("main_splitter", "zmat_splitter"):
            sp = getattr(self, sp_name, None)
            if sp is None or sp.count() < 2:
                continue
            vis = [i for i in range(sp.count()) if not sp.widget(i).isHidden()]
            if len(vis) >= 2:
                sp.setSizes([1000 if not sp.widget(i).isHidden() else 0 for i in range(sp.count())])

    def _resize_active_pane(self, direction: str, step: int = 48) -> bool:
        """Agemacs-style Ctrl+Arrow pane/dock resizing for active splits and docked panels."""
        focus_w = QtWidgets.QApplication.focusWidget()
        main_sp = getattr(self, "main_splitter", None)
        zmat_sp = getattr(self, "zmat_splitter", None)

        # Priority 1: Focused inner QSplitter of matching orientation (Agemacs-style)
        target_orient = (
            QtCore.Qt.Orientation.Horizontal
            if direction in ("left", "right")
            else QtCore.Qt.Orientation.Vertical
        )
        w = focus_w
        while w is not None and w is not self:
            p = w.parentWidget()
            if (
                isinstance(p, QtWidgets.QSplitter)
                and p is not main_sp
                and p is not zmat_sp
                and p.orientation() == target_orient
                and p.count() >= 2
            ):
                idx = p.indexOf(w)
                sizes = p.sizes()
                visible_others = [
                    i
                    for i in range(p.count())
                    if i != idx and not p.widget(i).isHidden() and sizes[i] > 0
                ]
                if visible_others:
                    other = min(visible_others, key=lambda i: abs(i - idx))
                    delta = -step if direction in ("left", "up") else step
                    new_cur = max(100, sizes[idx] + delta)
                    diff = new_cur - sizes[idx]
                    if sizes[other] - diff >= 100:
                        sizes[idx] = new_cur
                        sizes[other] -= diff
                        p.setSizes(sizes)
                        return True
            w = p

        docks = [
            d
            for d in self.findChildren(QtWidgets.QDockWidget)
            if d.isVisible() and not d.isFloating()
        ]
        right_docks = [
            d
            for d in docks
            if self.dockWidgetArea(d) == QtCore.Qt.DockWidgetArea.RightDockWidgetArea
        ]
        left_docks = [
            d
            for d in docks
            if self.dockWidgetArea(d) == QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
        ]
        bottom_docks = [
            d
            for d in docks
            if self.dockWidgetArea(d) == QtCore.Qt.DockWidgetArea.BottomDockWidgetArea
        ]

        def _focused_dock(candidates):
            if focus_w is None:
                return None
            for d in candidates:
                if d is focus_w or d.isAncestorOf(focus_w):
                    return d
            return None

        # Priority 2 & 3: Focused dock, then main splitters, then fallback docks
        # Divider-direction convention: Ctrl+Left/Up moves divider left/up (-step), Ctrl+Right/Down moves divider right/down (+step)
        if direction in ("left", "right"):
            fdock = _focused_dock(right_docks + left_docks)
            if fdock is not None:
                area = self.dockWidgetArea(fdock)
                grow = (
                    (direction == "left")
                    if area == QtCore.Qt.DockWidgetArea.RightDockWidgetArea
                    else (direction == "right")
                )
                cur_w = max(240, fdock.width())
                new_w = max(
                    240, min(max(360, int(self.width() * 0.80)), cur_w + (step if grow else -step))
                )
                self.resizeDocks([fdock], [new_w], QtCore.Qt.Orientation.Horizontal)
                return True

            if main_sp is not None and main_sp.count() >= 2:
                right_w = getattr(self, "right_stack", None) or main_sp.widget(1)
                if right_w is not None and not right_w.isHidden():
                    sizes = main_sp.sizes()
                    if len(sizes) >= 2 and sum(sizes[:2]) > 0:
                        total = sizes[0] + sizes[1]
                        delta = -step if direction == "left" else step
                        new_left = max(160, min(total - 160, sizes[0] + delta))
                        main_sp.setSizes([new_left, total - new_left])
                        return True

            if right_docks or left_docks:
                d = (right_docks or left_docks)[0]
                area = self.dockWidgetArea(d)
                grow = (
                    (direction == "left")
                    if area == QtCore.Qt.DockWidgetArea.RightDockWidgetArea
                    else (direction == "right")
                )
                cur_w = max(240, d.width())
                new_w = max(
                    240, min(max(360, int(self.width() * 0.80)), cur_w + (step if grow else -step))
                )
                self.resizeDocks([d], [new_w], QtCore.Qt.Orientation.Horizontal)
                return True
            return False

        if direction in ("up", "down"):
            fdock = _focused_dock(bottom_docks)
            in_zmat = (
                zmat_sp is not None
                and focus_w is not None
                and (zmat_sp is focus_w or zmat_sp.isAncestorOf(focus_w))
            )
            if fdock is not None or (bottom_docks and not in_zmat):
                d = fdock or bottom_docks[0]
                grow = direction == "up"
                cur_h = max(140, d.height())
                new_h = max(
                    140, min(max(240, int(self.height() * 0.80)), cur_h + (step if grow else -step))
                )
                self.resizeDocks([d], [new_h], QtCore.Qt.Orientation.Vertical)
                return True

            if zmat_sp is not None and zmat_sp.isVisibleTo(self) and zmat_sp.count() >= 2:
                sizes = zmat_sp.sizes()
                if len(sizes) >= 2 and sum(sizes[:2]) > 0:
                    total = sizes[0] + sizes[1]
                    delta = -step if direction == "up" else step
                    new_top = max(100, min(total - 100, sizes[0] + delta))
                    zmat_sp.setSizes([new_top, total - new_top])
                    return True
            return False
        return False

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.KeyPress:
            key_event: QtGui.QKeyEvent = event
            key = key_event.key()
            modifiers = key_event.modifiers()
            is_ctrl = bool(modifiers & QtCore.Qt.KeyboardModifier.ControlModifier)
            is_shift = bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier)
            is_alt = bool(modifiers & QtCore.Qt.KeyboardModifier.AltModifier)

            # Do not intercept if user is typing text in an actual text editor / line edit
            focus_w = QtWidgets.QApplication.focusWidget()
            is_typing = isinstance(
                focus_w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)
            )
            is_editable_typing = is_typing and not focus_w.isReadOnly()

            if (
                is_ctrl
                and not is_shift
                and key
                in (
                    QtCore.Qt.Key.Key_Left,
                    QtCore.Qt.Key.Key_Right,
                    QtCore.Qt.Key.Key_Up,
                    QtCore.Qt.Key.Key_Down,
                )
            ):
                if is_alt or not is_editable_typing:
                    dir_map = {
                        QtCore.Qt.Key.Key_Left: "left",
                        QtCore.Qt.Key.Key_Right: "right",
                        QtCore.Qt.Key.Key_Up: "up",
                        QtCore.Qt.Key.Key_Down: "down",
                    }
                    if self._resize_active_pane(dir_map[key]):
                        return True

            if is_ctrl and not is_typing:
                if key == QtCore.Qt.Key.Key_Z and not is_shift:
                    self.undo()
                    return True
                elif key == QtCore.Qt.Key.Key_Y or (key == QtCore.Qt.Key.Key_Z and is_shift):
                    self.redo()
                    return True
                elif key == QtCore.Qt.Key.Key_C and not is_shift:
                    self._copy_selected_fragment()
                    return True
                elif key == QtCore.Qt.Key.Key_C and is_shift:
                    # Ctrl+Shift+C: Copy publication-quality image to clipboard
                    self.copy_image_to_clipboard(transparent=True, scale=2, clean_only=True)
                    return True
                elif key == QtCore.Qt.Key.Key_V and not is_shift:
                    self._on_paste()
                    return True
                elif key == QtCore.Qt.Key.Key_V and is_shift:
                    # Ctrl+Shift+V: Direct load XYZ coordinates from clipboard into program
                    self._on_paste_as_new_molecule()
                    return True

        return super().eventFilter(watched, event)

    # ── Configurable Shortcut Registry & Phase 2 Viewport Toggles ──────────
    CUSTOM_SHORTCUT_SPECS = [
        ("toggle_impostors", "Toggle GL3.3 Impostor Spheres/Cylinders", "Alt+Shift+I", "act_toggle_impostors"),
        ("toggle_ssao", "Toggle Screen-Space Ambient Occlusion (SSAO)", "Alt+Shift+O", "act_toggle_ssao"),
        ("toggle_depth_cue", "Toggle Atmospheric Depth Cueing / Fog", "Alt+Shift+D", "act_toggle_depth_cue"),
        ("toggle_symmetry_overlay", "Toggle 3D Symmetry Elements (C_n, σ, i)", "Alt+Shift+Y", "act_toggle_symmetry_overlay"),
        ("toggle_nci", "Toggle 3D Non-Covalent Interactions", "Alt+Shift+N", "act_toggle_nci"),
    ]

    def apply_custom_shortcuts(self) -> None:
        """Apply persisted shortcut overrides from QSettings('Preferences') to MainWindow actions."""
        try:
            from .session_state import get_settings

            settings = get_settings("Preferences")
            for key, _label, default_seq, attr_name in self.CUSTOM_SHORTCUT_SPECS:
                act = getattr(self, attr_name, None)
                if act is None:
                    continue
                seq = str(settings.value(f"shortcuts/{key}", default_seq, type=str) or "").strip()
                act.setShortcut(QtGui.QKeySequence(seq))
        except Exception:
            pass

    def _on_toggle_impostors(self, checked: bool) -> None:
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.enable_impostors = bool(checked)
            self.viewer.use_modern_shaders = bool(checked)
            self.viewer.update()
        if hasattr(self, "act_toggle_impostors"):
            self.act_toggle_impostors.blockSignals(True)
            self.act_toggle_impostors.setChecked(bool(checked))
            self.act_toggle_impostors.blockSignals(False)
        try:
            from .session_state import get_settings

            s = get_settings("Preferences")
            s.setValue("viewport/modern_shaders", bool(checked))
            s.setValue("viewport/impostors", bool(checked))
        except Exception:
            pass

    def _on_toggle_ssao(self, checked: bool) -> None:
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.enable_ssao = bool(checked)
            self.viewer.update()
        if hasattr(self, "act_toggle_ssao"):
            self.act_toggle_ssao.blockSignals(True)
            self.act_toggle_ssao.setChecked(bool(checked))
            self.act_toggle_ssao.blockSignals(False)
        try:
            from .session_state import get_settings

            get_settings("Preferences").setValue("viewport/ssao", bool(checked))
        except Exception:
            pass

    def _on_toggle_depth_cue(self, checked: bool) -> None:
        if hasattr(self, "viewer") and self.viewer is not None:
            self.viewer.depth_cue = bool(checked)
            self.viewer.update()
        if hasattr(self, "act_toggle_depth_cue"):
            self.act_toggle_depth_cue.blockSignals(True)
            self.act_toggle_depth_cue.setChecked(bool(checked))
            self.act_toggle_depth_cue.blockSignals(False)
        try:
            from .session_state import get_settings

            get_settings("Preferences").setValue("viewport/depth_cue", bool(checked))
        except Exception:
            pass

    def _on_toggle_symmetry_overlay(self, checked: bool) -> None:
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return
        if not checked:
            viewer.set_symmetry_overlay(None, show=False)
        else:
            sym_res = getattr(self, "_current_sym_res", None) or getattr(self, "current_sym_result", None)
            if sym_res is None and len(getattr(self, "zatoms", [])) > 0:
                try:
                    from .symmetry import find_symmetry_operations

                    tol = float(self.spin_sym_tol.value()) if hasattr(self, "spin_sym_tol") else 0.15
                    syms = [a.symbol for a in self.zatoms]
                    sym_res = find_symmetry_operations(syms, self.coords, tolerance=tol)
                    self._current_sym_res = sym_res
                except Exception:
                    sym_res = None
            if sym_res is not None:
                viewer.set_symmetry_overlay(sym_res, show=True)
            else:
                viewer.show_symmetry_elements = True
                viewer.update()
        if hasattr(self, "act_toggle_symmetry_overlay"):
            self.act_toggle_symmetry_overlay.blockSignals(True)
            self.act_toggle_symmetry_overlay.setChecked(bool(checked))
            self.act_toggle_symmetry_overlay.blockSignals(False)
