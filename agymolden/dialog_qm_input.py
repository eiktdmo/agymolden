"""
Quantum Chemistry Calculation Setup Dialog (GaussView-style).

Provides an interactive GUI to configure calculations (Job Type, Method, Basis,
Solvation, Charge, Multiplicity, Hardware resources) and preview/export the
generated input file for any supported QM package (Gaussian, ORCA, PySCF,
openLOWDIN, xTB, Q-Chem, etc.).
"""

import os
from typing import Dict, List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .qm_input_generator import (
    COMMON_BASIS_SETS,
    COMMON_METHODS,
    COMMON_SOLVENTS,
    QM_GENERATORS,
    GaussianGenerator,
    QMCalculationParameters,
)
from .zmatrix import ZAtom


class QMRunConfirmDialog(QtWidgets.QDialog):
    """
    Launch confirmation screen before starting calculation.
    Shows current file name and folder tree with options to rename or browse destination.
    """

    def __init__(
        self,
        parent: QtWidgets.QWidget,
        default_filename: str,
        default_dir: str,
        content: str,
        qm_name: str,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Launch {qm_name} Calculation")
        self.resize(580, 260)
        self.content = content
        self.qm_name = qm_name

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(12)

        info_lbl = QtWidgets.QLabel(
            f"<b>Ready to launch {qm_name} calculation.</b><br>"
            "<span style='color: #64748b;'>Confirm or change the file name and working directory below:</span>"
        )
        layout.addWidget(info_lbl)

        grp = QtWidgets.QGroupBox("Target File & Directory")
        form = QtWidgets.QFormLayout(grp)
        form.setSpacing(10)

        self.txt_filename = QtWidgets.QLineEdit(default_filename)
        form.addRow("File Name:", self.txt_filename)

        dir_row = QtWidgets.QHBoxLayout()
        self.txt_dir = QtWidgets.QLineEdit(default_dir)
        dir_row.addWidget(self.txt_dir, stretch=1)
        btn_browse = QtWidgets.QPushButton("Browse...")
        btn_browse.clicked.connect(self._on_browse_dir)
        dir_row.addWidget(btn_browse)
        form.addRow("Folder Tree:", dir_row)

        self.lbl_full_path = QtWidgets.QLabel("")
        self.lbl_full_path.setStyleSheet("color: #0284c7; font-family: monospace; font-size: 11px;")
        self.lbl_full_path.setWordWrap(True)
        form.addRow("Full Path:", self.lbl_full_path)

        layout.addWidget(grp)

        self.txt_filename.textChanged.connect(self._update_full_path)
        self.txt_dir.textChanged.connect(self._update_full_path)
        self._update_full_path()

        # Buttons
        btn_box = QtWidgets.QHBoxLayout()
        btn_box.addStretch()

        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(btn_cancel)

        self.btn_launch = QtWidgets.QPushButton("▶ Launch Calculation")
        self.btn_launch.setStyleSheet(
            "background-color: #059669; color: white; font-weight: bold; padding: 6px 16px;"
        )
        self.btn_launch.clicked.connect(self._on_confirm_launch)
        btn_box.addWidget(self.btn_launch)

        layout.addLayout(btn_box)

    def _update_full_path(self):
        full = os.path.join(self.txt_dir.text().strip(), self.txt_filename.text().strip())
        self.lbl_full_path.setText(full)

    def _on_browse_dir(self):
        cur = self.txt_dir.text().strip()
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Working Folder", cur or os.getcwd()
        )
        if chosen:
            self.txt_dir.setText(chosen)

    def _on_confirm_launch(self):
        dest_dir = self.txt_dir.text().strip()
        fname = self.txt_filename.text().strip()
        if not fname:
            QtWidgets.QMessageBox.warning(self, "Missing Name", "Please provide a valid file name.")
            return
        if not dest_dir:
            dest_dir = os.getcwd()

        os.makedirs(dest_dir, exist_ok=True)
        full_path = os.path.join(dest_dir, fname)

        try:
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(self.content)
            self.saved_path = full_path
            self.accept()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Write Error", f"Could not write input file:\n{e}")

    def get_saved_path(self) -> Optional[str]:
        return getattr(self, "saved_path", None)


class QMCalculationDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: QtWidgets.QWidget,
        symbols: List[str],
        coords: np.ndarray,
        zatoms: Optional[List[ZAtom]] = None,
        variables: Optional[Dict[str, float]] = None,
        frozen_atoms: Optional[List[int]] = None,
        selected_atoms: Optional[List[int]] = None,
        auto_enable_scan: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle("Quantum Chemistry Calculation Setup")
        from .theme import fit_dialog_to_screen

        fit_dialog_to_screen(self, 860, 900, full_height=True)

        self.symbols = symbols
        self.coords = coords
        self.zatoms = zatoms or []
        self.variables = variables or {}
        self.frozen_atoms = frozen_atoms or []
        self.selected_atoms = [i for i in (selected_atoms or []) if 0 <= i < len(symbols)]
        self.auto_enable_scan = bool(auto_enable_scan)

        from .calc_runner.orca_runner import OrcaRunner
        from .chemistry_checker import (
            detect_cpu_cores,
            detect_system_ram_gb,
            predict_default_multiplicity,
            recommended_qm_ram_gb,
        )

        init_symbols = [getattr(a, "symbol", "C") for a in self.zatoms] if self.zatoms else []
        n_cpus = detect_cpu_cores()
        has_orca_mpi, _ = OrcaRunner.check_mpi_health()
        self._detected_cpus = n_cpus
        self._detected_ram_gb = detect_system_ram_gb()
        self._recommended_ram_gb = recommended_qm_ram_gb(self._detected_ram_gb)
        self._default_orca_procs = 1

        self._init_ui()
        # Initialize default preview and labels for the first selected QM code
        first_code = self.combo_qm_code.currentText()
        first_gen = QM_GENERATORS.get(first_code)
        if first_gen:
            self.lbl_ext.setText(first_gen.file_extension)
            self.chk_zmatrix.setEnabled(first_gen.supports_zmatrix)
            if not first_gen.supports_zmatrix:
                self.chk_zmatrix.setChecked(False)
            if "orca" in first_code.lower():
                self.spin_procs.setValue(self._default_orca_procs)
                if self.combo_dispersion.currentText() == "D4":
                    self.combo_dispersion.setCurrentText("D3BJ")
        if init_symbols:
            self.spin_mult.setValue(
                predict_default_multiplicity(init_symbols, self.spin_charge.value())
            )
        self._restore_last_calc_settings()
        self._update_route_ui()
        if getattr(self, "_loaded_input_text", None) and self.combo_qm_code.currentText() == getattr(self, "_loaded_input_code", None):
            self.text_preview.setPlainText(self._loaded_input_text)
        else:
            self._update_preview()

    def minimumSizeHint(self) -> QtCore.QSize:
        s = super().minimumSizeHint()
        return QtCore.QSize(min(s.width(), 680), min(s.height(), 560))

    def _init_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        # Top banner: QM Code selector
        top_group = QtWidgets.QGroupBox("Target Quantum Chemistry Software")
        top_layout = QtWidgets.QHBoxLayout(top_group)

        top_layout.addWidget(QtWidgets.QLabel("<b>QM Package:</b>"))
        self.combo_qm_code = QtWidgets.QComboBox()
        for name in QM_GENERATORS.keys():
            self.combo_qm_code.addItem(name)
        self.combo_qm_code.currentTextChanged.connect(self._on_qm_code_changed)
        top_layout.addWidget(self.combo_qm_code, stretch=2)

        self.lbl_ext = QtWidgets.QLabel(".gjf")
        self.lbl_ext.setStyleSheet("font-weight: bold; color: #0284c7;")
        top_layout.addWidget(QtWidgets.QLabel("Format:"))
        top_layout.addWidget(self.lbl_ext)

        self.btn_format_info = QtWidgets.QToolButton()
        self.btn_format_info.setText("ℹ️")
        self.btn_format_info.setToolTip(
            "View detailed format documentation & syntax for this QM package"
        )
        self.btn_format_info.setStyleSheet(
            "font-weight: bold; font-size: 13px; color: #0284c7; border: none; padding: 2px 6px;"
        )
        self.btn_format_info.clicked.connect(self._on_show_format_info)
        top_layout.addWidget(self.btn_format_info)
        layout.addWidget(top_group)

        # Tabbed settings: Job/Method, System/Solvent, Hardware
        tabs = QtWidgets.QTabWidget()

        # Tab 1: Method & Job Type
        tab1 = QtWidgets.QWidget()
        t1_layout = QtWidgets.QFormLayout(tab1)
        t1_layout.setContentsMargins(10, 10, 10, 10)
        t1_layout.setSpacing(8)

        self.combo_job_type = QtWidgets.QComboBox()
        self.combo_job_type.addItems(
            [
                "Single Point Energy (SP)",
                "Optimization (Opt)",
                "Frequencies (Freq)",
                "Opt + Freq",
                "Transition State (TS)",
            ]
        )
        self.combo_job_type.setCurrentText("Opt + Freq")
        self.combo_job_type.currentTextChanged.connect(self._update_preview)
        t1_layout.addRow("Job Type:", self.combo_job_type)

        self.combo_method = QtWidgets.QComboBox()
        self.combo_method.setEditable(True)
        self.combo_method.addItems(COMMON_METHODS)
        self.combo_method.setCurrentText("B3LYP")
        self.combo_method.currentTextChanged.connect(self._update_preview)
        t1_layout.addRow("Method / Functional:", self.combo_method)

        basis_row = QtWidgets.QHBoxLayout()
        basis_row.setContentsMargins(0, 0, 0, 0)
        basis_row.setSpacing(6)
        self.combo_basis = QtWidgets.QComboBox()
        self.combo_basis.setEditable(True)
        self.combo_basis.addItems(COMMON_BASIS_SETS)
        self.combo_basis.setCurrentText("def2-SVP")
        self.combo_basis.currentTextChanged.connect(self._update_preview)
        basis_row.addWidget(self.combo_basis, 1)

        self.btn_browse_basis = QtWidgets.QPushButton("🔍 Browse BSE...")
        self.btn_browse_basis.setToolTip(
            "Open Smart Basis Set Selector (Basis Set Exchange + STO/Pople/def2/Dunning catalog)"
        )
        self.btn_browse_basis.clicked.connect(self._on_browse_basis)
        basis_row.addWidget(self.btn_browse_basis)
        t1_layout.addRow("Basis Set:", basis_row)

        self.combo_dispersion = QtWidgets.QComboBox()
        self.combo_dispersion.addItems(["None", "D3Zero", "D3BJ", "D4"])
        self.combo_dispersion.setCurrentText("None")
        self.combo_dispersion.currentTextChanged.connect(self._update_preview)
        t1_layout.addRow("Empirical Dispersion:", self.combo_dispersion)

        # Relaxed PES Scan Group (GaussView style: auto-populated from 2/3/4 selected atoms)
        self.grp_pes_scan = QtWidgets.QGroupBox(
            "Relaxed Potential Energy Surface (PES) Scan (2/3/4 Atoms)"
        )
        scan_vbox = QtWidgets.QVBoxLayout(self.grp_pes_scan)
        scan_vbox.setSpacing(6)

        scan_atoms_row = QtWidgets.QHBoxLayout()
        self.chk_pes_scan = QtWidgets.QCheckBox("Enable")
        self.chk_pes_scan.setChecked(
            self.auto_enable_scan and len(self.selected_atoms) in (2, 3, 4)
        )
        self.chk_pes_scan.toggled.connect(self._on_scan_toggled)
        scan_atoms_row.addWidget(self.chk_pes_scan)
        scan_atoms_row.addWidget(QtWidgets.QLabel("Atoms (1-based):"))
        self.txt_scan_atoms = QtWidgets.QLineEdit()
        self.txt_scan_atoms.setPlaceholderText("e.g. 1 2 (bond), 1 2 3 (angle), 1 2 3 4 (dihedral)")
        if len(self.selected_atoms) in (2, 3, 4):
            self.txt_scan_atoms.setText(" ".join(str(i + 1) for i in self.selected_atoms))
        self.txt_scan_atoms.textChanged.connect(self._on_scan_atoms_edited)
        scan_atoms_row.addWidget(self.txt_scan_atoms, stretch=1)
        self.lbl_scan_coord = QtWidgets.QLabel("Select 2, 3, or 4 atoms")
        self.lbl_scan_coord.setStyleSheet("color: #0284c7; font-weight: bold;")
        scan_atoms_row.addWidget(self.lbl_scan_coord)
        scan_vbox.addLayout(scan_atoms_row)

        scan_row = QtWidgets.QHBoxLayout()
        scan_row.setSpacing(6)

        scan_row.addWidget(QtWidgets.QLabel("From:"))
        self.spin_scan_start = QtWidgets.QDoubleSpinBox()
        self.spin_scan_start.setRange(-360.0, 360.0)
        self.spin_scan_start.setDecimals(2)
        self.spin_scan_start.valueChanged.connect(self._update_preview)
        scan_row.addWidget(self.spin_scan_start)

        scan_row.addWidget(QtWidgets.QLabel("To:"))
        self.spin_scan_end = QtWidgets.QDoubleSpinBox()
        self.spin_scan_end.setRange(-360.0, 360.0)
        self.spin_scan_end.setDecimals(2)
        self.spin_scan_end.valueChanged.connect(self._update_preview)
        scan_row.addWidget(self.spin_scan_end)

        scan_row.addWidget(QtWidgets.QLabel("Steps:"))
        self.spin_scan_steps = QtWidgets.QSpinBox()
        self.spin_scan_steps.setRange(2, 180)
        self.spin_scan_steps.setValue(12)
        self.spin_scan_steps.valueChanged.connect(self._update_preview)
        scan_row.addWidget(self.spin_scan_steps)

        scan_vbox.addLayout(scan_row)
        self._populate_scan_defaults_from_selection()
        t1_layout.addRow(self.grp_pes_scan)

        tab1_scroll = QtWidgets.QScrollArea()
        tab1_scroll.setWidgetResizable(True)
        tab1_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        tab1_scroll.setWidget(tab1)
        tabs.addTab(tab1_scroll, "Job & Method")

        # Tab 2: System & Solvation
        tab2 = QtWidgets.QWidget()
        t2_layout = QtWidgets.QFormLayout(tab2)
        t2_layout.setContentsMargins(10, 10, 10, 10)
        t2_layout.setSpacing(8)

        row_cm = QtWidgets.QHBoxLayout()
        self.spin_charge = QtWidgets.QSpinBox()
        self.spin_charge.setRange(-10, 10)
        self.spin_charge.setValue(0)
        self.spin_charge.valueChanged.connect(self._on_charge_changed)
        row_cm.addWidget(QtWidgets.QLabel("Charge:"))
        row_cm.addWidget(self.spin_charge)

        self.spin_mult = QtWidgets.QSpinBox()
        self.spin_mult.setRange(1, 10)
        self.spin_mult.setSingleStep(2)
        self.spin_mult.setValue(1)
        self.spin_mult.valueChanged.connect(self._update_preview)
        row_cm.addWidget(QtWidgets.QLabel("Multiplicity (2S+1):"))
        row_cm.addWidget(self.spin_mult)
        t2_layout.addRow("State:", row_cm)

        self.combo_solvent = QtWidgets.QComboBox()
        self.combo_solvent.addItems(COMMON_SOLVENTS)
        self.combo_solvent.currentTextChanged.connect(self._update_preview)
        t2_layout.addRow("Solvent (Implicit):", self.combo_solvent)

        self.chk_zmatrix = QtWidgets.QCheckBox("Use Z-Matrix Internal Coordinates (if supported)")
        self.chk_zmatrix.setChecked(bool(self.zatoms))
        self.chk_zmatrix.toggled.connect(self._update_preview)
        t2_layout.addRow("Geometry Representation:", self.chk_zmatrix)

        self.chk_molden_out = QtWidgets.QCheckBox(
            "Auto-Generate Molden File (.molden / .molden.input)"
        )
        self.chk_molden_out.setChecked(True)
        self.chk_molden_out.setToolTip(
            "Automatically run orca_2mkl (for ORCA) or companion converter upon job completion to generate Molden files for orbital and property analysis"
        )
        t2_layout.addRow("Wavefunction Analysis:", self.chk_molden_out)

        # ORCA-specific properties & output options (ported from Quick ORCA Studio)
        self.grp_orca_extras = QtWidgets.QGroupBox("ORCA Properties & Output")
        orca_grid_layout = QtWidgets.QGridLayout(self.grp_orca_extras)
        orca_grid_layout.setSpacing(6)

        orca_grid_layout.addWidget(QtWidgets.QLabel("DFT Grid:"), 0, 0)
        self.combo_orca_grid = QtWidgets.QComboBox()
        self.combo_orca_grid.addItem("DefGrid2 (Standard Default)", "DefGrid2")
        self.combo_orca_grid.addItem("DefGrid3 (Tight Grid for Freq/Opt)", "DefGrid3")
        self.combo_orca_grid.currentIndexChanged.connect(self._update_preview)
        orca_grid_layout.addWidget(self.combo_orca_grid, 0, 1)

        self.chk_orca_nmr = QtWidgets.QCheckBox("🧲 NMR Shielding (! NMR)")
        self.chk_orca_nmr.toggled.connect(self._update_preview)
        orca_grid_layout.addWidget(self.chk_orca_nmr, 1, 0)

        self.chk_orca_polar = QtWidgets.QCheckBox("⚡ Polarizability (! Polar)")
        self.chk_orca_polar.toggled.connect(self._update_preview)
        orca_grid_layout.addWidget(self.chk_orca_polar, 1, 1)

        self.chk_orca_mo_cubes = QtWidgets.QCheckBox("🌐 Export HOMO/LUMO Cubes")
        self.chk_orca_mo_cubes.setToolTip("Appends %plots Format Cube for frontier orbitals")
        self.chk_orca_mo_cubes.toggled.connect(self._update_preview)
        orca_grid_layout.addWidget(self.chk_orca_mo_cubes, 2, 0)

        self.chk_orca_esp = QtWidgets.QCheckBox("⚡ Electrostatic Potential (ESP)")
        self.chk_orca_esp.setToolTip("Adds CHELPG ESP charges and electron density cube output")
        self.chk_orca_esp.toggled.connect(self._update_preview)
        orca_grid_layout.addWidget(self.chk_orca_esp, 2, 1)

        self.chk_orca_print_mos = QtWidgets.QCheckBox("⚛️ Print MOs & AO Composition")
        self.chk_orca_print_mos.setChecked(True)
        self.chk_orca_print_mos.toggled.connect(self._update_preview)
        orca_grid_layout.addWidget(self.chk_orca_print_mos, 3, 0, 1, 2)

        t2_layout.addRow(self.grp_orca_extras)

        self.txt_title = QtWidgets.QLineEdit("AgyMol generated calculation")
        self.txt_title.textChanged.connect(self._update_preview)
        t2_layout.addRow("Title / Comment:", self.txt_title)

        tabs.addTab(tab2, "Charge & Solvation")

        for cb in (
            self.combo_qm_code,
            self.combo_job_type,
            self.combo_method,
            self.combo_basis,
            self.combo_dispersion,
            self.combo_solvent,
        ):
            cb.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            cb.setMinimumContentsLength(18)
            cb.setMinimumHeight(30)
            cb.view().setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
            cb.view().setMinimumWidth(max(320, cb.sizeHint().width() + 28))

        # Tab 3: Hardware & Extra Options
        tab3 = QtWidgets.QWidget()
        t3_layout = QtWidgets.QFormLayout(tab3)
        t3_layout.setContentsMargins(10, 10, 10, 10)
        t3_layout.setSpacing(8)

        n_cpus = getattr(self, "_detected_cpus", max(1, os.cpu_count() or 1))
        proc_row = QtWidgets.QHBoxLayout()
        self.spin_procs = QtWidgets.QSpinBox()
        self.spin_procs.setRange(1, max(128, n_cpus))
        self.spin_procs.setValue(1)
        self.spin_procs.valueChanged.connect(self._update_preview)
        proc_row.addWidget(self.spin_procs)
        btn_all_procs = QtWidgets.QPushButton(f"Use All ({n_cpus} detected)")
        btn_all_procs.clicked.connect(lambda: self.spin_procs.setValue(n_cpus))
        proc_row.addWidget(btn_all_procs)
        proc_row.addStretch()
        t3_layout.addRow("Processors / Threads:", proc_row)

        self.spin_mem = QtWidgets.QSpinBox()
        self.spin_mem.setRange(1, max(1, getattr(self, "_detected_ram_gb", 1024)))
        self.spin_mem.setValue(getattr(self, "_recommended_ram_gb", 4))
        self.spin_mem.setSuffix(" GB")
        self.spin_mem.valueChanged.connect(self._update_preview)
        t3_layout.addRow("RAM Memory:", self.spin_mem)

        self.txt_extra = QtWidgets.QLineEdit("")
        self.txt_extra.setPlaceholderText("e.g. Scf(MaxCycle=200,Tight) or TightSCF")
        self.txt_extra.textChanged.connect(self._update_preview)
        t3_layout.addRow("Extra Keywords:", self.txt_extra)

        tabs.addTab(tab3, "Resources & Advanced")

        # Tab 4: Executable Path & Custom Launch Route
        tab4 = QtWidgets.QWidget()
        t4_layout = QtWidgets.QVBoxLayout(tab4)
        t4_layout.setContentsMargins(10, 10, 10, 10)
        t4_layout.setSpacing(10)

        self.lbl_exec_status = QtWidgets.QLabel("")
        self.lbl_exec_status.setWordWrap(True)
        self.lbl_exec_status.setStyleSheet("padding: 8px; border-radius: 4px; font-size: 11px;")
        t4_layout.addWidget(self.lbl_exec_status)

        form_exec = QtWidgets.QFormLayout()
        form_exec.setSpacing(8)

        row_route = QtWidgets.QHBoxLayout()
        self.txt_custom_route = QtWidgets.QLineEdit()
        self.txt_custom_route.setPlaceholderText(
            "Default detected path or custom command (e.g. /opt/orca/orca or mpirun -np 4 /opt/orca/orca)"
        )
        self.txt_custom_route.textChanged.connect(self._on_custom_route_changed)
        row_route.addWidget(self.txt_custom_route, stretch=1)

        btn_browse_bin = QtWidgets.QPushButton("Browse Executable...")
        btn_browse_bin.clicked.connect(self._on_browse_executable)
        row_route.addWidget(btn_browse_bin)

        btn_search_bin = QtWidgets.QPushButton("🔍 Search System")
        btn_search_bin.setToolTip(
            "Search home directory, /opt, /usr/local, and system folders for this executable"
        )
        btn_search_bin.clicked.connect(self._on_search_executable)
        row_route.addWidget(btn_search_bin)
        form_exec.addRow("Executable / Command Route:", row_route)

        t4_layout.addLayout(form_exec)

        lbl_route_hint = QtWidgets.QLabel(
            "<span style='color: #64748b; font-size: 11px;'>"
            "• Leave blank to use the automatically discovered system/local binary.<br>"
            "• You can provide a custom binary path or special launch wrapper (e.g., specific MPI path or wrapper script).<br>"
            "• The configured route is automatically tested and remembered for subsequent calculations."
            "</span>"
        )
        lbl_route_hint.setWordWrap(True)
        t4_layout.addWidget(lbl_route_hint)
        t4_layout.addStretch()

        tabs.addTab(tab4, "Executable & Route")

        layout.addWidget(tabs)

        # Preview Section
        grp_preview = QtWidgets.QGroupBox("Generated Input File Preview")
        prev_layout = QtWidgets.QVBoxLayout(grp_preview)

        self.text_preview = QtWidgets.QPlainTextEdit()
        self.text_preview.setFont(QtGui.QFont("Monospace", 10))
        self.text_preview.setReadOnly(False)  # User can make manual last-second edits
        prev_layout.addWidget(self.text_preview)
        layout.addWidget(grp_preview, stretch=1)

        # Buttons (2 balanced rows so dialog fits <= 820px width and all buttons stay >= 28px tall)
        btn_rows = QtWidgets.QVBoxLayout()
        btn_rows.setSpacing(6)

        btn_row1 = QtWidgets.QHBoxLayout()
        btn_row1.setSpacing(6)
        btn_copy = QtWidgets.QPushButton("📋 Copy to Clipboard")
        btn_copy.setMinimumHeight(28)
        btn_copy.clicked.connect(self._on_copy_clipboard)
        btn_row1.addWidget(btn_copy)

        self.btn_load_input = QtWidgets.QPushButton("📂 Load Input...")
        self.btn_load_input.setMinimumHeight(28)
        self.btn_load_input.setToolTip(
            "Load an existing QM input file into the Generated Input File Preview to edit or run"
        )
        self.btn_load_input.clicked.connect(self._on_load_input_file)
        btn_row1.addWidget(self.btn_load_input)

        btn_save = QtWidgets.QPushButton("💾 Save Input File...")
        btn_save.setMinimumHeight(28)
        btn_save.setStyleSheet(
            "background-color: #2563eb; color: white; font-weight: bold; padding: 4px 10px;"
        )
        btn_save.clicked.connect(self._on_save_file)
        btn_row1.addWidget(btn_save)

        self.btn_open_agemacs = QtWidgets.QPushButton("🚀 Open in Agemacs")
        self.btn_open_agemacs.setMinimumHeight(28)
        self.btn_open_agemacs.setStyleSheet(
            "background-color: #0d9488; color: white; font-weight: bold; padding: 4px 10px;"
        )
        self.btn_open_agemacs.setToolTip("Send this generated QM input file directly to Agemacs")
        self.btn_open_agemacs.clicked.connect(self._on_open_in_agemacs)
        btn_row1.addWidget(self.btn_open_agemacs)

        btn_run = QtWidgets.QPushButton("▶ Run Calculation...")
        btn_run.setMinimumHeight(28)
        btn_run.setStyleSheet(
            "background-color: #059669; color: white; font-weight: bold; padding: 4px 10px;"
        )
        btn_run.setToolTip("Run this calculation and monitor output live")
        btn_run.clicked.connect(self._on_run_calculation)
        btn_row1.addWidget(btn_run)

        mw = self.parent()
        if mw is not None and hasattr(mw, "_on_quick_run_orca"):
            btn_quick_orca = QtWidgets.QPushButton("🚀 Run ORCA")
            btn_quick_orca.setMinimumHeight(28)
            btn_quick_orca.setStyleSheet("color: #2563eb; font-weight: bold; padding: 4px 8px;")
            btn_quick_orca.setToolTip(
                "Open Quick ORCA calculation studio (Methods, Basis sets, ESP, Opt, Freq)"
            )
            btn_quick_orca.clicked.connect(mw._on_quick_run_orca)
            btn_row1.addWidget(btn_quick_orca)
        if mw is not None and hasattr(mw, "_on_open_brorsen_dialog"):
            btn_brorsen = QtWidgets.QPushButton("🧪 BRORSEN")
            btn_brorsen.setMinimumHeight(28)
            btn_brorsen.setStyleSheet("font-weight: bold; padding: 4px 8px;")
            btn_brorsen.setToolTip("Open BRORSEN input builder (Positrons, NEO, CCSD(T))")
            btn_brorsen.clicked.connect(mw._on_open_brorsen_dialog)
            btn_row1.addWidget(btn_brorsen)

        btn_row1.addStretch()

        btn_close = QtWidgets.QPushButton("Close")
        btn_close.setMinimumHeight(28)
        btn_close.clicked.connect(self.accept)
        btn_row1.addWidget(btn_close)
        btn_rows.addLayout(btn_row1)

        btn_row2 = QtWidgets.QHBoxLayout()
        btn_row2.setSpacing(6)
        btn_cluster = QtWidgets.QPushButton("🖥️ Cluster / HPC Script...")
        btn_cluster.setMinimumHeight(28)
        btn_cluster.setStyleSheet(
            "background-color: #4338ca; color: white; font-weight: bold; padding: 4px 10px;"
        )
        btn_cluster.setToolTip(
            "Generate production-grade HPC batch script (SLURM / PBS / LSF / SGE) for cluster execution"
        )
        btn_cluster.clicked.connect(self._on_generate_cluster_script)
        btn_row2.addWidget(btn_cluster)

        btn_pipeline = QtWidgets.QPushButton("⚡ Workflow Pipeline...")
        btn_pipeline.setMinimumHeight(28)
        btn_pipeline.setStyleSheet(
            "background-color: #0284c7; color: white; font-weight: bold; padding: 4px 10px;"
        )
        btn_pipeline.setToolTip(
            "Launch chained multi-stage QM recipe (e.g., Opt → Freq True Minimum, TS → IRC, Opt → TD-DFT)"
        )
        btn_pipeline.clicked.connect(self._on_launch_workflow_pipeline)
        btn_row2.addWidget(btn_pipeline)

        # Multi-Package Pipeline Stage Chaining (Option A)
        self.btn_chain_stage = QtWidgets.QPushButton("🔗 + Chain Stage (newBRORSEN)...")
        self.btn_chain_stage.setMinimumHeight(28)
        self.btn_chain_stage.setStyleSheet(
            "background-color: #0d9488; color: white; font-weight: bold; padding: 4px 10px;"
        )
        self.btn_chain_stage.setToolTip(
            "Multi-Package Calculation Pipeline: Save this calculation (Stage 1) and immediately\n"
            "chain into a Stage 2 newBRORSEN NEO / Positron calculation on the resulting geometry!"
        )
        self.btn_chain_stage.clicked.connect(self._on_chain_brorsen_stage)
        btn_row2.addWidget(self.btn_chain_stage)
        btn_row2.addStretch()
        btn_rows.addLayout(btn_row2)

        layout.addLayout(btn_rows)

    def _on_generate_cluster_script(self):
        """Open HPC cluster batch submission script dialog for current calculation."""
        from .dialog_cluster_script import ClusterScriptDialog

        qm_name = self.combo_qm_code.currentText()
        gen_cls = QM_GENERATORS.get(qm_name, GaussianGenerator)
        ext = gen_cls.file_extension
        def_filename = f"calculation{ext}"

        dlg = ClusterScriptDialog(
            self,
            input_filename=def_filename,
            qm_code=qm_name,
            default_nprocs=self.spin_procs.value(),
            default_mem_gb=self.spin_mem.value() if hasattr(self, "spin_mem") else 16,
        )
        dlg.exec()

    def _on_show_format_info(self):
        """Displays informative explanation for the selected QM package file format."""
        qm_name = self.combo_qm_code.currentText()
        gen_cls = QM_GENERATORS.get(qm_name)
        ext = gen_cls.file_extension if gen_cls else ".inp"
        supports_zmat = gen_cls.supports_zmatrix if gen_cls else False

        info_dict = {
            "ORCA": (
                "<b>ORCA 5.x / 6.x Input File (<code>.inp</code>)</b><br>"
                "<ul>"
                "  <li><b>Route Line:</b> Starts with exclamation mark <code>!</code> specifying method, basis set, and job flags (e.g. <code>! B3LYP def2-TZVP Opt Freq</code>).</li>"
                "  <li><b>Parallelization:</b> Configured via <code>%pal nprocs N end</code>.</li>"
                "  <li><b>Memory:</b> Configured via <code>%maxcore M</code> (memory in MB per core).</li>"
                "  <li><b>Coordinates:</b> Stored in <code>* xyz charge mult</code> or <code>* gzmat</code> blocks terminated by <code>*</code>.</li>"
                "</ul>"
            ),
            "PySCF": (
                "<b>PySCF Python Driver Script (<code>.py</code>)</b><br>"
                "<ul>"
                "  <li><b>Self-contained Python script:</b> Uses <code>pyscf.gto.Mole</code> and <code>pyscf.scf / dft / cc</code>.</li>"
                "  <li><b>Geometry:</b> Embedded directly as Python multiline string (Cartesian Ångströms).</li>"
                "  <li><b>Execution:</b> Can be run directly via <code>python script.py</code> without compilation.</li>"
                "</ul>"
            ),
            "Gaussian": (
                "<b>Gaussian 09 / 16 Input File (<code>.gjf / .com</code>)</b><br>"
                "<ul>"
                "  <li><b>Link 0 Commands:</b> <code>%chk=...</code>, <code>%nprocshared=...</code>, <code>%mem=...</code>.</li>"
                "  <li><b>Route Section:</b> Begins with <code>#p</code> specifying model chemistry (e.g. <code>#p B3LYP/6-31G(d) Opt Freq</code>).</li>"
                "  <li><b>Title & Charge:</b> Blank line separator, title card, blank line, charge and multiplicity, followed by coordinates and a mandatory trailing blank line.</li>"
                "  <li>Supports both Cartesian and full symbolic Z-matrices.</li>"
                "</ul>"
            ),
            "openLOWDIN": (
                "<b>openLOWDIN APMO Input File (<code>.dat / .inp</code>)</b><br>"
                "<ul>"
                "  <li><b>APMO Methodology:</b> Any Particle Molecular Orbital calculation package for nuclear quantum effects and positronic chemistry.</li>"
                "  <li><b>Structure:</b> Distinct electronic and nuclear coordinate blocks with custom basis assignments per quantum particle.</li>"
                "</ul>"
            ),
            "xTB": (
                "<b>xTB Semiempirical Input (<code>.coord / .inp</code>)</b><br>"
                "<ul>"
                "  <li><b>Engine:</b> Grimme's extended Tight-Binding quantum chemistry engine (GFN0-xTB, GFN1-xTB, GFN2-xTB).</li>"
                "  <li><b>Format:</b> Ultra-fast semiempirical screening, geometry optimizations, and Hessian frequency evaluations.</li>"
                "</ul>"
            ),
            "Q-Chem": (
                "<b>Q-Chem Input Deck (<code>.in</code>)</b><br>"
                "<ul>"
                "  <li><b>Structure:</b> Structured <code>$rem ... $end</code> directive block specifying <code>jobtype</code>, <code>method</code>, and <code>basis</code>.</li>"
                "  <li><b>Coordinates:</b> Contained within <code>$molecule ... $end</code> block with charge and multiplicity on the first line.</li>"
                "</ul>"
            ),
        }

        # Match key in info_dict
        matched_info = None
        for k, v in info_dict.items():
            if k.lower() in qm_name.lower():
                matched_info = v
                break

        if not matched_info:
            matched_info = (
                f"<b>{qm_name} Input Format (<code>{ext}</code>)</b><br>"
                "<p>Standard input deck for quantum chemistry calculation.</p>"
            )

        zmat_note = (
            "<p>✅ <b>Z-Matrix Supported:</b> You can toggle between Cartesian and Internal Z-Matrix formats.</p>"
            if supports_zmat
            else "<p style='color: #64748b;'>ℹ️ <b>Cartesian Only:</b> This package natively uses Cartesian coordinates.</p>"
        )

        QtWidgets.QMessageBox.information(
            self, f"Format Options — {qm_name}", f"{matched_info}<hr>{zmat_note}"
        )

    def _on_qm_code_changed(self, name: str):
        gen_cls = QM_GENERATORS.get(name)
        if gen_cls:
            self.lbl_ext.setText(gen_cls.file_extension)
            self.chk_zmatrix.setEnabled(gen_cls.supports_zmatrix)
            if not gen_cls.supports_zmatrix:
                self.chk_zmatrix.setChecked(False)

            # Update method dropdown if specific list defined
            cur_meth = self.combo_method.currentText()
            supp_meth = getattr(gen_cls, "supported_methods", None)
            if supp_meth:
                self.combo_method.blockSignals(True)
                self.combo_method.clear()
                self.combo_method.addItems(supp_meth)
                idx_m = self.combo_method.findText(cur_meth)
                if idx_m >= 0:
                    self.combo_method.setCurrentIndex(idx_m)
                elif "gaussian" in name.lower() and cur_meth == "wB97X-D":
                    idx_w = self.combo_method.findText("wB97XD")
                    if idx_w >= 0:
                        self.combo_method.setCurrentIndex(idx_w)
                self.combo_method.blockSignals(False)

            # Update basis set dropdown if specific list defined
            cur_bas = self.combo_basis.currentText()
            supp_bas = getattr(gen_cls, "supported_basis_sets", None)
            if supp_bas:
                self.combo_basis.blockSignals(True)
                self.combo_basis.clear()
                self.combo_basis.addItems(supp_bas)
                idx_b = self.combo_basis.findText(cur_bas)
                if idx_b >= 0:
                    self.combo_basis.setCurrentIndex(idx_b)
                elif "gaussian" in name.lower() and cur_bas == "def2-SVP":
                    idx_svp = self.combo_basis.findText("def2SVP")
                    if idx_svp >= 0:
                        self.combo_basis.setCurrentIndex(idx_svp)
                self.combo_basis.blockSignals(False)

        if "orca" in name.lower():
            self.spin_procs.setValue(getattr(self, "_default_orca_procs", 1))
            if self.combo_dispersion.currentText() == "D4":
                self.combo_dispersion.setCurrentText("D3BJ")
        elif "gaussian" in name.lower():
            if hasattr(self, "spin_mem") and self.spin_mem.value() < 2:
                self.spin_mem.setValue(2)
        self._update_route_ui()
        if getattr(self, "_loaded_input_text", None) and self.combo_qm_code.currentText() == getattr(self, "_loaded_input_code", None):
            self.text_preview.setPlainText(self._loaded_input_text)
        else:
            self._update_preview()

    def _on_browse_basis(self):
        from .brorsen_builder.dialog_basis import SmartBasisDialog
        from .qm_input_generator import GaussianGenerator

        dlg = SmartBasisDialog(
            self, elements=list(self.symbols), current_basis=self.combo_basis.currentText()
        )
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted and dlg.selected_basis_name:
            chosen = dlg.selected_basis_name.strip()
            if "gaussian" in self.combo_qm_code.currentText().lower():
                chosen = GaussianGenerator._normalize_gaussian_basis(chosen)
            idx = self.combo_basis.findText(chosen)
            if idx >= 0:
                self.combo_basis.setCurrentIndex(idx)
            else:
                self.combo_basis.setEditText(chosen)
            self._update_preview()

    def _update_route_ui(self):
        qm_name = self.combo_qm_code.currentText()
        from .qm_detect import detect_qm_executable, get_qm_route

        stored = get_qm_route(qm_name)
        self.txt_custom_route.blockSignals(True)
        self.txt_custom_route.setText(stored)
        self.txt_custom_route.blockSignals(False)

        info = detect_qm_executable(qm_name, custom_route=stored)
        self._apply_info_badge(info)

    def _on_custom_route_changed(self, text: str):
        qm_name = self.combo_qm_code.currentText()
        from .qm_detect import detect_qm_executable, save_qm_route

        save_qm_route(qm_name, text)
        info = detect_qm_executable(qm_name, custom_route=text)
        self._apply_info_badge(info)

    def _apply_info_badge(self, info):
        if info.found:
            self.lbl_exec_status.setText(info.message)
            self.lbl_exec_status.setStyleSheet(
                "background-color: #064e3b; color: #6ee7b7; border: 1px solid #059669; padding: 8px; border-radius: 4px; font-weight: bold;"
            )
        else:
            self.lbl_exec_status.setText(info.message)
            self.lbl_exec_status.setStyleSheet(
                "background-color: #450a0a; color: #fca5a5; border: 1px solid #dc2626; padding: 8px; border-radius: 4px;"
            )

    def apply_qc_doctor_remedy(self, remedy_keywords: Dict[str, str], title: str = ""):
        """Apply recommended keywords and settings from QC Doctor failure diagnostics."""
        if not remedy_keywords:
            return

        extra_items = []
        curr_extra = self.txt_extra.text().strip()
        if curr_extra:
            extra_items.append(curr_extra)

        for k, v in remedy_keywords.items():
            if k in ("extra", "scf", "opt", "solver", "lindep"):
                if v not in extra_items:
                    extra_items.append(v)
            elif k == "mem" and "GB" in v:
                m_num = "".join(ch for ch in v if ch.isdigit())
                if m_num:
                    self.spin_mem.setValue(int(m_num))

        self.txt_extra.setText(" ".join(extra_items))
        self._update_preview()
        QtWidgets.QToolTip.showText(
            self.mapToGlobal(QtCore.QPoint(50, 50)),
            f"Applied QC Doctor recovery parameters for: {title}",
            self,
        )

    def _on_browse_executable(self):
        qm_name = self.combo_qm_code.currentText()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Select Executable for {qm_name}", "", "Executable Files (*);;All Files (*)"
        )
        if path:
            self.txt_custom_route.setText(path)

    def _on_search_executable(self):
        qm_name = self.combo_qm_code.currentText()
        from .qm_detect import search_qm_executable_anywhere

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            matches = search_qm_executable_anywhere(qm_name, timeout_sec=5.0)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        if matches:
            if len(matches) == 1:
                self.txt_custom_route.setText(matches[0])
            else:
                chosen, ok = QtWidgets.QInputDialog.getItem(
                    self,
                    f"{qm_name} Executables Found",
                    "Multiple executables were found. Select one:",
                    matches,
                    0,
                    False,
                )
                if ok and chosen:
                    self.txt_custom_route.setText(chosen)
        else:
            QtWidgets.QMessageBox.information(
                self,
                "Executable Search",
                f"Could not automatically locate {qm_name} in your home directory, /opt, or /usr/local.\n"
                "Please paste the full path (or its folder) or click 'Browse Executable...'.",
            )

    def _populate_scan_defaults_from_selection(self):
        from .zmatrix import calculate_angle, calculate_bond_distance, calculate_dihedral

        sel = self.selected_atoms
        k = len(sel)
        self.spin_scan_start.blockSignals(True)
        self.spin_scan_end.blockSignals(True)
        self.spin_scan_steps.blockSignals(True)
        if k == 2:
            a, b = sel
            d = calculate_bond_distance(self.coords[a], self.coords[b])
            self.lbl_scan_coord.setText(
                f"Bond {self.symbols[a]}{a + 1}-{self.symbols[b]}{b + 1} (Å):"
            )
            self.spin_scan_start.setValue(round(d, 2))
            self.spin_scan_end.setValue(round(d + 1.0, 2))
            self.spin_scan_steps.setValue(11)
        elif k == 3:
            a, b, c = sel
            ang = calculate_angle(self.coords[a], self.coords[b], self.coords[c])
            self.lbl_scan_coord.setText(
                f"Angle {self.symbols[a]}{a + 1}-{self.symbols[b]}{b + 1}-{self.symbols[c]}{c + 1} (°):"
            )
            self.spin_scan_start.setValue(round(ang, 1))
            self.spin_scan_end.setValue(round(min(179.0, ang + 30.0), 1))
            self.spin_scan_steps.setValue(7)
        elif k == 4:
            a, b, c, d_idx = sel
            dih = calculate_dihedral(
                self.coords[a], self.coords[b], self.coords[c], self.coords[d_idx]
            )
            self.lbl_scan_coord.setText(
                f"Dihedral {self.symbols[a]}{a + 1}-{self.symbols[b]}{b + 1}-{self.symbols[c]}{c + 1}-{self.symbols[d_idx]}{d_idx + 1} (°):"
            )
            self.spin_scan_start.setValue(round(dih, 1))
            self.spin_scan_end.setValue(round(dih + 360.0, 1))
            self.spin_scan_steps.setValue(13)
        else:
            self.lbl_scan_coord.setText(
                "Tip: Select 2, 3, or 4 atoms in 3D before opening to scan Bond/Angle/Dihedral"
            )
            self.chk_pes_scan.setChecked(False)
            self.chk_pes_scan.setEnabled(False)
        self.spin_scan_start.blockSignals(False)
        self.spin_scan_end.blockSignals(False)
        self.spin_scan_steps.blockSignals(False)

    def _on_scan_atoms_edited(self, text: str):
        """Parse 1-based atom numbers typed by the user, highlight them in 3D, and update PES scan."""
        import re

        tokens = re.findall(r"\d+", text or "")
        n_atoms = len(self.symbols)
        parsed = []
        for tok in tokens:
            idx = int(tok) - 1
            if 0 <= idx < n_atoms and idx not in parsed:
                parsed.append(idx)
        self.selected_atoms = parsed[:4]
        mw = self.parent()
        viewer = getattr(mw, "viewer", None) if mw is not None else None
        if viewer is not None:
            viewer.multi_selected = list(self.selected_atoms)
            viewer.selected_atom_idx = self.selected_atoms[0] if self.selected_atoms else None
            if hasattr(viewer, "_update_measurement_info"):
                viewer._update_measurement_info()
            viewer.update()
        self._populate_scan_defaults_from_selection()
        if len(self.selected_atoms) in (2, 3, 4) and not self.chk_pes_scan.isChecked():
            self.chk_pes_scan.setChecked(True)
        else:
            self._update_preview()

    def _on_scan_toggled(self, checked: bool):
        if checked and "Opt" not in self.combo_job_type.currentText():
            self.combo_job_type.setCurrentText("Optimization (Opt)")
        self._update_preview()

    def _get_params(self) -> QMCalculationParameters:
        scan_spec = None
        if (
            hasattr(self, "chk_pes_scan")
            and self.chk_pes_scan.isChecked()
            and len(self.selected_atoms) in (2, 3, 4)
        ):
            k = len(self.selected_atoms)
            stype = {2: "B", 3: "A", 4: "D"}[k]
            scan_spec = (
                stype,
                list(self.selected_atoms[:k]),
                float(self.spin_scan_start.value()),
                float(self.spin_scan_end.value()),
                int(self.spin_scan_steps.value()),
            )
        extra_kw = self.txt_extra.text().strip()
        is_orca = "orca" in self.combo_qm_code.currentText().lower()
        if is_orca and hasattr(self, "grp_orca_extras"):
            orca_extra = []
            grid_val = self.combo_orca_grid.currentData()
            if grid_val and grid_val != "DefGrid2" and grid_val not in extra_kw:
                orca_extra.append(grid_val)
            if self.chk_orca_nmr.isChecked() and "NMR" not in extra_kw:
                orca_extra.append("NMR")
            if self.chk_orca_polar.isChecked() and "Polar" not in extra_kw:
                orca_extra.append("Polar")
            if self.chk_orca_esp.isChecked() and "CHELPG" not in extra_kw:
                orca_extra.append("CHELPG")
            if self.chk_orca_print_mos.isChecked() and "PrintMOs" not in extra_kw:
                orca_extra.append("PrintMOs")
            if orca_extra:
                extra_kw = (extra_kw + " " + " ".join(orca_extra)).strip()
        return QMCalculationParameters(
            job_type=self.combo_job_type.currentText(),
            method=self.combo_method.currentText(),
            basis=self.combo_basis.currentText(),
            charge=self.spin_charge.value(),
            multiplicity=self.spin_mult.value(),
            solvent=self.combo_solvent.currentText(),
            n_procs=self.spin_procs.value(),
            memory_gb=self.spin_mem.value(),
            dispersion=self.combo_dispersion.currentText(),
            title=self.txt_title.text().strip() or "AgyMol calculation",
            use_zmatrix=self.chk_zmatrix.isChecked(),
            extra_keywords=extra_kw,
            frozen_atoms=self.frozen_atoms,
            scan_spec=scan_spec,
        )

    def _on_charge_changed(self):
        """Update allowed multiplicity parity and default value when charge changes."""
        from .chemistry_checker import predict_default_multiplicity

        symbols = (
            [getattr(a, "symbol", "C") for a in self.zatoms]
            if getattr(self, "zatoms", None)
            else []
        )
        min_mult = predict_default_multiplicity(symbols, self.spin_charge.value())
        self.spin_mult.blockSignals(True)
        self.spin_mult.setMinimum(min_mult)
        self.spin_mult.setSingleStep(2)
        cur = self.spin_mult.value()
        if (cur - min_mult) % 2 != 0:
            self.spin_mult.setValue(min_mult)
        self.spin_mult.blockSignals(False)
        self._update_preview()

    def _update_preview(self):
        qm_name = self.combo_qm_code.currentText()
        if hasattr(self, "grp_orca_extras"):
            self.grp_orca_extras.setVisible("orca" in qm_name.lower())
        gen_cls = QM_GENERATORS.get(qm_name)
        if not gen_cls:
            return
        generator = gen_cls()
        params = self._get_params()
        try:
            content = generator.generate_input(
                self.symbols, self.coords, params, self.zatoms, self.variables
            )
            comment_prefix = "!" if "gaussian" in qm_name.lower() else "#"
            marker = f"{comment_prefix} agymol-qm-code: {qm_name}\n"
            if not content.lstrip().startswith(marker.strip()):
                content = marker + content
            if "orca" in qm_name.lower() and hasattr(self, "chk_orca_mo_cubes"):
                plot_lines = []
                if self.chk_orca_mo_cubes.isChecked():
                    from .chemistry_checker import ELEMENT_DATA, normalize_symbol

                    n_elec = (
                        sum(
                            int(ELEMENT_DATA.get(normalize_symbol(s), {}).get("atomic_number", 1))
                            for s in self.symbols
                        )
                        - params.charge
                    )
                    homo_idx = max(0, (n_elec // 2) - 1)
                    plot_lines.append(f'  MO("homo.cube", {homo_idx}, 0);')
                    plot_lines.append(f'  MO("lumo.cube", {homo_idx + 1}, 0);')
                if self.chk_orca_esp.isChecked():
                    plot_lines.append('  ElDens("eldens.cube");')
                if plot_lines and "%plots" not in content:
                    plots_block = (
                        "\n%plots\n  dim1 80\n  dim2 80\n  dim3 80\n  Format Cube\n"
                        + "\n".join(plot_lines)
                        + "\nend\n"
                    )
                    content = content.rstrip() + "\n" + plots_block
            self.text_preview.setPlainText(content)
        except Exception as e:
            self.text_preview.setPlainText(f"Error generating input: {str(e)}")

    def _on_copy_clipboard(self):
        QtWidgets.QApplication.clipboard().setText(self.text_preview.toPlainText())
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), "Copied to clipboard!", self)

    def _save_last_calc_settings(self):
        """Persist the current QM calculation setup so the next session recalls it."""
        try:
            from agymolden.session_state import get_settings

            s = get_settings("AgyMol")
            s.beginGroup("last_qm_calc")
            s.setValue("qm_code", self.combo_qm_code.currentText())
            s.setValue("job_type", self.combo_job_type.currentText())
            s.setValue("method", self.combo_method.currentText().strip())
            s.setValue("basis", self.combo_basis.currentText().strip())
            s.setValue("dispersion", self.combo_dispersion.currentText())
            s.setValue("solvent", self.combo_solvent.currentText())
            s.setValue("cores", int(self.spin_procs.value()))
            s.setValue("mem", int(self.spin_mem.value()))
            s.setValue("charge", int(self.spin_charge.value()))
            s.setValue("title", self.txt_title.text().strip())
            s.setValue("use_zmatrix", self.chk_zmatrix.isChecked())
            s.endGroup()
        except Exception:
            pass

    def _restore_last_calc_settings(self):
        """Restore settings from the previous QM calculation if stored."""
        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("AGYMOLDEN_TEST_RESTORE_CALC") != "1"
        ):
            return
        try:
            from agymolden.session_state import get_settings

            s = get_settings("AgyMol")
            s.beginGroup("last_qm_calc")
            try:
                if not s.childKeys():
                    return
                qm_code = s.value("qm_code", None)
                if qm_code:
                    idx = self.combo_qm_code.findText(str(qm_code))
                    if idx >= 0:
                        self.combo_qm_code.setCurrentIndex(idx)
                for combo, key in (
                    (self.combo_job_type, "job_type"),
                    (self.combo_dispersion, "dispersion"),
                    (self.combo_solvent, "solvent"),
                ):
                    val = s.value(key, None)
                    if val is not None:
                        idx = combo.findText(str(val))
                        if idx >= 0:
                            combo.setCurrentIndex(idx)
                for combo, key in ((self.combo_method, "method"), (self.combo_basis, "basis")):
                    val = s.value(key, None)
                    if val:
                        idx = combo.findText(str(val))
                        if idx >= 0:
                            combo.setCurrentIndex(idx)
                        else:
                            combo.setCurrentText(str(val))
                max_cpus = getattr(self, "_detected_cpus", 64)
                max_ram = getattr(self, "_detected_ram_gb", 1024)
                if s.contains("cores"):
                    self.spin_procs.setValue(
                        min(max_cpus, max(1, int(s.value("cores", 1, type=int))))
                    )
                if s.contains("mem"):
                    self.spin_mem.setValue(
                        min(
                            max_ram,
                            max(
                                1,
                                int(
                                    s.value(
                                        "mem", getattr(self, "_recommended_ram_gb", 4), type=int
                                    )
                                ),
                            ),
                        )
                    )
                if s.contains("charge"):
                    self.spin_charge.setValue(int(s.value("charge", 0, type=int)))
                title_val = s.value("title", None)
                if title_val:
                    self.txt_title.setText(str(title_val))
                if s.contains("use_zmatrix") and self.chk_zmatrix.isEnabled():
                    self.chk_zmatrix.setChecked(s.value("use_zmatrix", False, type=bool))
            finally:
                s.endGroup()
        except Exception:
            pass

    @staticmethod
    def _detect_qm_input_metadata(content: str, path: str = "") -> Dict[str, object]:
        """Auto-detect QM package and key variables from a loaded input file."""
        import re

        meta: Dict[str, object] = {}
        low = content.lower()
        ext = os.path.splitext(path)[1].lower() if path else ""

        # 1. Detect QM code (check explicit agymol marker first)
        m_tag = re.search(r"^\s*[#!]\s*agymol-qm-code:\s*(.+)$", content, re.I | re.M)
        if m_tag:
            meta["code"] = m_tag.group(1).strip()
        elif any(
            kw in low
            for kw in (
                "%n_pos",
                "%pos_basis",
                "%pos_mult",
                "%opt_engine",
                "%zopt_",
                "%cholesky",
                "%conv_check",
                "%aux_conditioning",
            )
        ) or re.search(r"^\s*!.*\b(positron|proton|electronic)\b", content, re.I | re.M):
            meta["code"] = "newBRORSEN (Positron / NEO)"
        elif ext == ".py" or "from pyscf import" in low or "gto.m(" in low:
            meta["code"] = "PySCF (Python Script)"
        elif "$molecule" in low and "$rem" in low:
            meta["code"] = "Q-Chem"
        elif "molecule {" in low and "set {" in low:
            meta["code"] = "Psi4"
        elif "system_description" in low or ("tasks" in low and "geometry" in low):
            meta["code"] = "openLOWDIN (APMO)"
        elif "$gfn" in low or "$chrg" in low or ext == ".xtb":
            meta["code"] = "xTB (Tight-Binding)"
        elif "* xyz" in low or "* int" in low or "%pal" in low or "%maxcore" in low or re.search(
            r"^\s*!", content, re.M
        ):
            meta["code"] = "ORCA (5.x/6.x)"
        elif re.search(r"^\s*%(nprocshared|mem=|chk=)", content, re.I | re.M) or re.search(
            r"^\s*#p?\s+\S+/\S+", content, re.I | re.M
        ):
            meta["code"] = "Gaussian (09/16)"

        # 2. Extract common variables
        if meta.get("code") == "newBRORSEN (Positron / NEO)":
            m_chg = re.search(r"^\s*%charge\s+(-?\d+)", content, re.I | re.M)
            if m_chg:
                meta["charge"] = int(m_chg.group(1))
            m_mult = re.search(r"^\s*%mult\s+(\d+)", content, re.I | re.M)
            if m_mult:
                meta["mult"] = int(m_mult.group(1))
            m_np = re.search(r"^\s*%nprocs\s+(\d+)", content, re.I | re.M)
            if m_np:
                meta["nprocs"] = int(m_np.group(1))
            m_mem = re.search(r"^\s*%memory\s+(\d+)\s*(gb|mb)?", content, re.I | re.M)
            if m_mem:
                val = int(m_mem.group(1))
                unit = (m_mem.group(2) or "mb").lower()
                meta["memory_gb"] = val if unit == "gb" else max(1, val // 1000)
            m_bas = re.search(r"^\s*%basis\s+(\S+)", content, re.I | re.M)
            if m_bas:
                meta["basis"] = m_bas.group(1)
            m_xc = re.search(r"^\s*%xc\s+(\S+)", content, re.I | re.M)
            m_bang = re.search(r"^\s*!(.+)$", content, re.M)
            if m_bang:
                b_up = m_bang.group(1).upper()
                if "OPT" in b_up:
                    meta["job_type"] = "Optimization (Opt)"
                elif "FREQ" in b_up:
                    meta["job_type"] = "Frequencies (Freq)"
                elif "TS" in b_up:
                    meta["job_type"] = "Transition State (TS)"
                elif "SP_ENERGY" in b_up:
                    meta["job_type"] = "Single Point Energy (SP)"
                for meth in ("CCSD(T)", "CCSD", "MP2", "UHF", "RHF", "HF"):
                    if re.search(rf"(?<!\w){re.escape(meth)}(?!\w)", b_up):
                        meta["method"] = meth
                        break
            if m_xc:
                meta["method"] = m_xc.group(1).upper()
        elif meta.get("code") == "ORCA (5.x/6.x)":
            m_xyz = re.search(r"^\s*\*\s*(?:xyz|int)\s+(-?\d+)\s+(\d+)", content, re.I | re.M)
            if m_xyz:
                meta["charge"] = int(m_xyz.group(1))
                meta["mult"] = int(m_xyz.group(2))
            m_np = re.search(r"nprocs\s+(\d+)", content, re.I)
            if m_np:
                meta["nprocs"] = int(m_np.group(1))
            m_mem = re.search(r"^\s*%maxcore\s+(\d+)", content, re.I | re.M)
            if m_mem:
                meta["memory_gb"] = max(1, int(m_mem.group(1)) // 1000)
            m_bang = re.search(r"^\s*!(.+)$", content, re.M)
            if m_bang:
                b_str = m_bang.group(1)
                b_up = b_str.upper()
                if "OPT" in b_up and "FREQ" in b_up:
                    meta["job_type"] = "Opt + Freq"
                elif "OPT" in b_up:
                    meta["job_type"] = "Optimization (Opt)"
                elif "FREQ" in b_up or "NUMFREQ" in b_up:
                    meta["job_type"] = "Frequencies (Freq)"
                elif "SP" in b_up.split():
                    meta["job_type"] = "Single Point Energy (SP)"
                if "D3BJ" in b_up:
                    meta["dispersion"] = "D3BJ"
                elif "D3ZERO" in b_up:
                    meta["dispersion"] = "D3Zero"
                elif "D4" in b_up:
                    meta["dispersion"] = "D4"
                for meth in ("CCSD(T)", "CCSD", "MP2", "B3LYP", "PBE0", "PBE", "TPSS", "M06-2X", "M062X", "WB97X-D3", "WB97X-D", "CAM-B3LYP", "HF"):
                    if re.search(rf"(?<!\w){re.escape(meth)}(?!\w)", b_up):
                        meta["method"] = meth
                        break
                for bas in ("def2-QZVP", "def2-TZVPP", "def2-TZVP", "def2-SVP", "aug-cc-pVTZ", "aug-cc-pVDZ", "cc-pVTZ", "cc-pVDZ", "6-311++G**", "6-311G*", "6-31G**", "6-31G*", "6-31G", "3-21G", "STO-3G"):
                    if re.search(rf"\b{re.escape(bas)}\b", b_str, re.I):
                        meta["basis"] = bas
                        break
        elif meta.get("code") == "Gaussian (09/16)":
            m_np = re.search(r"^\s*%nprocshared\s*=\s*(\d+)", content, re.I | re.M)
            if m_np:
                meta["nprocs"] = int(m_np.group(1))
            m_mem = re.search(r"^\s*%mem\s*=\s*(\d+)\s*(gb|mb)", content, re.I | re.M)
            if m_mem:
                val = int(m_mem.group(1))
                meta["memory_gb"] = val if m_mem.group(2).lower() == "gb" else max(1, val // 1000)
            m_route = re.search(r"^\s*#p?\s+(.+)$", content, re.I | re.M)
            if m_route:
                r_str = m_route.group(1)
                r_up = r_str.upper()
                if "OPT" in r_up and "FREQ" in r_up:
                    meta["job_type"] = "Opt + Freq"
                elif "OPT" in r_up:
                    meta["job_type"] = "Optimization (Opt)"
                elif "FREQ" in r_up:
                    meta["job_type"] = "Frequencies (Freq)"
                if "GD3BJ" in r_up:
                    meta["dispersion"] = "D3BJ"
                elif "GD3" in r_up:
                    meta["dispersion"] = "D3Zero"
                m_mb = re.search(r"\b([A-Za-z0-9\-]+)\s*/\s*([A-Za-z0-9\-\+\*\(\)]+)", r_str)
                if m_mb:
                    meta["method"] = m_mb.group(1)
                    meta["basis"] = m_mb.group(2)
            m_cm = re.search(r"\n\s*\n[^\n]*\n\s*\n\s*(-?\d+)\s+(\d+)\s*\n", content)
            if m_cm:
                meta["charge"] = int(m_cm.group(1))
                meta["mult"] = int(m_cm.group(2))

        return meta

    def _on_load_input_file(self):
        """Load an existing QM input file into the Generated Input File Preview for editing or running."""
        start_dir = os.path.dirname(getattr(self, "_loaded_input_path", "") or "") or os.getcwd()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load QM Input File",
            start_dir,
            "QM Input Files (*.inp *.com *.gjf *.in *.qcin *.py *.txt);;All Files (*)",
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, "Load Error", f"Could not read {path}:\n{exc}")
            return
        self._loaded_input_path = path
        self._loaded_input_text = content

        # Extract Cartesian coordinates from loaded input so switching QM packages keeps the geometry
        import re
        m_xyz_blk = re.search(r"^\s*\*\s*xyz\s+-?\d+\s+\d+\s*\n(.*?)^\s*\*", content, re.I | re.M | re.S)
        if m_xyz_blk:
            syms, crds = [], []
            for line in m_xyz_blk.group(1).splitlines():
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        crds.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        syms.append(parts[0])
                    except ValueError:
                        pass
            if syms:
                self.symbols = syms
                self.coords = np.array(crds, dtype=float)

        meta = self._detect_qm_input_metadata(content, path)
        self._loaded_input_code = meta.get("code")
        if "code" in meta:
            idx = self.combo_qm_code.findText(meta["code"])
            if idx >= 0:
                self.combo_qm_code.setCurrentIndex(idx)

        widgets_to_block = [
            self.combo_job_type,
            self.combo_method,
            self.combo_basis,
            self.combo_dispersion,
            self.spin_charge,
            self.spin_mult,
            self.spin_procs,
            self.spin_mem,
        ]
        for w in widgets_to_block:
            w.blockSignals(True)
        try:
            if "job_type" in meta:
                idx = self.combo_job_type.findText(meta["job_type"], QtCore.Qt.MatchFlag.MatchContains)
                if idx >= 0:
                    self.combo_job_type.setCurrentIndex(idx)
            if "method" in meta:
                self.combo_method.setCurrentText(meta["method"])
            if "basis" in meta:
                self.combo_basis.setCurrentText(meta["basis"])
            if "dispersion" in meta:
                self.combo_dispersion.setCurrentText(meta["dispersion"])
            else:
                self.combo_dispersion.setCurrentText("None")
            if "charge" in meta:
                self.spin_charge.setValue(meta["charge"])
            if "mult" in meta:
                self.spin_mult.setValue(meta["mult"])
            if "nprocs" in meta:
                self.spin_procs.setValue(meta["nprocs"])
            if "memory_gb" in meta:
                self.spin_mem.setValue(meta["memory_gb"])
        finally:
            for w in widgets_to_block:
                w.blockSignals(False)

        self.text_preview.setPlainText(content)

    def _on_save_file(self):
        qm_name = self.combo_qm_code.currentText()
        gen_cls = QM_GENERATORS.get(qm_name, GaussianGenerator)
        ext = gen_cls.file_extension
        filt = f"{qm_name} Input (*{ext});;All Files (*)"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Save {qm_name} Input", f"calculation{ext}", filt
        )
        if path:
            with open(path, "w") as f:
                f.write(self.text_preview.toPlainText())
            self._save_last_calc_settings()
            QtWidgets.QMessageBox.information(
                self, "File Saved", f"Successfully saved input to:\n{path}"
            )
            return path
        return None

    def _on_run_calculation(self):
        qm_name = self.combo_qm_code.currentText()
        gen_cls = QM_GENERATORS.get(qm_name, GaussianGenerator)
        ext = gen_cls.file_extension
        content = self.text_preview.toPlainText()

        from .qm_detect import detect_qm_executable, get_qm_route

        info = detect_qm_executable(qm_name)

        # Pre-Flight Calculation Validation (Prevents crashes before job execution)
        from .calc_runner.dialog_preflight import PreflightValidationDialog
        from .calc_runner.preflight import validate_qm_calculation

        params = self._get_params()
        report = validate_qm_calculation(
            code_key=qm_name,
            symbols=self.symbols,
            coords=self.coords,
            params=params,
            executable_info=info,
        )

        if report.issues:
            # If there are errors or warnings, present interactive inspection dialog
            pref_dlg = PreflightValidationDialog(self, report, qm_name=qm_name)
            if pref_dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return  # Blocked by user or fatal error

        if not info.found:
            msg = (
                f"<b>{info.display_name} executable was not detected on this system.</b><br><br>"
                f"{info.message}<br><br>"
                f"Would you like to review/set a custom executable path or launch command under "
                f"the <b>Executable & Route</b> tab before proceeding?"
            )
            reply = QtWidgets.QMessageBox.warning(
                self,
                f"{info.display_name} Not Found",
                msg,
                QtWidgets.QMessageBox.StandardButton.Open
                | QtWidgets.QMessageBox.StandardButton.Ignore
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Open,
            )
            if reply == QtWidgets.QMessageBox.StandardButton.Open:
                # Switch to Tab 4 (Executable & Route)
                tabs = self.findChild(QtWidgets.QTabWidget)
                if tabs and tabs.count() >= 4:
                    tabs.setCurrentIndex(3)
                return
            elif reply == QtWidgets.QMessageBox.StandardButton.Cancel:
                return

        # Determine default working directory from main window / settings
        main_win = self.parent()
        default_dir = os.getcwd()
        if hasattr(main_win, "_last_dir") and main_win._last_dir():
            default_dir = main_win._last_dir()

        title_slug = self.txt_title.text().strip().replace(" ", "_") or "calculation"
        default_filename = f"{title_slug}{ext}"

        # Present the next confirmation screen with current name, folder tree, and rename option
        confirm_dlg = QMRunConfirmDialog(
            self,
            default_filename=default_filename,
            default_dir=default_dir,
            content=content,
            qm_name=qm_name,
        )
        if confirm_dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return  # Cancelled by user

        saved_path = confirm_dlg.get_saved_path()
        if not saved_path:
            return

        self._save_last_calc_settings()

        if hasattr(main_win, "_remember_file"):
            main_win._remember_file(saved_path)

        runner_type = info.code_key
        if hasattr(main_win, "_last_qm_method"):
            main_win._last_qm_method = self.combo_method.currentText()
            main_win._last_qm_basis = self.combo_basis.currentText()
        elif main_win is not None:
            setattr(main_win, "_last_qm_method", self.combo_method.currentText())
            setattr(main_win, "_last_qm_basis", self.combo_basis.currentText())

        if hasattr(main_win, "launch_calculation_job"):
            self.accept()
            main_win.launch_calculation_job(saved_path, runner_type=runner_type)
        else:
            from agymolden.calc_runner import JobMonitorDialog

            monitor = JobMonitorDialog(self)
            monitor.run_calculation(saved_path, runner_type=runner_type)

    def _on_chain_brorsen_stage(self):
        """Save this calculation input and chain into Stage 2 newBRORSEN setup dialog."""
        saved_path = self._on_save_file()
        if not saved_path:
            return
        main_win = self.parent()
        self.accept()
        if main_win and hasattr(main_win, "_on_open_brorsen_dialog"):
            main_win._on_open_brorsen_dialog()

    def _on_launch_workflow_pipeline(self):
        """Launch multi-stage chained calculation pipeline dialog (Opt → Freq, TS → IRC, Opt → TD-DFT)."""
        qm_name = self.combo_qm_code.currentText()
        params = self._get_params()
        from .calc_runner.dialog_pipeline import WorkflowPipelineDialog

        dlg = WorkflowPipelineDialog(
            parent=self,
            code_key=qm_name,
            symbols=self.symbols,
            coords=self.coords,
            base_params=params,
        )

        def _on_geom(syms, coords, label):
            main_win = self.parent()
            if main_win and hasattr(main_win, "set_molecule_from_zatoms"):
                from .zmatrix import cartesian_to_zmatrix

                zat = cartesian_to_zmatrix(syms, coords)
                main_win.set_molecule_from_zatoms(zat)

        dlg.pipeline_completed_with_geom.connect(_on_geom)
        dlg.exec()

    def _on_open_in_agemacs(self):
        """Send the generated QM input text to Agemacs."""
        from .companion import send_text_to_agemacs

        self._save_last_calc_settings()
        ext = self.lbl_ext.text().strip() or ".inp"
        if not ext.startswith("."):
            ext = "." + ext
        content = self.text_preview.toPlainText()
        if not send_text_to_agemacs(f"agymolden_input{ext}", content, self):
            QtWidgets.QMessageBox.information(
                self, "Open in Agemacs", "Could not launch 'agemacs'."
            )
