"""
UI Builder Mixin for the Vibrations, Point Group Symmetry, and Molecular Orbitals Inspector Tabs.

Keeps all widget attributes directly on `self` (MainWindow) so existing mixins
(`mw_calculations.py`, `mw_symmetry.py`, `mw_file_io.py`) work with zero breaking changes.
"""

from PyQt6 import QtCore, QtWidgets

from .mo_ladder_widget import MOEnergyLadderWidget
from .spectrum_widget import (
    DOSSpectrumWidget,
    IRSpectrumWidget,
    NMRSpectrumWidget,
    UVVisSpectrumWidget,
)


class UIInspectorTabsMixin:
    def _init_vibrations_tab(self):
        tab_vibrations = QtWidgets.QWidget()
        tab_vib_layout = QtWidgets.QVBoxLayout(tab_vibrations)
        tab_vib_layout.setSpacing(6)

        # Method selector row (synced with main optimization method selector)
        vib_method_row = QtWidgets.QHBoxLayout()
        vib_method_row.setSpacing(6)
        vib_method_row.addWidget(QtWidgets.QLabel("Method:"))
        self.combo_vib_method = QtWidgets.QComboBox()
        self.combo_vib_method.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_vib_method.setMinimumContentsLength(14)
        self.combo_vib_method.addItem("UFF / MMFF94s (Fast FF)", "uff_mmff")
        self.combo_vib_method.addItem("Semiempirical QM (GFN0-xTB)", "semiempirical")
        self.combo_vib_method.addItem("MLIP / Semiempirical", "mlip")
        self.combo_vib_method.setToolTip(
            "Choose the potential energy method used for Hessian / normal mode frequency calculations"
        )

        def _sync_vib_method_to_opt(idx: int):
            data = self.combo_vib_method.itemData(idx)
            if hasattr(self, "combo_opt_method"):
                for i in range(self.combo_opt_method.count()):
                    if self.combo_opt_method.itemData(i) == data:
                        if self.combo_opt_method.currentIndex() != i:
                            self.combo_opt_method.setCurrentIndex(i)
                        break

        def _sync_opt_method_to_vib(idx: int):
            if not hasattr(self, "combo_opt_method"):
                return
            data = self.combo_opt_method.itemData(idx)
            for i in range(self.combo_vib_method.count()):
                if self.combo_vib_method.itemData(i) == data:
                    if self.combo_vib_method.currentIndex() != i:
                        self.combo_vib_method.blockSignals(True)
                        self.combo_vib_method.setCurrentIndex(i)
                        self.combo_vib_method.blockSignals(False)
                    break

        self.combo_vib_method.currentIndexChanged.connect(_sync_vib_method_to_opt)
        if hasattr(self, "combo_opt_method"):
            self.combo_opt_method.currentIndexChanged.connect(_sync_opt_method_to_vib)
            _sync_opt_method_to_vib(self.combo_opt_method.currentIndex())
        vib_method_row.addWidget(self.combo_vib_method, stretch=1)

        self.btn_qm_freq = QtWidgets.QPushButton("QM Freq...")
        self.btn_qm_freq.setToolTip(
            "Open QM Input Generator (ORCA / Gaussian / PySCF) for DFT frequency calculations"
        )
        self.btn_qm_freq.clicked.connect(
            lambda: self._on_open_qm_dialog() if hasattr(self, "_on_open_qm_dialog") else None
        )
        vib_method_row.addWidget(self.btn_qm_freq)
        tab_vib_layout.addLayout(vib_method_row)

        # Header with calculation triggers
        vib_ctrl_top = QtWidgets.QHBoxLayout()
        self.btn_calc_vibrations = QtWidgets.QPushButton("⚡ Calc Frequencies (FF)")
        self.btn_calc_vibrations.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 6px;"
        )
        self.btn_calc_vibrations.setToolTip(
            "Calculate Hessian and normal vibrational modes using universal force field"
        )
        self.btn_calc_vibrations.clicked.connect(self._on_calculate_vibrations)
        vib_ctrl_top.addWidget(self.btn_calc_vibrations, stretch=1)

        self.btn_isotope_shifts = QtWidgets.QPushButton("⚗️ Isotopes / KIE...")
        self.btn_isotope_shifts.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold; padding: 6px 10px;"
        )
        self.btn_isotope_shifts.setToolTip(
            "GaussView / Chemcraft style Isotopologue Calculator:\n"
            "Substitute isotopes (H→D, ¹²C→¹³C, ¹⁶O→¹⁸O) and instantly inspect frequency shifts Δν,\n"
            "Zero-Point Energy shift ΔZPE, and Kinetic Isotope Effects (k_H / k_D) without re-running DFT!"
        )
        self.btn_isotope_shifts.clicked.connect(self._on_open_isotopologue_dialog)
        vib_ctrl_top.addWidget(self.btn_isotope_shifts)
        tab_vib_layout.addLayout(vib_ctrl_top)

        # Frequency Filter Bar
        row_filter = QtWidgets.QHBoxLayout()
        row_filter.addWidget(QtWidgets.QLabel("Filter Modes:"))
        self.combo_vib_filter = QtWidgets.QComboBox()
        self.combo_vib_filter.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_vib_filter.setMinimumContentsLength(16)
        self.combo_vib_filter.addItem("All Modes", "all")
        self.combo_vib_filter.addItem("Genuine Vibrations (>15 cm⁻¹)", "genuine")
        self.combo_vib_filter.addItem("Imaginary / TS Frequencies (<0 cm⁻¹)", "imag")
        self.combo_vib_filter.addItem("Fingerprint Region (500–1500 cm⁻¹)", "fingerprint")
        self.combo_vib_filter.addItem("Functional Groups (1500–4000 cm⁻¹)", "functional")
        self.combo_vib_filter.currentIndexChanged.connect(self._on_filter_vibrations)
        row_filter.addWidget(self.combo_vib_filter, stretch=1)
        self.btn_vib_char_table = QtWidgets.QPushButton("📊 Char. Table")
        self.btn_vib_char_table.setToolTip(
            "Open Point Group Character Table (rotations, x/y/z, quadratic d-orbitals, IR/Raman activity)"
        )
        self.btn_vib_char_table.clicked.connect(lambda: self._on_open_character_table())
        row_filter.addWidget(self.btn_vib_char_table)
        tab_vib_layout.addLayout(row_filter)

        # Frequency Table
        self.table_vibrations = QtWidgets.QTableWidget()
        self.table_vibrations.setColumnCount(5)
        self.table_vibrations.setHorizontalHeaderLabels(
            ["#", "Harm. (cm⁻¹)", "Scaled", "Sym", "Type / Status"]
        )
        vib_header = self.table_vibrations.horizontalHeader()
        vib_header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        vib_header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        vib_header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        vib_header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        vib_header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table_vibrations.setMinimumHeight(140)
        self.table_vibrations.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table_vibrations.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table_vibrations.verticalHeader().setVisible(False)
        self.table_vibrations.verticalHeader().setDefaultSectionSize(22)
        self.table_vibrations.setAlternatingRowColors(True)
        self.table_vibrations.itemSelectionChanged.connect(self._on_vibration_mode_selected)
        tab_vib_layout.addWidget(self.table_vibrations, stretch=1)

        # Vibration Animation Controls (Avogadro style)
        grp_vib_anim = QtWidgets.QGroupBox("Vibrational Mode Animation Controls")
        vib_anim_layout = QtWidgets.QVBoxLayout(grp_vib_anim)
        vib_anim_layout.setSpacing(6)

        row_play = QtWidgets.QHBoxLayout()
        self.btn_play_vibration = QtWidgets.QPushButton("▶ Start Simulation")
        self.btn_play_vibration.setStyleSheet(
            "background-color: #059669; color: #ffffff; font-weight: bold;"
        )
        self.btn_play_vibration.setEnabled(False)
        self.btn_play_vibration.clicked.connect(self._on_toggle_vibration_play)
        row_play.addWidget(self.btn_play_vibration)

        self.btn_stop_vibration = QtWidgets.QPushButton("⏹ Stop")
        self.btn_stop_vibration.setStyleSheet(
            "background-color: #dc2626; color: #ffffff; font-weight: bold;"
        )
        self.btn_stop_vibration.setEnabled(False)
        self.btn_stop_vibration.clicked.connect(self._on_stop_vibration)
        row_play.addWidget(self.btn_stop_vibration)

        self.btn_export_vib_gif = QtWidgets.QPushButton("🎬 Export GIF...")
        self.btn_export_vib_gif.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold;"
        )
        self.btn_export_vib_gif.setToolTip(
            "Export one full oscillation cycle of the selected vibrational mode as an animated GIF"
        )
        self.btn_export_vib_gif.clicked.connect(self._on_export_vibration_gif)
        row_play.addWidget(self.btn_export_vib_gif)
        vib_anim_layout.addLayout(row_play)

        # Follow / Adopt Displaced Mode Geometry (GaussView style for breaking imaginary TS modes)
        row_adopt = QtWidgets.QHBoxLayout()
        row_adopt.addWidget(QtWidgets.QLabel("Follow:"))
        self.btn_adopt_vib_pos = QtWidgets.QPushButton("📐 Adopt +Mode")
        self.btn_adopt_vib_pos.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold;"
        )
        self.btn_adopt_vib_pos.setToolTip(
            "GaussView style: Displace the molecular coordinates forward (+Amplitude × Normal Mode Vector)\n"
            "to follow an imaginary transition-state mode or break symmetry, and adopt as the new geometry (Ctrl+Z to undo)."
        )
        self.btn_adopt_vib_pos.clicked.connect(
            lambda: self._on_adopt_vibrational_displacement(sign=1.0)
        )
        row_adopt.addWidget(self.btn_adopt_vib_pos, stretch=1)

        self.btn_adopt_vib_neg = QtWidgets.QPushButton("📐 Adopt −Mode")
        self.btn_adopt_vib_neg.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold;"
        )
        self.btn_adopt_vib_neg.setToolTip(
            "GaussView style: Displace the molecular coordinates backward (−Amplitude × Normal Mode Vector)\n"
            "to follow the opposite side of an imaginary transition-state mode, and adopt as the new geometry (Ctrl+Z to undo)."
        )
        self.btn_adopt_vib_neg.clicked.connect(
            lambda: self._on_adopt_vibrational_displacement(sign=-1.0)
        )
        row_adopt.addWidget(self.btn_adopt_vib_neg, stretch=1)
        vib_anim_layout.addLayout(row_adopt)

        # Interactive Mode Coordinate Scrubber (Smooth manual deformation along normal mode)
        row_scrub = QtWidgets.QHBoxLayout()
        row_scrub.addWidget(QtWidgets.QLabel("Manual Scrub:"))
        self.slider_vib_scrub = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_vib_scrub.setRange(-100, 100)  # -1.0x to +1.0x of amplitude
        self.slider_vib_scrub.setValue(0)
        self.slider_vib_scrub.setToolTip(
            "Interactively deform the molecule back and forth along the selected normal coordinate vector."
        )
        self.slider_vib_scrub.valueChanged.connect(self._on_vib_scrub_changed)
        row_scrub.addWidget(self.slider_vib_scrub, stretch=1)
        self.lbl_vib_scrub = QtWidgets.QLabel("0.00×")
        self.lbl_vib_scrub.setFixedWidth(40)
        row_scrub.addWidget(self.lbl_vib_scrub)
        btn_reset_scrub = QtWidgets.QPushButton("0")
        btn_reset_scrub.setFixedWidth(24)
        btn_reset_scrub.setToolTip("Reset manual displacement to equilibrium (0.00×)")
        btn_reset_scrub.clicked.connect(lambda: self.slider_vib_scrub.setValue(0))
        row_scrub.addWidget(btn_reset_scrub)
        vib_anim_layout.addLayout(row_scrub)

        # Amplitude Slider
        row_amp = QtWidgets.QHBoxLayout()
        row_amp.addWidget(QtWidgets.QLabel("Amplitude:"))
        self.slider_vib_amp = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_vib_amp.setRange(5, 200)  # 0.05 to 2.00
        self.slider_vib_amp.setValue(50)  # 0.50
        self.slider_vib_amp.valueChanged.connect(self._on_vib_amplitude_changed)
        row_amp.addWidget(self.slider_vib_amp, stretch=1)
        self.lbl_vib_amp = QtWidgets.QLabel("0.50")
        self.lbl_vib_amp.setFixedWidth(36)
        row_amp.addWidget(self.lbl_vib_amp)
        vib_anim_layout.addLayout(row_amp)

        # Vector Arrow Scale Slider
        row_vec = QtWidgets.QHBoxLayout()
        row_vec.addWidget(QtWidgets.QLabel("Arrow Scale:"))
        self.slider_vib_vec_scale = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_vib_vec_scale.setRange(20, 300)  # 0.2x to 3.0x
        self.slider_vib_vec_scale.setValue(100)  # 1.0x
        self.slider_vib_vec_scale.valueChanged.connect(self._on_vib_vec_scale_changed)
        row_vec.addWidget(self.slider_vib_vec_scale, stretch=1)
        self.lbl_vib_vec_scale = QtWidgets.QLabel("1.0×")
        self.lbl_vib_vec_scale.setFixedWidth(36)
        row_vec.addWidget(self.lbl_vib_vec_scale)
        vib_anim_layout.addLayout(row_vec)

        # Vectors toggle & Details
        row_opt = QtWidgets.QHBoxLayout()
        self.chk_vib_vectors = QtWidgets.QCheckBox("Show 3D Displacement Vectors (Arrows)")
        self.chk_vib_vectors.setChecked(True)
        self.chk_vib_vectors.toggled.connect(self._on_toggle_vib_vectors)
        row_opt.addWidget(self.chk_vib_vectors)
        row_opt.addStretch()
        vib_anim_layout.addLayout(row_opt)

        self.lbl_vib_info = QtWidgets.QLabel(
            "Select a mode from the list above to view or animate."
        )
        self.lbl_vib_info.setWordWrap(True)
        self.lbl_vib_info.setStyleSheet("color: #94a3b8; font-style: italic;")
        vib_anim_layout.addWidget(self.lbl_vib_info)

        tab_vib_layout.addWidget(grp_vib_anim)

        # Interactive Synthetic Spectra Plots (IR and UV-Vis tabs)
        self.tabs_spectra = QtWidgets.QTabWidget()
        self.tabs_spectra.setUsesScrollButtons(True)
        self.tabs_spectra.setMinimumHeight(260)

        grp_spectrum = QtWidgets.QWidget()
        spectrum_layout = QtWidgets.QVBoxLayout(grp_spectrum)
        spectrum_layout.setContentsMargins(4, 4, 4, 4)
        self.spectrum_widget = IRSpectrumWidget()
        self.spectrum_widget.mode_clicked.connect(self._on_spectrum_mode_clicked)
        self.spectrum_widget.scale_factor_changed.connect(self._on_spectrum_scale_changed)
        spectrum_layout.addWidget(self.spectrum_widget)
        self.tabs_spectra.addTab(grp_spectrum, "IR Spectrum")

        grp_uvvis = QtWidgets.QWidget()
        uvvis_layout = QtWidgets.QVBoxLayout(grp_uvvis)
        uvvis_layout.setContentsMargins(4, 4, 4, 4)
        self.uvvis_widget = UVVisSpectrumWidget()
        uvvis_layout.addWidget(self.uvvis_widget)
        self.tabs_spectra.addTab(grp_uvvis, "UV-Vis Spectrum")

        grp_nmr = QtWidgets.QWidget()
        nmr_layout = QtWidgets.QVBoxLayout(grp_nmr)
        nmr_layout.setContentsMargins(4, 4, 4, 4)
        self.nmr_widget = NMRSpectrumWidget()
        self.nmr_widget.atom_clicked.connect(self._on_nmr_atom_clicked)
        nmr_layout.addWidget(self.nmr_widget)
        self.tabs_spectra.addTab(grp_nmr, "NMR Spectrum (ppm)")

        grp_dos = QtWidgets.QWidget()
        dos_layout = QtWidgets.QVBoxLayout(grp_dos)
        dos_layout.setContentsMargins(4, 4, 4, 4)
        self.dos_widget = DOSSpectrumWidget()
        self.dos_widget.orbital_clicked.connect(self._on_dos_orbital_clicked)
        dos_layout.addWidget(self.dos_widget)
        self.tabs_spectra.addTab(grp_dos, "DOS Spectrum (eV)")

        tab_vib_layout.addWidget(self.tabs_spectra, stretch=1)
        self.tab_vibrations_widget = tab_vibrations
        scroll_vib = QtWidgets.QScrollArea()
        scroll_vib.setWidgetResizable(True)
        scroll_vib.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll_vib.setWidget(tab_vibrations)
        self.tab_vibrations = scroll_vib
        self.tabs.addTab(scroll_vib, "Spectra & Vibrations")

    def _init_symmetry_tab(self):
        tab_symmetry = QtWidgets.QWidget()
        tab_sym_layout = QtWidgets.QVBoxLayout(tab_symmetry)
        tab_sym_layout.setContentsMargins(8, 8, 8, 8)
        tab_sym_layout.setSpacing(8)

        # Symmetry controls group
        grp_sym_ctrl = QtWidgets.QGroupBox("Point Group Symmetry Detection")
        sym_ctrl_layout = QtWidgets.QVBoxLayout(grp_sym_ctrl)

        self.btn_detect_symmetry = QtWidgets.QPushButton("🔮 Detect Point Group Symmetry")
        self.btn_detect_symmetry.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold; padding: 6px;"
        )
        self.btn_detect_symmetry.clicked.connect(
            lambda _checked=False: self._on_detect_symmetry(switch_tab=True)
        )
        row_sym_top = QtWidgets.QHBoxLayout()
        row_sym_top.addWidget(self.btn_detect_symmetry, stretch=1)
        self.btn_sym_char_table = QtWidgets.QPushButton("📊 Char. Table")
        self.btn_sym_char_table.setToolTip(
            "Open Point Group Character Table (rotations, x/y/z, quadratic d-orbitals, IR/Raman)"
        )
        self.btn_sym_char_table.clicked.connect(lambda: self._on_open_character_table())
        row_sym_top.addWidget(self.btn_sym_char_table)
        sym_ctrl_layout.addLayout(row_sym_top)

        row_sym_tol = QtWidgets.QHBoxLayout()
        row_sym_tol.addWidget(QtWidgets.QLabel("Tolerance:"))

        self.slider_sym_tol = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_sym_tol.setRange(1, 100)  # 0.01 Å to 1.00 Å
        self.slider_sym_tol.setValue(15)  # 0.15 Å
        self.slider_sym_tol.setToolTip(
            "Slide to dynamically tune coordinate mapping tolerance for detecting pseudo-symmetry"
        )
        self.slider_sym_tol.valueChanged.connect(self._on_sym_slider_tol_changed)
        row_sym_tol.addWidget(self.slider_sym_tol, stretch=1)

        self.spin_sym_tol = QtWidgets.QDoubleSpinBox()
        self.spin_sym_tol.setRange(0.01, 1.0)
        self.spin_sym_tol.setSingleStep(0.05)
        self.spin_sym_tol.setValue(0.15)
        self.spin_sym_tol.setSuffix(" Å")
        self.spin_sym_tol.setToolTip("Coordinate mapping tolerance for symmetry operations")
        self.spin_sym_tol.valueChanged.connect(self._on_sym_spin_tol_changed)
        row_sym_tol.addWidget(self.spin_sym_tol)
        sym_ctrl_layout.addLayout(row_sym_tol)

        # Row: Choose Higher / Detected / Lower Point Group Symmetry (Subgroups & Supergroups)
        row_sym_select = QtWidgets.QHBoxLayout()
        row_sym_select.setSpacing(6)
        self.lbl_choose_sym = QtWidgets.QLabel("Select Symmetry:")
        self.lbl_choose_sym.setStyleSheet("font-weight: bold;")
        row_sym_select.addWidget(self.lbl_choose_sym)

        self.combo_sym_group = QtWidgets.QComboBox()
        self.combo_sym_group.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_sym_group.setMinimumContentsLength(12)
        self.combo_sym_group.setToolTip(
            "Choose from Higher (approximate supergroups at looser tolerance),\n"
            "Detected (exact point group), or Lower (subgroups down to C1) symmetries.\n"
            "Selecting a group updates symmetry operations, irreps, and Impose/Enforce Symmetry."
        )
        self.combo_sym_group.currentIndexChanged.connect(self._on_sym_group_combo_changed)
        row_sym_select.addWidget(self.combo_sym_group, stretch=1)

        self.btn_sym_higher = QtWidgets.QPushButton("⬆ Higher")
        self.btn_sym_higher.setToolTip(
            "Step up to the next higher-order symmetry group (supergroup)"
        )
        self.btn_sym_higher.setStyleSheet(
            "background-color: #6366f1; color: #ffffff; font-weight: bold; padding: 4px 8px;"
        )
        self.btn_sym_higher.clicked.connect(self._on_step_higher_symmetry)
        self.btn_sym_higher.setEnabled(False)
        row_sym_select.addWidget(self.btn_sym_higher)

        self.btn_sym_lower = QtWidgets.QPushButton("⬇ Lower")
        self.btn_sym_lower.setToolTip("Step down to the next lower-order symmetry subgroup")
        self.btn_sym_lower.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold; padding: 4px 8px;"
        )
        self.btn_sym_lower.clicked.connect(self._on_step_lower_symmetry)
        self.btn_sym_lower.setEnabled(False)
        row_sym_select.addWidget(self.btn_sym_lower)
        sym_ctrl_layout.addLayout(row_sym_select)

        # Action buttons row: Align to standard orientation, Enforce symmetry & Impose symmetry
        row_sym_actions = QtWidgets.QHBoxLayout()
        self.btn_sym_align = QtWidgets.QPushButton("📐 Standard Orient")
        self.btn_sym_align.setToolTip(
            "Align principal symmetry axis (highest Cn) along Z and plane in XZ/XY"
        )
        self.btn_sym_align.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_sym_align.clicked.connect(self._on_align_symmetry)
        self.btn_sym_align.setEnabled(False)
        row_sym_actions.addWidget(self.btn_sym_align)

        self.btn_sym_enforce = QtWidgets.QPushButton("⚖️ Enforce")
        self.btn_sym_enforce.setToolTip(
            "Project coordinates into exact representation subspace if tolerance is not fulfilled"
        )
        self.btn_sym_enforce.setStyleSheet(
            "background-color: #2563eb; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_sym_enforce.clicked.connect(self._on_enforce_symmetry)
        self.btn_sym_enforce.setEnabled(False)
        row_sym_actions.addWidget(self.btn_sym_enforce)

        self.btn_impose_symmetry = QtWidgets.QPushButton("🔒 Impose: OFF")
        self.btn_impose_symmetry.setCheckable(True)
        self.btn_impose_symmetry.setChecked(False)
        self.btn_impose_symmetry.setToolTip(
            "GaussView style: Constrain/lock point group symmetry during editing.\n"
            "Replacing an atom or attaching a ligand (e.g. replacing H by CO in Oh CrH6)\n"
            "automatically applies the edit to all symmetry-equivalent atoms!"
        )
        self.btn_impose_symmetry.setStyleSheet(
            "background-color: #6366f1; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_impose_symmetry.toggled.connect(self._on_toggle_impose_symmetry)
        row_sym_actions.addWidget(self.btn_impose_symmetry)
        sym_ctrl_layout.addLayout(row_sym_actions)

        # Advanced options row: Matrices & Representations
        row_sym_opts = QtWidgets.QHBoxLayout()
        self.btn_sym_matrices = QtWidgets.QPushButton("🔢 Show Symmetry Matrices")
        self.btn_sym_matrices.setToolTip(
            "Display 3x3 transformation matrix for selected symmetry operation"
        )
        self.btn_sym_matrices.setStyleSheet(
            "background-color: #0891b2; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_sym_matrices.clicked.connect(self._on_show_symmetry_matrices)
        self.btn_sym_matrices.setEnabled(False)
        row_sym_opts.addWidget(self.btn_sym_matrices)

        self.btn_calc_reps = QtWidgets.QPushButton("📊 Reducible & Irreps Analysis")
        self.btn_calc_reps.setToolTip(
            "Calculate reducible representations (Γ_tot, Γ_trans, Γ_rot, Γ_vib) and decompose into direct sum of irreps"
        )
        self.btn_calc_reps.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_calc_reps.clicked.connect(self._on_calculate_symmetry_representations)
        self.btn_calc_reps.setEnabled(False)
        row_sym_opts.addWidget(self.btn_calc_reps)
        sym_ctrl_layout.addLayout(row_sym_opts)

        # Point group result banner
        self.lbl_sym_group = QtWidgets.QLabel("Point Group: Not calculated")
        self.lbl_sym_group.setStyleSheet(
            "font-size: 15px; font-weight: bold; color: #7c3aed; padding: 4px;"
        )
        sym_ctrl_layout.addWidget(self.lbl_sym_group)

        self.lbl_sym_details = QtWidgets.QLabel(
            "Click 'Detect Point Group Symmetry' to analyze current molecular geometry."
        )
        self.lbl_sym_details.setStyleSheet("color: #64748b; font-style: italic;")
        self.lbl_sym_details.setWordWrap(True)
        sym_ctrl_layout.addWidget(self.lbl_sym_details)

        # Irreducible representations display box
        self.box_sym_reps = QtWidgets.QGroupBox("Rotational & Vibrational Irreps Decomposition")
        box_reps_layout = QtWidgets.QVBoxLayout(self.box_sym_reps)
        self.lbl_sym_reps = QtWidgets.QLabel(
            "Click 'Reducible & Irreps Analysis' above to decompose Γ into direct sum of irreps."
        )
        self.lbl_sym_reps.setStyleSheet(
            "font-family: monospace; font-size: 11px; color: #e2e8f0; background: #0f172a; padding: 6px; border-radius: 4px;"
        )
        self.lbl_sym_reps.setWordWrap(True)
        self.lbl_sym_reps.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        box_reps_layout.addWidget(self.lbl_sym_reps)
        self.box_sym_reps.setVisible(False)
        sym_ctrl_layout.addWidget(self.box_sym_reps)

        tab_sym_layout.addWidget(grp_sym_ctrl)

        # Coordinate Centering & Axis / Plane Alignment for Symmetry Matrices
        grp_sym_orient = QtWidgets.QGroupBox("Coordinate Centering & Alignment")
        sym_orient_layout = QtWidgets.QVBoxLayout(grp_sym_orient)
        sym_orient_layout.setSpacing(5)

        row_so_center = QtWidgets.QHBoxLayout()
        row_so_center.setSpacing(5)
        row_so_center.addWidget(QtWidgets.QLabel("Origin:"))
        btn_so_com = QtWidgets.QPushButton("🎯 COM")
        btn_so_com.setStyleSheet(
            "background-color: #0891b2; color: #ffffff; font-weight: bold; padding: 4px 8px;"
        )
        btn_so_com.setToolTip("Place Center of Mass at (0, 0, 0)")
        btn_so_com.clicked.connect(lambda: self._on_center_molecule_mode("com"))
        btn_so_cent = QtWidgets.QPushButton("🎯 Centroid")
        btn_so_cent.setStyleSheet(
            "background-color: #0891b2; color: #ffffff; font-weight: bold; padding: 4px 8px;"
        )
        btn_so_cent.setToolTip("Place Geometric Centroid at (0, 0, 0)")
        btn_so_cent.clicked.connect(lambda: self._on_center_molecule_mode("centroid"))
        btn_so_atom = QtWidgets.QPushButton("🎯 Atom → (0,0,0)")
        btn_so_atom.setStyleSheet(
            "background-color: #0891b2; color: #ffffff; font-weight: bold; padding: 4px 8px;"
        )
        btn_so_atom.setToolTip("Place selected atom at (0, 0, 0)")
        btn_so_atom.clicked.connect(lambda: self._on_center_molecule_mode("atom"))
        row_so_center.addWidget(btn_so_com)
        row_so_center.addWidget(btn_so_cent)
        row_so_center.addWidget(btn_so_atom)
        sym_orient_layout.addLayout(row_so_center)

        row_so_axis = QtWidgets.QHBoxLayout()
        row_so_axis.setSpacing(5)
        row_so_axis.addWidget(QtWidgets.QLabel("Align Axis/Bond:"))
        for ax_name in ("+X", "+Y", "+Z", "-X", "-Y", "-Z"):
            b_sax = QtWidgets.QPushButton(ax_name)
            b_sax.setStyleSheet(
                "background-color: #0d9488; color: #ffffff; font-weight: bold; padding: 4px 6px;"
            )
            b_sax.setToolTip(
                f"Align selected 2-atom vector (or 1-atom vector / principal symmetry axis) along {ax_name} and update 3×3 symmetry matrices"
            )
            b_sax.clicked.connect(lambda checked=False, a=ax_name: self._on_align_to_axis(a))
            row_so_axis.addWidget(b_sax)
        sym_orient_layout.addLayout(row_so_axis)

        row_so_plane = QtWidgets.QHBoxLayout()
        row_so_plane.setSpacing(5)
        row_so_plane.addWidget(QtWidgets.QLabel("Align Plane:"))
        for pl_name in ("XY", "XZ", "YZ"):
            b_spl = QtWidgets.QPushButton(f"{pl_name} Plane")
            b_spl.setStyleSheet(
                "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 4px 8px;"
            )
            b_spl.setToolTip(
                f"Align plane defined by 3 selected atoms (or molecular plane) into {pl_name} and update 3×3 symmetry matrices"
            )
            b_spl.clicked.connect(lambda checked=False, p=pl_name: self._on_align_to_plane(p))
            row_so_plane.addWidget(b_spl)
        sym_orient_layout.addLayout(row_so_plane)

        tab_sym_layout.addWidget(grp_sym_orient)

        # Table of Symmetry Operations
        grp_ops = QtWidgets.QGroupBox("Symmetry Elements & Operations")
        ops_layout = QtWidgets.QVBoxLayout(grp_ops)

        self.table_symmetry_ops = QtWidgets.QTableWidget(0, 3)
        self.table_symmetry_ops.setHorizontalHeaderLabels(["#", "Operation", "Type / Details"])
        self.table_symmetry_ops.horizontalHeader().setStretchLastSection(True)
        self.table_symmetry_ops.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table_symmetry_ops.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table_symmetry_ops.verticalHeader().setVisible(False)
        self.table_symmetry_ops.setColumnWidth(0, 40)
        self.table_symmetry_ops.setColumnWidth(1, 100)
        self.table_symmetry_ops.itemDoubleClicked.connect(
            lambda item: self._on_show_symmetry_matrices()
        )
        ops_layout.addWidget(self.table_symmetry_ops)

        tab_sym_layout.addWidget(grp_ops, stretch=1)
        self.tab_symmetry_widget = tab_symmetry
        scroll_sym = QtWidgets.QScrollArea()
        scroll_sym.setWidgetResizable(True)
        scroll_sym.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll_sym.setWidget(tab_symmetry)
        self.tab_symmetry = scroll_sym
        self.tabs.addTab(scroll_sym, "Symmetry")

    def _init_orbitals_tab(self):
        tab_orbitals = QtWidgets.QWidget()
        tab_mo_layout = QtWidgets.QVBoxLayout(tab_orbitals)
        tab_mo_layout.setSpacing(6)

        # Row 1 & 2: File loading, Character Table, Ladder, Gallery, Clear
        # Use a 2-row QGridLayout so buttons never crush or clip text on small/low-res screens
        mo_top_grid = QtWidgets.QGridLayout()
        mo_top_grid.setSpacing(4)
        btn_open_molden_tab = QtWidgets.QPushButton("📂 Load Molden / Log...")
        btn_open_molden_tab.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        btn_open_molden_tab.setToolTip(
            "Open any past calculation (.molden, .out, .log, .cube) to view its molecular orbital list and energy diagram"
        )
        btn_open_molden_tab.clicked.connect(self._on_load_orbitals_prompt)
        mo_top_grid.addWidget(btn_open_molden_tab, 0, 0, 1, 2)

        self.btn_mo_char_table = QtWidgets.QPushButton("📊 Char. Table")
        self.btn_mo_char_table.setStyleSheet("font-size: 11px; padding: 4px 6px;")
        self.btn_mo_char_table.setToolTip(
            "Open Point Group Character Table to match LCAO s/p/d orbitals with MO irreps"
        )
        self.btn_mo_char_table.clicked.connect(lambda: self._on_open_character_table())
        mo_top_grid.addWidget(self.btn_mo_char_table, 0, 2)

        self.btn_popout_mo_ladder = QtWidgets.QPushButton("⤢ Ladder")
        self.btn_popout_mo_ladder.setStyleSheet("font-size: 11px; padding: 4px 6px;")
        self.btn_popout_mo_ladder.setToolTip(
            "Open a large, resizable Molecular Orbital Energy Ladder window (F8 Annotate · F11 Fullscreen)"
        )
        self.btn_popout_mo_ladder.clicked.connect(self._on_popout_mo_ladder)
        mo_top_grid.addWidget(self.btn_popout_mo_ladder, 1, 0)

        self.btn_orbital_snapshot_gallery = QtWidgets.QPushButton("📸 Gallery")
        self.btn_orbital_snapshot_gallery.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_orbital_snapshot_gallery.setToolTip(
            "Capture all or selected orbitals in a batch snapshot contact sheet or image gallery (like Gabedit)"
        )
        self.btn_orbital_snapshot_gallery.clicked.connect(self._on_open_orbital_snapshot_gallery)
        mo_top_grid.addWidget(self.btn_orbital_snapshot_gallery, 1, 1)

        btn_clear_mo = QtWidgets.QPushButton("✖ Clear")
        btn_clear_mo.setStyleSheet("font-size: 11px; padding: 4px 6px;")
        btn_clear_mo.setToolTip("Clear 3D orbital / isosurface (Shortcut: Esc)")
        btn_clear_mo.clicked.connect(self._on_clear_orbital_surface)
        mo_top_grid.addWidget(btn_clear_mo, 1, 2)

        self.combo_mo_file_source = QtWidgets.QComboBox()
        self.combo_mo_file_source.setToolTip(
            "Switch the orbital table & energy ladder between Electronic MOs and Positronic MOs "
            "(or multiple stages from the same calculation)"
        )
        self.combo_mo_file_source.setVisible(False)
        self.combo_mo_file_source.currentIndexChanged.connect(self._on_mo_source_combo_changed)
        mo_top_grid.addWidget(self.combo_mo_file_source, 2, 0, 1, 3)
        tab_mo_layout.addLayout(mo_top_grid)

        # Quick Surface Buttons (2 rows x 3 columns for readability on narrow panes)
        mo_top_bar2 = QtWidgets.QGridLayout()
        mo_top_bar2.setSpacing(4)

        self.btn_quick_homo = QtWidgets.QPushButton("⚡ HOMO")
        self.btn_quick_homo.setMinimumWidth(50)
        self.btn_quick_homo.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_quick_homo.setToolTip(
            "Quickly evaluate and display the Highest Occupied Molecular Orbital (HOMO)"
        )
        self.btn_quick_homo.clicked.connect(self._on_quick_view_homo)
        mo_top_bar2.addWidget(self.btn_quick_homo, 0, 0)

        self.btn_quick_lumo = QtWidgets.QPushButton("⚡ LUMO")
        self.btn_quick_lumo.setMinimumWidth(50)
        self.btn_quick_lumo.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_quick_lumo.setToolTip(
            "Quickly evaluate and display the Lowest Unoccupied Molecular Orbital (LUMO)"
        )
        self.btn_quick_lumo.clicked.connect(self._on_quick_view_lumo)
        mo_top_bar2.addWidget(self.btn_quick_lumo, 0, 1)

        self.btn_quick_dens = QtWidgets.QPushButton("☁️ ρ(r) ▾")
        self.btn_quick_dens.setStyleSheet(
            "background-color: #0891b2; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_quick_dens.setToolTip(
            "Total Electron Density ρ(r):\n"
            "Choose 3D Density Color Map (Slice), 3D Isosurface (Isovalue), or 2D Contour Map"
        )
        menu_dens = QtWidgets.QMenu(self.btn_quick_dens)
        menu_dens.addAction(
            "🌈 3D Density Color Map (Surface)", self._on_quick_view_density_colormap
        )
        menu_dens.addAction(
            "☁️ 3D Density Isosurface (Isovalue)", self._on_quick_view_electron_density
        )
        menu_dens.addAction("📈 2D Density Contour Map...", self._on_quick_view_density_2d)
        self.btn_quick_dens.setMenu(menu_dens)
        mo_top_bar2.addWidget(self.btn_quick_dens, 0, 2)

        self.btn_quick_spin_dens = QtWidgets.QPushButton("🌀 Spin")
        self.btn_quick_spin_dens.setMinimumWidth(50)
        self.btn_quick_spin_dens.setStyleSheet(
            "background-color: #6366f1; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_quick_spin_dens.setToolTip(
            "1-Click Open-Shell Spin Density (Δρ = ρ_α − ρ_β):\n"
            "Evaluate and render excess α/β spin density lobes directly in the 3D viewport"
        )
        self.btn_quick_spin_dens.clicked.connect(self._on_quick_view_spin_density)
        mo_top_bar2.addWidget(self.btn_quick_spin_dens, 1, 0)

        self.btn_quick_esp_map = QtWidgets.QPushButton("🌈 ESP")
        self.btn_quick_esp_map.setMinimumWidth(50)
        self.btn_quick_esp_map.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_quick_esp_map.setToolTip(
            "1-Click Electrostatic Potential (ESP) Mapped Electron Density Surface:\n"
            "Colors the electron density isosurface from Red (δ⁻ nucleophilic) to Blue (δ⁺ electrophilic) (Ctrl+Alt+P)"
        )
        self.btn_quick_esp_map.clicked.connect(self._on_quick_view_esp_map)
        mo_top_bar2.addWidget(self.btn_quick_esp_map, 1, 1)

        self.btn_localize_mos = QtWidgets.QPushButton("🧲 LMO ▾")
        self.btn_localize_mos.setMinimumWidth(50)
        self.btn_localize_mos.setStyleSheet(
            "background-color: #4f46e5; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_localize_mos.setToolTip(
            "1-Click PySCF Unitary Orbital Localization (Pipek-Mezey or Foster-Boys):\n"
            "Transforms canonical delocalized MOs into Localized Molecular Orbitals (LMOs: σ bonds, π bonds, lone pairs)"
        )
        menu_loc = QtWidgets.QMenu(self.btn_localize_mos)
        act_loc_pm = menu_loc.addAction("🧲 Pipek-Mezey (PM — Preserves σ / π Separation)")
        act_loc_pm.triggered.connect(lambda: self._on_localize_orbitals("pipek-mezey"))
        act_loc_boys = menu_loc.addAction("🎯 Foster-Boys (Minimum Spatial Variance)")
        act_loc_boys.triggered.connect(lambda: self._on_localize_orbitals("boys"))
        menu_loc.addSeparator()
        act_loc_canon = menu_loc.addAction("↩️ Restore Canonical MOs")
        act_loc_canon.triggered.connect(self._on_restore_canonical_orbitals)
        self.btn_localize_mos.setMenu(menu_loc)
        mo_top_bar2.addWidget(self.btn_localize_mos, 1, 2)

        self.btn_positron_overlay = QtWidgets.QPushButton("⚛️ Positron ▾")
        self.btn_positron_overlay.setStyleSheet(
            "background-color: #b45309; color: #ffffff; font-weight: bold; font-size: 11px; padding: 4px 6px;"
        )
        self.btn_positron_overlay.setToolTip(
            "Positron & Annihilation Tools: Overlay Positron MO #1, Positron Density (ρ₊), or Annihilation Density (ρ₋·ρ₊)"
        )
        self.btn_positron_overlay.setVisible(False)
        menu_pos = QtWidgets.QMenu(self.btn_positron_overlay)
        act_pos_mo = menu_pos.addAction("⚛️ Overlay Positron MO #1 (Gold/Green)")
        act_pos_mo.triggered.connect(self._on_overlay_positron_orbital)
        act_pos_dens = menu_pos.addAction("☁️ Overlay Positron Density ρ₊ (Gold)")
        act_pos_dens.triggered.connect(self._on_overlay_positron_density)
        act_pos_ann = menu_pos.addAction("💥 Annihilation Density ρ₋·ρ₊ (Magenta)")
        act_pos_ann.triggered.connect(self._on_view_annihilation_density)
        self.btn_positron_overlay.setMenu(menu_pos)
        mo_top_bar2.addWidget(self.btn_positron_overlay, 2, 0, 1, 3)

        tab_mo_layout.addLayout(mo_top_bar2)

        # Compact Live Density Color Map Controls (2 clean rows so it fits any narrow right pane)
        self.grp_quick_dens_cmap = QtWidgets.QGroupBox("🌈 Density Color Map (Live 3D)")
        dc_grid = QtWidgets.QGridLayout(self.grp_quick_dens_cmap)
        dc_grid.setContentsMargins(6, 6, 6, 6)
        dc_grid.setSpacing(4)
        dc_grid.setColumnStretch(1, 1)
        dc_grid.setColumnStretch(3, 1)

        dc_grid.addWidget(QtWidgets.QLabel("Palette:"), 0, 0)
        self.combo_quick_dens_cmap = QtWidgets.QComboBox()
        self.combo_quick_dens_cmap.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_quick_dens_cmap.setMinimumContentsLength(7)
        for c_name in ("viridis", "plasma", "inferno", "magma", "turbo", "jet", "coolwarm"):
            self.combo_quick_dens_cmap.addItem(c_name, c_name)
        self.combo_quick_dens_cmap.currentIndexChanged.connect(
            self._on_update_quick_density_colormap
        )
        dc_grid.addWidget(self.combo_quick_dens_cmap, 0, 1)

        dc_grid.addWidget(QtWidgets.QLabel("Mode:"), 0, 2)
        self.combo_quick_dens_plane = QtWidgets.QComboBox()
        self.combo_quick_dens_plane.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_quick_dens_plane.setMinimumContentsLength(8)
        for p_lbl, p_key in (
            ("3D Surface", "VDW"),
            ("Slice: Auto", "AUTO"),
            ("Slice: XY", "XY"),
            ("Slice: XZ", "XZ"),
            ("Slice: YZ", "YZ"),
        ):
            self.combo_quick_dens_plane.addItem(p_lbl, p_key)
        self.combo_quick_dens_plane.currentIndexChanged.connect(
            self._on_update_quick_density_colormap
        )
        dc_grid.addWidget(self.combo_quick_dens_plane, 0, 3)

        dc_grid.addWidget(QtWidgets.QLabel("Scale/Off:"), 1, 0)
        self.spin_quick_dens_offset = QtWidgets.QDoubleSpinBox()
        self.spin_quick_dens_offset.setMinimumWidth(84)
        self.spin_quick_dens_offset.setRange(-10.0, 10.0)
        self.spin_quick_dens_offset.setSingleStep(0.2)
        self.spin_quick_dens_offset.setDecimals(1)
        self.spin_quick_dens_offset.setSuffix(" Å")
        self.spin_quick_dens_offset.valueChanged.connect(self._on_update_quick_density_colormap)
        dc_grid.addWidget(self.spin_quick_dens_offset, 1, 1)

        self.chk_quick_dens_log = QtWidgets.QCheckBox("Log10")
        self.chk_quick_dens_log.setChecked(False)
        self.chk_quick_dens_log.toggled.connect(self._on_update_quick_density_colormap)
        dc_grid.addWidget(self.chk_quick_dens_log, 1, 2, 1, 2)

        self.grp_quick_dens_cmap.setVisible(False)
        tab_mo_layout.addWidget(self.grp_quick_dens_cmap)

        self.lbl_mo_status = QtWidgets.QLabel(
            "No orbital/wavefunction data loaded. Run a calculation or open a .molden / .cube file."
        )
        self.lbl_mo_status.setStyleSheet("color: #64748b; font-style: italic; font-size: 11px;")
        self.lbl_mo_status.setWordWrap(True)
        tab_mo_layout.addWidget(self.lbl_mo_status)

        # Chemcraft-style Quantum Chemistry Summary Pill Bar (HOMO, LUMO, Gap, Hardness)
        self.lbl_mo_gap_badge = QtWidgets.QLabel("")
        self.lbl_mo_gap_badge.setStyleSheet(
            "QLabel { background-color: #0284c7; color: #ffffff; font-weight: bold; font-size: 11px; border-radius: 4px; padding: 4px 8px; }"
        )
        self.lbl_mo_gap_badge.setVisible(False)
        self.lbl_mo_gap_badge.setWordWrap(True)
        tab_mo_layout.addWidget(self.lbl_mo_gap_badge)

        # Quick Orbital Energy Level Table + Full-Width Interactive Energy Ladder (vertical splitter)
        self.mo_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.mo_splitter.setChildrenCollapsible(False)

        self.table_orbitals = QtWidgets.QTableWidget()
        self.table_orbitals.setMinimumHeight(150)
        self.table_orbitals.setColumnCount(5)
        self.table_orbitals.setHorizontalHeaderLabels(
            ["MO #", "Type", "Energy (eV)", "Energy (a.u.)", "Occ."]
        )
        mo_header = self.table_orbitals.horizontalHeader()
        mo_header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        mo_header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        mo_header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table_orbitals.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table_orbitals.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table_orbitals.verticalHeader().setVisible(False)
        self.table_orbitals.verticalHeader().setDefaultSectionSize(22)
        self.table_orbitals.setAlternatingRowColors(True)
        self.table_orbitals.itemSelectionChanged.connect(self._on_mo_table_selected)
        self.table_orbitals.cellClicked.connect(lambda row, _col: self._on_mo_row_clicked(row))
        self.mo_splitter.addWidget(self.table_orbitals)

        self.mo_ladder_widget = MOEnergyLadderWidget(self)
        self.mo_ladder_widget.setMinimumHeight(280)
        self.mo_ladder_widget.orbital_clicked.connect(self._on_mo_ladder_clicked)
        self.mo_splitter.addWidget(self.mo_ladder_widget)
        self.mo_splitter.setSizes([220, 320])

        tab_mo_layout.addWidget(self.mo_splitter, stretch=1)

        # Quick Surface Parameter Bar (3 clean rows so Isovalue, Opacity, Grid, Plot Box, and Colors never clip)
        mo_params_group = QtWidgets.QGroupBox("Orbital Surface Controls")
        self.mo_params_group = mo_params_group
        mo_grid = QtWidgets.QGridLayout(mo_params_group)
        mo_grid.setContentsMargins(6, 6, 6, 6)
        mo_grid.setSpacing(5)
        mo_grid.setColumnStretch(1, 1)
        mo_grid.setColumnStretch(3, 1)

        mo_grid.addWidget(QtWidgets.QLabel("Isovalue:"), 0, 0)
        self.slider_quick_iso = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_quick_iso.setRange(1, 1000)  # 0.0001 to 0.5000 (scaled by mapping)
        self.slider_quick_iso.setValue(60)
        self.slider_quick_iso.setToolTip("Adjust orbital isosurface boundary level")
        self.slider_quick_iso.valueChanged.connect(self._on_quick_slider_iso_changed)
        mo_grid.addWidget(self.slider_quick_iso, 0, 1, 1, 2)

        self.spin_quick_iso = QtWidgets.QDoubleSpinBox()
        self.spin_quick_iso.setMinimumWidth(88)
        self.spin_quick_iso.setRange(0.0001, 2.0)
        self.spin_quick_iso.setDecimals(4)
        self.spin_quick_iso.setSingleStep(0.005)
        self.spin_quick_iso.setValue(0.0300)
        self.spin_quick_iso.valueChanged.connect(self._on_quick_spin_iso_changed)
        mo_grid.addWidget(self.spin_quick_iso, 0, 3)

        mo_grid.addWidget(QtWidgets.QLabel("Opacity:"), 1, 0)
        self.slider_quick_opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_quick_opacity.setRange(10, 100)
        self.slider_quick_opacity.setValue(80)
        self.slider_quick_opacity.valueChanged.connect(self._on_quick_opacity_changed)
        mo_grid.addWidget(self.slider_quick_opacity, 1, 1)

        mo_grid.addWidget(QtWidgets.QLabel("Grid:"), 1, 2)
        self.combo_quick_grid = QtWidgets.QComboBox()
        self.combo_quick_grid.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_quick_grid.setMinimumContentsLength(8)
        self.combo_quick_grid.addItem("Low (30³)", 30)
        self.combo_quick_grid.addItem("Med (40³)", 40)
        self.combo_quick_grid.addItem("High (60³)", 60)
        self.combo_quick_grid.setCurrentIndex(1)
        self.combo_quick_grid.setToolTip(
            "3D voxel grid resolution for Molecular Orbital evaluation"
        )
        self.combo_quick_grid.currentIndexChanged.connect(self._on_quick_grid_or_margin_changed)
        mo_grid.addWidget(self.combo_quick_grid, 1, 3)

        mo_grid.addWidget(QtWidgets.QLabel("Plot Box:"), 2, 0)
        self.spin_quick_margin = QtWidgets.QDoubleSpinBox()
        self.spin_quick_margin.setMinimumWidth(88)
        self.spin_quick_margin.setRange(1.0, 30.0)
        self.spin_quick_margin.setSingleStep(0.5)
        self.spin_quick_margin.setValue(5.5)
        self.spin_quick_margin.setSuffix(" a₀")
        self.spin_quick_margin.setToolTip(
            "Cartesian evaluation box padding/margin beyond outer atoms (Bohr). Increase if diffuse orbital lobes are clipped."
        )
        self.spin_quick_margin.valueChanged.connect(self._on_quick_grid_or_margin_changed)
        mo_grid.addWidget(self.spin_quick_margin, 2, 1)

        mo_grid.addWidget(QtWidgets.QLabel("Colors:"), 2, 2)
        self.combo_mo_phase_colors = QtWidgets.QComboBox()
        self.combo_mo_phase_colors.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_mo_phase_colors.setMinimumContentsLength(10)
        self.combo_mo_phase_colors.addItem("Blue (+) / Red (-)", "blue_red")
        self.combo_mo_phase_colors.addItem("Cyan (+) / Orange (-)", "cyan_orange")
        self.combo_mo_phase_colors.addItem("Green (+) / Purple (-)", "green_purple")
        self.combo_mo_phase_colors.addItem("Gold (+) / Emerald (-)", "gold_emerald")
        self.combo_mo_phase_colors.setToolTip(
            "Customize 3D orbital positive/negative phase lobe color scheme (Avogadro / VMD style)"
        )
        self.combo_mo_phase_colors.currentIndexChanged.connect(
            lambda: self._remesh_current_mo(self.spin_quick_iso.value())
        )
        mo_grid.addWidget(self.combo_mo_phase_colors, 2, 3)

        tab_mo_layout.addWidget(mo_params_group)
        self.tab_orbitals_widget = tab_orbitals
        scroll_mo = QtWidgets.QScrollArea()
        scroll_mo.setWidgetResizable(True)
        scroll_mo.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll_mo.setWidget(tab_orbitals)
        self.tab_orbitals = scroll_mo
        self.tabs.addTab(scroll_mo, "Molecular Orbitals")

    def _on_open_character_table(self, group: str = ""):
        """Open (or raise) the non-modal Point Group Character Table dialog."""
        from .dialog_character_table import CharacterTableDialog
        from .ui_safeguards import align_popup_right

        pg = (group or "").strip()
        if not pg:
            # Prefer currently detected / selected point group
            sym_info = getattr(self, "_last_symmetry_result", None)
            if isinstance(sym_info, dict) and sym_info.get("point_group"):
                pg = str(sym_info["point_group"])
            elif hasattr(self, "combo_sym_group") and self.combo_sym_group.currentData():
                pg = str(self.combo_sym_group.currentData())
            elif hasattr(self, "combo_sym_group") and self.combo_sym_group.currentText():
                pg = self.combo_sym_group.currentText().split()[0]
        if not pg:
            pg = "C2v"

        dlg = getattr(self, "_character_table_dialog", None)
        if dlg is None:
            dlg = CharacterTableDialog(self, initial_group=pg)
            self._character_table_dialog = dlg
        else:
            dlg.set_point_group(pg)

        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        align_popup_right(dlg, force=True)
        return dlg

    def _on_open_huckel_studio(self):
        """Open (or raise) the non-modal Hückel MO Theory Teaching Studio."""
        from .dialog_huckel import HuckelTeachingDialog
        from .ui_safeguards import align_popup_right

        dlg = getattr(self, "_huckel_dialog", None)
        if dlg is None:
            dlg = HuckelTeachingDialog(self)
            self._huckel_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        align_popup_right(dlg, force=True)
        return dlg

    def _on_popout_mo_ladder(self):
        """Open a large, non-modal, resizable MO Energy Ladder window synced with the main ladder."""
        from .ui_safeguards import align_popup_right

        dlg = getattr(self, "_mo_ladder_popout_dialog", None)
        if dlg is None:
            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle("Molecular Orbital Energy Ladder")
            dlg.setModal(False)
            dlg.resize(520, 700)
            lay = QtWidgets.QVBoxLayout(dlg)
            lay.setContentsMargins(8, 8, 8, 8)
            lay.setSpacing(6)

            top_bar = QtWidgets.QHBoxLayout()
            tip = QtWidgets.QLabel(
                "Click rung to render · Ctrl+Wheel or A-/A+ to zoom text · F8 Annotate · F11 Fullscreen"
            )
            tip.setStyleSheet("color: #94a3b8; font-size: 11px;")
            tip.setWordWrap(True)
            top_bar.addWidget(tip, stretch=1)

            btn_font_dec = QtWidgets.QPushButton("A-")
            btn_font_dec.setFixedWidth(34)
            btn_font_dec.setToolTip("Decrease MO ladder text size (Ctrl+-)")
            top_bar.addWidget(btn_font_dec)

            btn_font_reset = QtWidgets.QPushButton("100%")
            btn_font_reset.setFixedWidth(48)
            btn_font_reset.setToolTip("Reset MO ladder text size (Ctrl+0)")
            top_bar.addWidget(btn_font_reset)

            btn_font_inc = QtWidgets.QPushButton("A+")
            btn_font_inc.setFixedWidth(34)
            btn_font_inc.setToolTip("Increase MO ladder text size (Ctrl++)")
            top_bar.addWidget(btn_font_inc)
            lay.addLayout(top_bar)

            pop_ladder = MOEnergyLadderWidget(dlg)
            pop_ladder.setMinimumWidth(360)
            pop_ladder.setMinimumHeight(460)
            pop_ladder.orbital_clicked.connect(self._on_mo_ladder_clicked)
            lay.addWidget(pop_ladder, stretch=1)

            btn_font_dec.clicked.connect(lambda: pop_ladder.adjust_font_scale(-0.15))
            btn_font_reset.clicked.connect(lambda: pop_ladder.set_font_scale(1.0))
            btn_font_inc.clicked.connect(lambda: pop_ladder.adjust_font_scale(0.15))

            dlg._pop_ladder = pop_ladder
            self._mo_ladder_popout_dialog = dlg

        # Sync current orbitals, HOMO, and selection from the docked ladder
        src = getattr(self, "mo_ladder_widget", None)
        if src is not None and hasattr(dlg, "_pop_ladder"):
            pl = dlg._pop_ladder
            pl._orbitals = list(getattr(src, "_orbitals", []))
            pl._spin_labels = dict(getattr(src, "_spin_labels", {}))
            pl._homo_idx = getattr(src, "_homo_idx", None)
            pl._selected_idx = getattr(src, "_selected_idx", None)
            pl._show_all = getattr(src, "_show_all", False)
            pl.update()

        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        align_popup_right(dlg, force=True)
        return dlg

    def _on_open_huckel_studio(self):
        """Open (or raise) the non-modal Hückel MO Theory Teaching Studio."""
        from .dialog_huckel import HuckelTeachingDialog
        from .ui_safeguards import align_popup_right

        dlg = getattr(self, "_huckel_dialog", None)
        if dlg is None:
            dlg = HuckelTeachingDialog(self)
            self._huckel_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        align_popup_right(dlg, force=True)
        return dlg
