"""
Volumetric Grid & Isosurface Controller Dialog (GaussView & Avogadro style).

Provides controls for:
- Loading Gaussian .cube files (Electron density, ESP, Molecular Orbitals)
- Loading Molden (.molden) files with MO coefficients
- Interactive isovalue adjustment slider with real-time Marching Cubes updates
- Surface opacity / transparency slider
- Positive (+) and Negative (-) orbital lobe color pickers
- Toggling surface visibility
"""

import logging
import os
import re
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .dialog_esp_2d import ESP2DContourDialog
from .volumetric import (
    _HAS_MARCHING_CUBES,
    IsosurfaceMesh,
    MoldenFileData,
    MoldenMO,
    VolumetricData,
    build_density_colormap_slice_mesh,
    build_density_mapped_vdw_mesh,
    compute_grid_difference,
    compute_grid_linear_combination,
    compute_molden_alie_mapped_density,
    compute_molden_chelpg_charges,
    compute_molden_electron_density_grid,
    compute_molden_elf_grid,
    compute_molden_esp_grid,
    compute_molden_esp_mapped_density,
    compute_molden_localized_orbitals,
    compute_molden_nci_rdg,
    compute_molden_orbital_decomposition,
    compute_molden_spin_density_grid,
    evaluate_lmo_orbital_grid,
    evaluate_molden_orbital_grid,
    extract_isosurface,
    generate_orbital_surfaces,
    parse_cube_file,
    parse_molden_file,
    write_cube_file,
)
from .workers import run_in_background


class _CubeLoaderThread(QtCore.QThread):
    loaded = QtCore.pyqtSignal(object, str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            vol = parse_cube_file(self.path)
            self.loaded.emit(vol, self.path)
        except Exception as e:
            self.failed.emit(str(e))


class VolumetricSurfaceDialog(QtWidgets.QDialog):
    surface_updated = QtCore.pyqtSignal(list, float)  # (List[IsosurfaceMesh], opacity)
    load_molecule_requested = QtCore.pyqtSignal(list, np.ndarray)  # (symbols, coords)

    def __init__(self, parent: QtWidgets.QWidget, viewer=None):
        super().__init__(parent)
        self.setWindowTitle("Volumetric Grid & Isosurface Viewer (.cube / .molden)")
        self.resize(520, 480)
        if parent is not None:
            pg = parent.frameGeometry()
            self.move(pg.right() - self.width() - 20, pg.top() + 60)
        self.viewer = viewer

        self.current_vol_data: Optional[VolumetricData] = None
        self.current_molden_data: Optional[MoldenFileData] = None
        self.current_molden_path: Optional[str] = None
        self.current_lmo_orbitals = None  # Holds localized orbital coefficients if calculated
        self.pos_color = (0.22, 0.58, 0.94)  # Vibrant Cyan-Blue (+)
        self.neg_color = (0.95, 0.30, 0.25)  # Vibrant Coral-Red (-)
        self._surface_undo_stack: List[Tuple[List[IsosurfaceMesh], float]] = []
        self._surface_redo_stack: List[Tuple[List[IsosurfaceMesh], float]] = []
        self._cached_esp_mapped_mesh: Optional[IsosurfaceMesh] = None
        self._esp_mapped_debounce_timer: Optional[QtCore.QTimer] = None

        self._init_ui()

    def _init_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        # File Loader Section
        grp_file = QtWidgets.QGroupBox("Load Volumetric Data")
        f_layout = QtWidgets.QHBoxLayout(grp_file)

        btn_load_cube = QtWidgets.QPushButton("📂 Open .cube File...")
        btn_load_cube.setStyleSheet("background-color: #2563eb; font-weight: bold; padding: 6px;")
        btn_load_cube.clicked.connect(self._on_open_cube)
        f_layout.addWidget(btn_load_cube)

        btn_grid_math = QtWidgets.QPushButton("➗ Grid Math (Σ cᵢρᵢ)...")
        btn_grid_math.setStyleSheet("background-color: #7c3aed; font-weight: bold; padding: 6px;")
        btn_grid_math.setToolTip(
            "Multiwfn style: Add, subtract, or multiply 2, 3, or more .cube densities (e.g. Δρ = ρ_AB − ρ_A − ρ_B)"
        )
        btn_grid_math.clicked.connect(self._on_grid_arithmetic)
        f_layout.addWidget(btn_grid_math)

        btn_load_molden = QtWidgets.QPushButton("📂 Open .molden / ORCA (.molden.input, .gbw)...")
        btn_load_molden.setStyleSheet("background-color: #0d9488; font-weight: bold; padding: 6px;")
        btn_load_molden.setToolTip(
            "Open Molden wavefunction (.molden, .molden.input) or ORCA binary wavefunction (.gbw)"
        )
        btn_load_molden.clicked.connect(self._on_open_molden)
        f_layout.addWidget(btn_load_molden)

        btn_export_cube = QtWidgets.QPushButton("💾 Export .cube...")
        btn_export_cube.setStyleSheet("background-color: #059669; font-weight: bold; padding: 6px;")
        btn_export_cube.setToolTip(
            "Export currently evaluated 3D volumetric grid (orbital, density, ESP, or math difference) to a standard Gaussian .cube file"
        )
        btn_export_cube.clicked.connect(self._on_export_current_cube)
        f_layout.addWidget(btn_export_cube)

        btn_integrate_density = QtWidgets.QPushButton("📐 Integrate (Planes/QTAIM)...")
        btn_integrate_density.setStyleSheet(
            "background-color: #0284c7; font-weight: bold; padding: 6px;"
        )
        btn_integrate_density.setToolTip(
            "Partition space with cutting planes, slabs, or QTAIM/ELF basins and integrate density"
        )
        btn_integrate_density.clicked.connect(self._on_open_density_integration)
        f_layout.addWidget(btn_integrate_density)

        layout.addWidget(grp_file)

        # Molecular Property Buttons (ESP, Spin Density, CHELPG)
        self.grp_properties = QtWidgets.QGroupBox("Wavefunction Analysis (Multiwfn-Style)")
        prop_layout = QtWidgets.QGridLayout(self.grp_properties)
        prop_layout.setSpacing(6)

        self.btn_esp_mapped = QtWidgets.QPushButton("🎨 ESP-Mapped Density (Red − / Blue +)")
        self.btn_esp_mapped.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_esp_mapped.setToolTip(
            "GaussView / Multiwfn style: Electron isodensity envelope colored by electrostatic potential heatmap (Red = Negative δ-, Blue = Positive δ+)"
        )
        self.btn_esp_mapped.clicked.connect(self._on_compute_esp_mapped_density)
        prop_layout.addWidget(self.btn_esp_mapped, 0, 0)

        self.btn_calc_esp = QtWidgets.QPushButton("⚡ 3D ESP Isopotential Lobes (±V)")
        self.btn_calc_esp.setStyleSheet(
            "background-color: #0891b2; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_calc_esp.setToolTip(
            "Calculate exact 3D electrostatic potential grid and display positive (+V) and negative (-V) isopotential lobes"
        )
        self.btn_calc_esp.clicked.connect(self._on_compute_esp)
        prop_layout.addWidget(self.btn_calc_esp, 0, 1)

        self.btn_spin_density = QtWidgets.QPushButton("🌀 Spin Density")
        self.btn_spin_density.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_spin_density.setToolTip(
            "Compute open-shell spin density distribution (rho_alpha - rho_beta)"
        )
        self.btn_spin_density.clicked.connect(self._on_compute_spin_density)
        prop_layout.addWidget(self.btn_spin_density, 1, 0)

        self.btn_esp_2d = QtWidgets.QPushButton("📈 2D ESP Contours...")
        self.btn_esp_2d.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_esp_2d.setToolTip(
            "Plot 2D ESP slice contours on XY, XZ, or YZ planes with atom overlays"
        )
        self.btn_esp_2d.clicked.connect(self._on_open_esp_2d)
        prop_layout.addWidget(self.btn_esp_2d, 1, 1)

        self.btn_calc_elf = QtWidgets.QPushButton("⚡ ELF Localization")
        self.btn_calc_elf.setStyleSheet(
            "background-color: #6366f1; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_calc_elf.setToolTip(
            "Becke-Edgecombe Electron Localization Function (ELF, 0.0 - 1.0) for chemical bond & lone pair visualization"
        )
        self.btn_calc_elf.clicked.connect(self._on_compute_elf)
        prop_layout.addWidget(self.btn_calc_elf, 2, 0)

        self.btn_localize_mo = QtWidgets.QPushButton("🔍 Localize Orbitals")
        self.btn_localize_mo.setStyleSheet(
            "background-color: #4f46e5; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_localize_mo.setToolTip(
            "Transform canonical molecular orbitals to localized MOs (Boys or Pipek-Mezey bonds & lone pairs)"
        )
        self.btn_localize_mo.clicked.connect(self._on_compute_localized_orbitals)
        prop_layout.addWidget(self.btn_localize_mo, 2, 1)

        self.btn_calc_nci = QtWidgets.QPushButton("🌿 NCI / RDG (Interactions)")
        self.btn_calc_nci.setStyleSheet(
            "background-color: #059669; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_calc_nci.setToolTip(
            "Reduced Density Gradient (RDG): Visualizes non-covalent interactions (Blue = H-bond, Green = vdW, Red = steric clash)"
        )
        self.btn_calc_nci.clicked.connect(self._on_compute_nci_rdg)

        self.btn_nci_plot = QtWidgets.QPushButton("📈 NCI 2D Plot...")
        self.btn_nci_plot.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_nci_plot.setToolTip(
            "Open interactive 2D Reduced Density Gradient (RDG) vs sign(λ₂)ρ scatter plot"
        )
        self.btn_nci_plot.clicked.connect(self._on_open_nci_plot)

        nci_h_box = QtWidgets.QHBoxLayout()
        nci_h_box.addWidget(self.btn_calc_nci, stretch=2)
        nci_h_box.addWidget(self.btn_nci_plot, stretch=1)
        prop_layout.addLayout(nci_h_box, 3, 0)

        self.btn_calc_alie = QtWidgets.QPushButton("🎯 ALIE Reactive Sites")
        self.btn_calc_alie.setStyleSheet(
            "background-color: #d97706; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_calc_alie.setToolTip(
            "Average Local Ionization Energy (ALIE): Identifies electrophilic attack & radical reaction sites (surface minima)"
        )
        self.btn_calc_alie.clicked.connect(self._on_compute_alie)
        prop_layout.addWidget(self.btn_calc_alie, 3, 1)

        self.btn_calc_chelpg = QtWidgets.QPushButton("🎯 CHELPG Partial Charges")
        self.btn_calc_chelpg.setStyleSheet(
            "background-color: #2563eb; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_calc_chelpg.setToolTip(
            "Fit electrostatic potential to atomic centers (Fast / Accurate)"
        )
        self.btn_calc_chelpg.clicked.connect(self._on_compute_chelpg)
        prop_layout.addWidget(self.btn_calc_chelpg, 4, 0)

        self.btn_multiwfn_suite = QtWidgets.QPushButton("⚡ Multiwfn Suite (Bonds/Fukui/QTAIM/CM5)")
        self.btn_multiwfn_suite.setStyleSheet(
            "background-color: #7c3aed; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_multiwfn_suite.setToolTip(
            "Open full Multiwfn Electronic Structure suite: Mayer/Wiberg bond orders, Conceptual DFT Fukui/Dual descriptors, QTAIM BCPs, CM5/Hirshfeld charges"
        )
        self.btn_multiwfn_suite.clicked.connect(self._on_open_multiwfn_suite)
        prop_layout.addWidget(self.btn_multiwfn_suite, 4, 1)

        self.btn_electron_density = QtWidgets.QPushButton("☁️ Electron Density (ρ)")
        self.btn_electron_density.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_electron_density.setToolTip(
            "Evaluate total electron density ρ(r) on a 3D grid from the loaded Molden wavefunction"
        )
        self.btn_electron_density.clicked.connect(self._on_compute_electron_density)
        prop_layout.addWidget(self.btn_electron_density, 5, 0)

        self.btn_density_colormap = QtWidgets.QPushButton("🌈 Density Color Map (3D)")
        self.btn_density_colormap.setStyleSheet(
            "background-color: #0d9488; color: #ffffff; font-weight: bold; padding: 5px;"
        )
        self.btn_density_colormap.setToolTip(
            "Map total electron density ρ(r) onto a 3D molecular surface (like ESP-mapped density) or a 3D slice plane"
        )
        self.btn_density_colormap.clicked.connect(self._on_compute_density_colormap)
        prop_layout.addWidget(self.btn_density_colormap, 5, 1)

        self.grp_properties.setVisible(False)
        layout.addWidget(self.grp_properties)

        # Info Banner
        self.lbl_info = QtWidgets.QLabel(
            "No volumetric grid loaded. Open a Gaussian .cube or Molden file."
        )
        self.lbl_info.setStyleSheet("color: #94a3b8; font-style: italic;")
        self.lbl_info.setWordWrap(True)
        layout.addWidget(self.lbl_info)

        # Molecular Orbital Picker (for .molden files or multi-MO files)
        self.grp_mo = QtWidgets.QGroupBox("Molecular Orbitals (MO List)")
        mo_layout = QtWidgets.QVBoxLayout(self.grp_mo)
        self.combo_mo = QtWidgets.QComboBox()
        self.combo_mo.currentIndexChanged.connect(self._on_mo_selected)
        mo_layout.addWidget(self.combo_mo)
        self.grp_mo.setVisible(False)
        layout.addWidget(self.grp_mo)

        # Reactive ESP-Mapped Controls Group (GaussView / Multiwfn style live sliders)
        self.grp_esp_mapped = QtWidgets.QGroupBox("🎨 ESP-Mapped Density Controls (Live Reactive)")
        esp_m_layout = QtWidgets.QFormLayout(self.grp_esp_mapped)
        esp_m_layout.setSpacing(6)

        # Colormap Palette
        self.combo_esp_cmap = QtWidgets.QComboBox()
        self.combo_esp_cmap.addItem("bwr_r (Red δ−, White neutral, Blue δ+)", "bwr_r")
        self.combo_esp_cmap.addItem("RdBu (Red δ−, Gray neutral, Dark Blue δ+)", "RdBu")
        self.combo_esp_cmap.addItem("coolwarm_r (Soft Red δ− to Blue δ+)", "coolwarm_r")
        self.combo_esp_cmap.addItem("jet_r (Multiwfn Rainbow Red δ− to Blue δ+)", "jet_r")
        self.combo_esp_cmap.addItem("Spectral (Spectral Red δ− to Violet δ+)", "Spectral")
        self.combo_esp_cmap.currentIndexChanged.connect(self._on_esp_palette_or_range_changed)
        esp_m_layout.addRow("Palette:", self.combo_esp_cmap)

        # Density Isovalue (ρ)
        row_dens = QtWidgets.QHBoxLayout()
        self.slider_esp_dens = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_esp_dens.setRange(1, 100)  # 0.0001 to 0.0100
        self.slider_esp_dens.setValue(10)  # 0.0010
        self.spin_esp_dens = QtWidgets.QDoubleSpinBox()
        self.spin_esp_dens.setRange(0.0001, 0.0500)
        self.spin_esp_dens.setDecimals(4)
        self.spin_esp_dens.setSingleStep(0.0005)
        self.spin_esp_dens.setValue(0.0010)
        self.spin_esp_dens.setSuffix(" a.u.")
        self.slider_esp_dens.valueChanged.connect(
            lambda v: (
                self.spin_esp_dens.blockSignals(True),
                self.spin_esp_dens.setValue(v / 10000.0),
                self.spin_esp_dens.blockSignals(False),
                self._schedule_esp_mapped_recompute(),
            )
        )
        self.spin_esp_dens.valueChanged.connect(
            lambda v: (
                self.slider_esp_dens.blockSignals(True),
                self.slider_esp_dens.setValue(int(round(v * 10000.0))),
                self.slider_esp_dens.blockSignals(False),
                self._schedule_esp_mapped_recompute(),
            )
        )
        row_dens.addWidget(self.slider_esp_dens, stretch=1)
        row_dens.addWidget(self.spin_esp_dens)
        esp_m_layout.addRow("Density Iso (ρ):", row_dens)

        # Color Scale Range (±V_lim)
        self.chk_esp_auto_range = QtWidgets.QCheckBox(
            "Auto-scale potential range ([-V_lim, +V_lim])"
        )
        self.chk_esp_auto_range.setChecked(True)
        self.chk_esp_auto_range.toggled.connect(self._on_esp_palette_or_range_changed)
        esp_m_layout.addRow("Scaling:", self.chk_esp_auto_range)

        row_vlim = QtWidgets.QHBoxLayout()
        self.slider_esp_vlim = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_esp_vlim.setRange(5, 500)  # 0.005 to 0.500
        self.slider_esp_vlim.setValue(50)
        self.slider_esp_vlim.setEnabled(False)
        self.spin_esp_vlim = QtWidgets.QDoubleSpinBox()
        self.spin_esp_vlim.setRange(0.005, 0.500)
        self.spin_esp_vlim.setDecimals(3)
        self.spin_esp_vlim.setSingleStep(0.005)
        self.spin_esp_vlim.setValue(0.050)
        self.spin_esp_vlim.setPrefix("± ")
        self.spin_esp_vlim.setSuffix(" a.u.")
        self.spin_esp_vlim.setEnabled(False)
        self.slider_esp_vlim.valueChanged.connect(
            lambda v: (
                self.spin_esp_vlim.blockSignals(True),
                self.spin_esp_vlim.setValue(v / 1000.0),
                self.spin_esp_vlim.blockSignals(False),
                self._on_esp_palette_or_range_changed(),
            )
        )
        self.spin_esp_vlim.valueChanged.connect(
            lambda v: (
                self.slider_esp_vlim.blockSignals(True),
                self.slider_esp_vlim.setValue(int(round(v * 1000.0))),
                self.slider_esp_vlim.blockSignals(False),
                self._on_esp_palette_or_range_changed(),
            )
        )
        row_vlim.addWidget(self.slider_esp_vlim, stretch=1)
        row_vlim.addWidget(self.spin_esp_vlim)
        esp_m_layout.addRow("Potential Limit:", row_vlim)

        # Box Margin
        row_margin = QtWidgets.QHBoxLayout()
        self.slider_esp_margin = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_esp_margin.setRange(15, 120)  # 1.5 to 12.0
        self.slider_esp_margin.setValue(35)
        self.spin_esp_margin = QtWidgets.QDoubleSpinBox()
        self.spin_esp_margin.setRange(1.5, 12.0)
        self.spin_esp_margin.setDecimals(1)
        self.spin_esp_margin.setSingleStep(0.5)
        self.spin_esp_margin.setValue(3.5)
        self.spin_esp_margin.setSuffix(" a₀")
        self.slider_esp_margin.valueChanged.connect(
            lambda v: (
                self.spin_esp_margin.blockSignals(True),
                self.spin_esp_margin.setValue(v / 10.0),
                self.spin_esp_margin.blockSignals(False),
                self._schedule_esp_mapped_recompute(),
            )
        )
        self.spin_esp_margin.valueChanged.connect(
            lambda v: (
                self.slider_esp_margin.blockSignals(True),
                self.slider_esp_margin.setValue(int(round(v * 10.0))),
                self.slider_esp_margin.blockSignals(False),
                self._schedule_esp_mapped_recompute(),
            )
        )
        row_margin.addWidget(self.slider_esp_margin, stretch=1)
        row_margin.addWidget(self.spin_esp_margin)
        esp_m_layout.addRow("Box Margin:", row_margin)

        # Grid Resolution
        row_pts = QtWidgets.QHBoxLayout()
        self.slider_esp_pts = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_esp_pts.setRange(20, 80)
        self.slider_esp_pts.setValue(35)
        self.spin_esp_pts = QtWidgets.QSpinBox()
        self.spin_esp_pts.setRange(20, 100)
        self.spin_esp_pts.setSingleStep(5)
        self.spin_esp_pts.setValue(35)
        self.spin_esp_pts.setSuffix(" pts")
        self.slider_esp_pts.valueChanged.connect(
            lambda v: (
                self.spin_esp_pts.blockSignals(True),
                self.spin_esp_pts.setValue(v),
                self.spin_esp_pts.blockSignals(False),
                self._schedule_esp_mapped_recompute(),
            )
        )
        self.spin_esp_pts.valueChanged.connect(
            lambda v: (
                self.slider_esp_pts.blockSignals(True),
                self.slider_esp_pts.setValue(v),
                self.slider_esp_pts.blockSignals(False),
                self._schedule_esp_mapped_recompute(),
            )
        )
        row_pts.addWidget(self.slider_esp_pts, stretch=1)
        row_pts.addWidget(self.spin_esp_pts)
        esp_m_layout.addRow("Grid Points:", row_pts)

        self.chk_esp_extrema = QtWidgets.QCheckBox("Surface Extrema (V_min / V_max)")
        self.chk_esp_extrema.setChecked(True)
        self.chk_esp_extrema.toggled.connect(self._schedule_esp_mapped_recompute)
        esp_m_layout.addRow("", self.chk_esp_extrema)

        self.grp_esp_mapped.setVisible(False)
        layout.addWidget(self.grp_esp_mapped)

        # Reactive Density Color Map Controls (3D Molecular Surface or Slice)
        self.grp_dens_cmap = QtWidgets.QGroupBox("🌈 Density Color Map Controls (Live 3D)")
        dc_layout = QtWidgets.QFormLayout(self.grp_dens_cmap)
        dc_layout.setSpacing(6)

        self.combo_dens_cmap = QtWidgets.QComboBox()
        for cmap_lbl, cmap_key in [
            ("viridis (Perceptual Blue-Green-Yellow)", "viridis"),
            ("plasma (Purple-Orange-Yellow)", "plasma"),
            ("inferno (Dark-Red-Yellow)", "inferno"),
            ("magma (Dark-Magenta-Cream)", "magma"),
            ("turbo (High-Contrast Rainbow)", "turbo"),
            ("jet (Classic Multiwfn Rainbow)", "jet"),
            ("coolwarm (Blue-White-Red)", "coolwarm"),
        ]:
            self.combo_dens_cmap.addItem(cmap_lbl, cmap_key)
        self.combo_dens_cmap.currentIndexChanged.connect(self._update_density_colormap_slice)
        dc_layout.addRow("Palette:", self.combo_dens_cmap)

        self.combo_dens_plane = QtWidgets.QComboBox()
        self.combo_dens_plane.addItem("3D Molecular Surface (vdW)", "VDW")
        self.combo_dens_plane.addItem("3D Slice: Auto Plane", "AUTO")
        self.combo_dens_plane.addItem("3D Slice: XY Plane", "XY")
        self.combo_dens_plane.addItem("3D Slice: XZ Plane", "XZ")
        self.combo_dens_plane.addItem("3D Slice: YZ Plane", "YZ")
        self.combo_dens_plane.currentIndexChanged.connect(self._update_density_colormap_slice)
        dc_layout.addRow("Mode / Plane:", self.combo_dens_plane)

        row_doff = QtWidgets.QHBoxLayout()
        self.slider_dens_offset = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_dens_offset.setRange(-100, 100)
        self.slider_dens_offset.setValue(0)
        self.spin_dens_offset = QtWidgets.QDoubleSpinBox()
        self.spin_dens_offset.setRange(-10.0, 10.0)
        self.spin_dens_offset.setDecimals(1)
        self.spin_dens_offset.setSingleStep(0.2)
        self.spin_dens_offset.setValue(0.0)
        self.spin_dens_offset.setSuffix(" Å")
        self.slider_dens_offset.valueChanged.connect(
            lambda v: (
                self.spin_dens_offset.blockSignals(True),
                self.spin_dens_offset.setValue(v / 10.0),
                self.spin_dens_offset.blockSignals(False),
                self._update_density_colormap_slice(),
            )
        )
        self.spin_dens_offset.valueChanged.connect(
            lambda v: (
                self.slider_dens_offset.blockSignals(True),
                self.slider_dens_offset.setValue(int(round(v * 10.0))),
                self.slider_dens_offset.blockSignals(False),
                self._update_density_colormap_slice(),
            )
        )
        row_doff.addWidget(self.slider_dens_offset, stretch=1)
        row_doff.addWidget(self.spin_dens_offset)
        dc_layout.addRow("Slice Offset:", row_doff)

        row_dscale = QtWidgets.QHBoxLayout()
        self.chk_dens_log = QtWidgets.QCheckBox("Log10 Scale (core + valence)")
        self.chk_dens_log.setChecked(False)
        self.chk_dens_log.toggled.connect(self._update_density_colormap_slice)
        row_dscale.addWidget(self.chk_dens_log)
        btn_open_2d_dens = QtWidgets.QPushButton("📈 2D Contour Map...")
        btn_open_2d_dens.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 3px 8px;"
        )
        btn_open_2d_dens.clicked.connect(self._on_open_density_2d)
        row_dscale.addWidget(btn_open_2d_dens)
        dc_layout.addRow("Scale / 2D:", row_dscale)

        self.grp_dens_cmap.setVisible(False)
        layout.addWidget(self.grp_dens_cmap)

        # Isosurface Parameters Group
        grp_params = QtWidgets.QGroupBox("Marching Cubes Isosurface Controls")
        p_layout = QtWidgets.QFormLayout(grp_params)
        p_layout.setSpacing(8)

        # Isovalue Slider & Spinbox (supports both normal MOs and tiny Δρ ~ 1e-6 difference densities)
        self._iso_slider_scale = 1000.0
        row_iso = QtWidgets.QHBoxLayout()
        self.slider_iso = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_iso.setRange(1, 500)  # dynamically rescaled by _iso_slider_scale
        self.slider_iso.setValue(30)  # 0.030 default
        self.slider_iso.valueChanged.connect(self._on_slider_iso_changed)
        row_iso.addWidget(self.slider_iso, stretch=1)

        self.spin_iso = QtWidgets.QDoubleSpinBox()
        self.spin_iso.setRange(1e-7, 100.0)
        self.spin_iso.setDecimals(6)
        self.spin_iso.setSingleStep(0.005)
        self.spin_iso.setValue(0.0300)
        self.spin_iso.valueChanged.connect(self._on_spin_iso_changed)
        row_iso.addWidget(self.spin_iso)
        p_layout.addRow("Isovalue (|ψ|):", row_iso)

        # Opacity Slider
        row_op = QtWidgets.QHBoxLayout()
        self.slider_opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(10, 100)
        self.slider_opacity.setValue(82)
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)
        row_op.addWidget(self.slider_opacity, stretch=1)

        self.lbl_opacity = QtWidgets.QLabel("82%")
        self.lbl_opacity.setFixedWidth(36)
        row_op.addWidget(self.lbl_opacity)
        p_layout.addRow("Surface Opacity:", row_op)

        # Color Customization Buttons
        row_col = QtWidgets.QHBoxLayout()
        self.btn_pos_col = QtWidgets.QPushButton("(+) Lobe Color")
        self.btn_pos_col.setStyleSheet("background-color: #38bdf8; color: #000; font-weight: bold;")
        self.btn_pos_col.clicked.connect(self._on_pick_pos_color)
        row_col.addWidget(self.btn_pos_col)

        self.btn_neg_col = QtWidgets.QPushButton("(-) Lobe Color")
        self.btn_neg_col.setStyleSheet("background-color: #f87171; color: #000; font-weight: bold;")
        self.btn_neg_col.clicked.connect(self._on_pick_neg_color)
        row_col.addWidget(self.btn_neg_col)
        p_layout.addRow("Phase Colors:", row_col)

        # Visibility Checkbox
        self.chk_visible = QtWidgets.QCheckBox("Show Isosurface in 3D Viewport")
        self.chk_visible.setChecked(True)
        self.chk_visible.toggled.connect(self._update_surface)
        p_layout.addRow("Visibility:", self.chk_visible)

        # Multi-Component Dual Overlay Checkbox (Positron + Electron)
        self.chk_overlay_mode = QtWidgets.QCheckBox(
            "Keep Previous Surface (Dual Positron/Electron Overlay)"
        )
        self.chk_overlay_mode.setChecked(False)
        self.chk_overlay_mode.setToolTip(
            "newBRORSEN style: Overlay multiple isosurfaces simultaneously.\n"
            "For example, display the electronic density/orbital lobes and overlay the bound positron density cloud."
        )
        p_layout.addRow("Dual Overlay:", self.chk_overlay_mode)

        # Wavefunction Grid Resolution (Low 30^3 / Medium 40^3 / High 60^3)
        row_grid = QtWidgets.QHBoxLayout()
        self.combo_grid_points = QtWidgets.QComboBox()
        self.combo_grid_points.addItem("Low (30³ — Fast for large molecules)", 30)
        self.combo_grid_points.addItem("Medium (40³ — Standard)", 40)
        self.combo_grid_points.addItem("High (60³ — Publication quality)", 60)
        self.combo_grid_points.setCurrentIndex(1)
        self.combo_grid_points.setToolTip(
            "Select 3D voxel grid resolution (N×N×N) when evaluating orbitals, ESP, ELF, or NCI from a Molden wavefunction"
        )
        self.combo_grid_points.currentIndexChanged.connect(self._on_grid_points_changed)
        row_grid.addWidget(self.combo_grid_points, stretch=1)
        p_layout.addRow("Grid Resolution:", row_grid)

        # Plot Box Size / Margin (Bohr)
        self.spin_box_margin = QtWidgets.QDoubleSpinBox()
        self.spin_box_margin.setRange(1.0, 30.0)
        self.spin_box_margin.setDecimals(1)
        self.spin_box_margin.setSingleStep(0.5)
        self.spin_box_margin.setValue(5.5)
        self.spin_box_margin.setSuffix(" a₀ (Bohr)")
        self.spin_box_margin.setToolTip(
            "Plot box padding beyond the outer atoms (in Bohr). Increase if diffuse orbital lobes or surfaces are clipped at the box boundary."
        )
        self.spin_box_margin.valueChanged.connect(self._on_grid_points_changed)
        p_layout.addRow("Plot Box Size:", self.spin_box_margin)

        # Mesh Visual Quality / Resolution Selector
        row_res = QtWidgets.QHBoxLayout()
        self.combo_mesh_res = QtWidgets.QComboBox()
        self.combo_mesh_res.addItem("Normal (Fast)", 1.0)
        self.combo_mesh_res.addItem("High Resolution (1.5× Grid)", 1.5)
        self.combo_mesh_res.addItem("Ultra-Fine (2.0× Smooth Mesh)", 2.0)
        self.combo_mesh_res.currentIndexChanged.connect(self._update_surface)
        row_res.addWidget(self.combo_mesh_res, stretch=1)
        p_layout.addRow("Mesh Quality:", row_res)

        # Mesh Style (Solid vs Wireframe)
        row_style = QtWidgets.QHBoxLayout()
        self.combo_surface_style = QtWidgets.QComboBox()
        self.combo_surface_style.addItem("Solid Shaded Surface", "Solid")
        self.combo_surface_style.addItem("Wireframe Polygon Mesh", "Wireframe")
        self.combo_surface_style.currentIndexChanged.connect(self._on_surface_style_changed)
        row_style.addWidget(self.combo_surface_style, stretch=1)
        p_layout.addRow("Render Style:", row_style)

        layout.addWidget(grp_params)

        # Stats readout
        self.lbl_stats = QtWidgets.QLabel("")
        is_white = (
            self.parent()
            and getattr(self.parent(), "viewer", None)
            and getattr(self.parent().viewer, "bg_color_mode", "") == "white"
        )
        stats_col = "#047857" if is_white else "#a7f3d0"
        self.lbl_stats.setStyleSheet(
            f"font-family: monospace; color: {stats_col}; font-size: 11px;"
        )
        layout.addWidget(self.lbl_stats)

        # Background Calculation Progress Bar
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 2px;
                background-color: #334155;
            }
            QProgressBar::chunk {
                background-color: #38bdf8;
                border-radius: 2px;
            }
        """)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        layout.addStretch()

        # Bottom Buttons
        btn_box = QtWidgets.QHBoxLayout()
        btn_clear = QtWidgets.QPushButton("Clear Surface")
        btn_clear.clicked.connect(self._on_clear_surface)
        btn_box.addWidget(btn_clear)

        self.btn_undo_surf = QtWidgets.QPushButton("↩️ Undo Surface")
        self.btn_undo_surf.setToolTip("Revert to the previous multi-surface overlay snapshot")
        self.btn_undo_surf.setEnabled(False)
        self.btn_undo_surf.clicked.connect(self._on_undo_surface)
        btn_box.addWidget(self.btn_undo_surf)

        self.btn_redo_surf = QtWidgets.QPushButton("↪️ Redo Surface")
        self.btn_redo_surf.setToolTip("Restore the undone surface overlay snapshot")
        self.btn_redo_surf.setEnabled(False)
        self.btn_redo_surf.clicked.connect(self._on_redo_surface)
        btn_box.addWidget(self.btn_redo_surf)

        btn_box.addStretch()
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_box.addWidget(btn_close)
        layout.addLayout(btn_box)

    def _on_open_cube(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Gaussian Volumetric Cube File",
            "",
            "Gaussian Cube Files (*.cube);;All Files (*)",
        )
        if not path:
            return
        self.load_cube_path(path)

    def _apply_cube_data(self, vol: VolumetricData, path: str):
        """Configure UI state and render loaded volumetric data."""
        self._last_cube_path = path
        self.current_vol_data = vol
        self.current_molden_data = None
        self.current_molden_path = None
        self.current_lmo_orbitals = None
        self.grp_mo.setVisible(False)

        # Auto-scale isovalue based on grid magnitude (handles small Δρ difference cubes down to 1e-7)
        g_abs = np.abs(vol.grid_data)
        max_val = float(np.max(g_abs)) if g_abs.size else 0.0
        if max_val > 0.0 and max_val < 0.01:
            self._configure_iso_controls_for_max(max_val, frac=0.20)
        else:
            sugg_iso = (
                max(0.005, min(0.1, float(np.percentile(g_abs[g_abs > 1e-4], 85))))
                if np.any(g_abs > 1e-4)
                else 0.03
            )
            self._configure_iso_controls_for_max(max(max_val, sugg_iso * 2.0), target_iso=sugg_iso)

        self.lbl_info.setText(
            f"<b>{vol.title or 'Cube File'}</b>: {vol.voxels_x}×{vol.voxels_y}×{vol.voxels_z} grid "
            f"({vol.symbols and len(vol.symbols)} atoms). Min: {float(np.min(vol.grid_data)):.4f}, Max: {max_val:.4f}"
        )

        # Prompt to load coordinates if molecular viewer is empty
        if self.viewer and len(self.viewer.coords) == 0 and len(vol.symbols) > 0:
            self.load_molecule_requested.emit(vol.symbols, vol.atom_coords)

        self._update_surface()

    def load_cube_path(self, path: str, synchronous: bool = False):
        """Load and display a Gaussian .cube volumetric file in the background."""
        from .workers import SYNCHRONOUS

        if synchronous or SYNCHRONOUS:
            try:
                vol = parse_cube_file(path)
                self._apply_cube_data(vol, path)
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Cube Parse Error", f"Failed to load {path}:\n{e}"
                )
            return

        if hasattr(self, "progress_bar"):
            self.progress_bar.setVisible(True)
        self.lbl_stats.setText(f"Loading cube file '{os.path.basename(path)}' in background...")

        def on_loaded(vol, p):
            if hasattr(self, "progress_bar"):
                self.progress_bar.setVisible(False)
            self._apply_cube_data(vol, p)

        def on_failed(err):
            if hasattr(self, "progress_bar"):
                self.progress_bar.setVisible(False)
            self.lbl_stats.setText(f"Failed to load cube: {err}")
            QtWidgets.QMessageBox.warning(
                self, "Cube Parse Error", f"Failed to load {path}:\n{err}"
            )

        self._cube_loader = _CubeLoaderThread(path, self)
        self._cube_loader.loaded.connect(on_loaded)
        self._cube_loader.failed.connect(on_failed)
        self._cube_loader.start()

    def _on_grid_arithmetic(self):
        """Perform multi-grid linear combination (Σ c_i ρ_i) or product across 2, 3, or more .cube files."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Multi-Cube Volumetric Grid Arithmetic (Σ cᵢ ρᵢ)")
        dlg.resize(620, 380)
        vbox = QtWidgets.QVBoxLayout(dlg)

        info = QtWidgets.QLabel(
            "Combine any number of matching <b>.cube</b> grids with custom weights "
            "(e.g. <b>+1·ρ<sub>AB</sub> − 1·ρ<sub>A</sub> − 1·ρ<sub>B</sub></b> for interaction density)."
        )
        info.setWordWrap(True)
        vbox.addWidget(info)

        # Quick Presets Row
        preset_row = QtWidgets.QHBoxLayout()
        preset_row.addWidget(QtWidgets.QLabel("<b>Presets:</b>"))
        btn_p_ab = QtWidgets.QPushButton("A − B")
        btn_p_3 = QtWidgets.QPushButton("AB − A − B (3 cubes)")
        btn_p_sum = QtWidgets.QPushButton("A + B + C")
        btn_add_row = QtWidgets.QPushButton("➕ Add Cube")
        btn_add_row.setStyleSheet("background-color: #0284c7; color: #ffffff; font-weight: bold;")
        preset_row.addWidget(btn_p_ab)
        preset_row.addWidget(btn_p_3)
        preset_row.addWidget(btn_p_sum)
        preset_row.addStretch()
        preset_row.addWidget(btn_add_row)
        vbox.addLayout(preset_row)

        # Dynamic table of (Coeff, Cube File Path, Browse, Remove)
        table = QtWidgets.QTableWidget(0, 4)
        table.setHorizontalHeaderLabels(["Weight (cᵢ)", "Cube File (.cube)", "", ""])
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        table.verticalHeader().setVisible(False)
        vbox.addWidget(table, stretch=1)

        def _add_cube_row(coeff: float = 1.0, path: str = ""):
            r = table.rowCount()
            table.insertRow(r)
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(-100.0, 100.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.5)
            spin.setValue(coeff)
            table.setCellWidget(r, 0, spin)

            edit = QtWidgets.QLineEdit(path)
            edit.setPlaceholderText("Select .cube file...")
            table.setCellWidget(r, 1, edit)

            btn_br = QtWidgets.QPushButton("Browse...")

            def _browse(_checked=False, ed=edit):
                p, _ = QtWidgets.QFileDialog.getOpenFileName(
                    dlg, "Select Volumetric Grid (.cube)", "", "Cube Files (*.cube);;All Files (*)"
                )
                if p:
                    ed.setText(p)

            btn_br.clicked.connect(_browse)
            table.setCellWidget(r, 2, btn_br)

            btn_rm = QtWidgets.QPushButton("✕")
            btn_rm.setFixedWidth(28)
            btn_rm.setToolTip("Remove this cube row")

            def _remove(_checked=False, b=btn_rm):
                if table.rowCount() <= 2:
                    return
                for row_idx in range(table.rowCount()):
                    if table.cellWidget(row_idx, 3) is b:
                        table.removeRow(row_idx)
                        break

            btn_rm.clicked.connect(_remove)
            table.setCellWidget(r, 3, btn_rm)

        def _apply_preset(weights: List[float]):
            existing_paths = [
                table.cellWidget(r, 1).text().strip()
                for r in range(table.rowCount())
                if table.cellWidget(r, 1) is not None
            ]
            table.setRowCount(0)
            for idx, w in enumerate(weights):
                p = existing_paths[idx] if idx < len(existing_paths) else ""
                _add_cube_row(w, p)

        btn_add_row.clicked.connect(lambda: _add_cube_row(-1.0, ""))
        btn_p_ab.clicked.connect(lambda: _apply_preset([1.0, -1.0]))
        btn_p_3.clicked.connect(lambda: _apply_preset([1.0, -1.0, -1.0]))
        btn_p_sum.clicked.connect(lambda: _apply_preset([1.0, 1.0, 1.0]))

        # Seed with 2 default rows (A - B)
        first_path = getattr(self, "_last_cube_path", "") or ""
        _add_cube_row(1.0, first_path)
        _add_cube_row(-1.0, "")

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.addWidget(QtWidgets.QLabel("<b>Operation Mode:</b>"))
        combo_mode = QtWidgets.QComboBox()
        combo_mode.addItem(
            "Linear Combination (Σ cᵢ · ρᵢ)  [Sum / Difference / Interaction Density]", "linear"
        )
        combo_mode.addItem("Product (Π cᵢ · ρᵢ)", "product")
        mode_row.addWidget(combo_mode, stretch=1)
        vbox.addLayout(mode_row)

        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        vbox.addWidget(btns)

        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        entries: List[Tuple[str, float]] = []
        for r in range(table.rowCount()):
            spin = table.cellWidget(r, 0)
            edit = table.cellWidget(r, 1)
            p = edit.text().strip() if edit is not None else ""
            c = float(spin.value()) if spin is not None else 1.0
            if not p or not os.path.isfile(p):
                QtWidgets.QMessageBox.warning(
                    self, "Invalid Files", f"Row {r + 1} does not point to a valid .cube file."
                )
                return
            entries.append((p, c))

        if len(entries) < 2:
            QtWidgets.QMessageBox.warning(
                self, "Grid Arithmetic", "At least 2 .cube files are required."
            )
            return

        try:
            grids_and_coeffs = [(parse_cube_file(p), c) for p, c in entries]
            mode = combo_mode.currentData() or "linear"
            diff_vol = compute_grid_linear_combination(grids_and_coeffs, mode=mode)

            self.current_vol_data = diff_vol
            self.current_molden_data = None
            self.current_molden_path = None
            self.current_lmo_orbitals = None
            self.grp_mo.setVisible(False)

            max_val = float(np.max(np.abs(diff_vol.grid_data)))
            sugg_iso = self._configure_iso_controls_for_max(max_val, frac=0.20)
            self.lbl_info.setText(
                f"<b>{diff_vol.title}</b>: {diff_vol.voxels_x}×{diff_vol.voxels_y}×{diff_vol.voxels_z} grid. "
                f"Min: {float(np.min(diff_vol.grid_data)):.4e}, Max: {float(np.max(diff_vol.grid_data)):.4e}"
            )
            if self.viewer and len(self.viewer.coords) == 0 and len(diff_vol.symbols) > 0:
                self.load_molecule_requested.emit(diff_vol.symbols, diff_vol.atom_coords)
            self._update_surface()
            QtWidgets.QMessageBox.information(
                self,
                "Grid Calculation Complete",
                f"Combined {len(entries)} grids ({mode}) successfully!\n\n"
                f"Min value: {float(np.min(diff_vol.grid_data)):.4e}\n"
                f"Max value: {float(np.max(diff_vol.grid_data)):.4e}\n"
                f"Auto-selected Isovalue: {sugg_iso:.4e}\n"
                "The 3D isosurface has been updated in the viewport.",
            )
        except Exception as err:
            QtWidgets.QMessageBox.critical(self, "Grid Calculation Error", str(err))

    def _on_export_current_cube(self):
        """Export the currently evaluated volumetric grid data to a standard Gaussian .cube file."""
        if self.current_vol_data is None:
            QtWidgets.QMessageBox.information(
                self,
                "Export Cube",
                "No active volumetric grid to export. Please load or evaluate an orbital or density surface first.",
            )
            return

        default_name = "volumetric_grid.cube"
        if getattr(self.current_vol_data, "title", None):
            safe_title = re.sub(r"[^A-Za-z0-9_]", "_", self.current_vol_data.title)
            default_name = f"{safe_title}.cube"

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Gaussian Cube File", default_name, "Cube Files (*.cube);;All Files (*)"
        )
        if not path:
            return

        try:
            write_cube_file(path, self.current_vol_data)
            QtWidgets.QMessageBox.information(
                self,
                "Cube Exported",
                f"Successfully exported 3D grid ({self.current_vol_data.voxels_x}×{self.current_vol_data.voxels_y}×{self.current_vol_data.voxels_z}) to:\n{path}",
            )
        except Exception as err:
            QtWidgets.QMessageBox.critical(
                self, "Export Failed", f"Could not write cube file:\n{err}"
            )

    def _get_default_molden_dir_or_file(self) -> str:
        """Return the most recently generated/used Molden file or directory so it is pre-selected in the file dialog."""
        if self.current_molden_path and os.path.isfile(self.current_molden_path):
            return self.current_molden_path
        p = self.parent()
        if p is not None:
            last_res = getattr(p, "_last_calculation_results", {})
            if last_res.get("molden_file") and os.path.isfile(last_res["molden_file"]):
                return last_res["molden_file"]
            active_m = getattr(p, "_active_molden_path", None)
            if active_m and os.path.isfile(active_m):
                return active_m
            last_log = getattr(p, "_last_loaded_qm_log_path", None)
            if last_log and os.path.isfile(last_log):
                stem = os.path.splitext(last_log)[0]
                for ext in (".molden.input", ".molden", "_electrons.molden"):
                    if os.path.isfile(stem + ext):
                        return stem + ext
                return os.path.dirname(last_log)
            if hasattr(p, "_last_dir"):
                d = p._last_dir()
                if d and os.path.isdir(d):
                    return d
        return os.path.abspath(".")

    def _on_open_molden(self):
        start_target = self._get_default_molden_dir_or_file()
        dlg = QtWidgets.QFileDialog(
            self,
            "Open Molden / ORCA Wavefunction File",
            os.path.dirname(start_target) if os.path.isfile(start_target) else start_target,
            "Molden & ORCA Wavefunction Files (*.molden.input *.molden *.molf *.gbw);;All Files (*)",
        )
        dlg.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
        dlg.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog, True)
        # Sort by modification time (newest calculation first) so the latest ORCA run is at the top
        for proxy in dlg.findChildren(QtCore.QSortFilterProxyModel):
            proxy.sort(3, QtCore.Qt.SortOrder.DescendingOrder)
        if os.path.isfile(start_target):
            dlg.selectFile(start_target)

        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        selected = dlg.selectedFiles()
        if not selected:
            return
        self.load_molden_path(selected[0])

    def _convert_fchk_to_molden(self, fchk_path: str) -> Optional[str]:
        """Convert Gaussian Formatted Checkpoint (.fchk / .fch) to .molden via cclib if available."""
        stem = os.path.splitext(os.path.abspath(fchk_path))[0]
        molden_cand = f"{stem}.fchk.molden"
        if (
            os.path.isfile(molden_cand)
            and os.path.getmtime(molden_cand) >= os.path.getmtime(fchk_path) - 2.0
        ):
            return molden_cand
        try:
            import cclib

            p = cclib.io.ccopen(fchk_path)
            data = p.parse()
            if data is not None:
                m_str = cclib.io.moldenwriter.MOLDEN(data).generate_repr()
                if m_str and len(m_str) > 50:
                    with open(molden_cand, "w", encoding="utf-8") as f:
                        f.write(m_str)
                    return molden_cand
        except Exception as e:
            log.debug("cclib fchk conversion to Molden skipped: %s", e)
        return None

    def _convert_gbw_to_molden(self, gbw_path: str) -> Optional[str]:
        """Convert an ORCA .gbw file to .molden.input using orca_2mkl (or return existing .molden.input if newer)."""
        import shutil
        import subprocess

        from .qm_detect import detect_qm_executable

        stem = os.path.splitext(os.path.abspath(gbw_path))[0]
        molden_inp = f"{stem}.molden.input"
        molden_std = f"{stem}.molden"

        # If .molden.input already exists and is at least as new as the .gbw, use it directly
        if (
            os.path.isfile(molden_inp)
            and os.path.getmtime(molden_inp) >= os.path.getmtime(gbw_path) - 2.0
        ):
            return molden_inp
        if (
            os.path.isfile(molden_std)
            and os.path.getmtime(molden_std) >= os.path.getmtime(gbw_path) - 2.0
        ):
            return molden_std

        info = detect_qm_executable("orca")
        orca_bin = (
            info.resolved_path.split()[0]
            if (info.found and info.resolved_path)
            else (shutil.which("orca") or "")
        )
        resolved_orca = shutil.which(orca_bin) or (orca_bin if os.path.isabs(orca_bin) else "")
        orca_dir = os.path.dirname(resolved_orca) if resolved_orca else ""
        orca_2mkl = (os.path.join(orca_dir, "orca_2mkl") if orca_dir else None) or shutil.which(
            "orca_2mkl"
        )

        if not orca_2mkl or not os.path.isfile(orca_2mkl):
            QtWidgets.QMessageBox.warning(
                self,
                "orca_2mkl Not Found",
                f"Cannot convert '{os.path.basename(gbw_path)}' because 'orca_2mkl' was not found alongside ORCA.\n"
                "Please configure your ORCA executable path under File → Configure QM Engines & Routes.",
            )
            return None

        try:
            subprocess.run(
                [orca_2mkl, os.path.basename(stem), "-molden"],
                cwd=os.path.dirname(stem),
                capture_output=True,
                timeout=30,
            )
            if os.path.isfile(molden_inp):
                if not os.path.isfile(molden_std):
                    shutil.copy2(molden_inp, molden_std)
                return molden_inp
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "orca_2mkl Error", f"Failed to convert .gbw to Molden format:\n{e}"
            )
        return None

    def load_molden_path(self, path: str):
        # If user opened an .fchk file, attempt automatic conversion to .molden
        if path.lower().endswith((".fchk", ".fch")):
            converted_fchk = self._convert_fchk_to_molden(path)
            if converted_fchk:
                path = converted_fchk
        # If the user selected an ORCA binary wavefunction (.gbw), convert it on the fly via orca_2mkl
        elif path.lower().endswith(".gbw"):
            converted = self._convert_gbw_to_molden(path)
            if not converted:
                return
            path = converted

        def _parse():
            m = parse_molden_file(path)
            return m

        def _on_parsed(m):
            self.current_molden_data = m
            self.current_molden_path = path
            self.current_lmo_orbitals = None
            if len(m.symbols) > 0:
                self.load_molecule_requested.emit(m.symbols, m.coords)

            self.combo_mo.blockSignals(True)
            self.combo_mo.clear()
            for idx, mo in enumerate(m.orbitals):
                occ_tag = f"Occ={mo.occupancy:.1f}" if mo.occupancy > 0 else "Virtual"
                self.combo_mo.addItem(
                    f"MO #{idx + 1} ({mo.sym}): E={mo.energy:.4f} a.u. [{occ_tag}]", idx
                )
            self.combo_mo.blockSignals(False)

            if m.orbitals:
                self.grp_mo.setVisible(True)
                self.grp_properties.setVisible(True)
                self.lbl_info.setText(
                    f"<b>{m.title}</b>: Loaded {len(m.symbols)} atoms and {len(m.orbitals)} Molecular Orbitals from Molden file."
                )
                # Automatically evaluate HOMO or first orbital
                homo_idx = 0
                for i_orb, mo in enumerate(m.orbitals):
                    if mo.occupancy > 0.05:
                        homo_idx = i_orb
                self.combo_mo.setCurrentIndex(homo_idx)
                self._on_mo_selected(homo_idx)
            else:
                self.grp_mo.setVisible(False)
                self.grp_properties.setVisible(False)
                self.lbl_info.setText(
                    f"Loaded {len(m.symbols)} atoms from Molden file (no MO section found)."
                )

        def _on_error(err):
            QtWidgets.QMessageBox.critical(self, "Error Loading Molden File", str(err))

        run_in_background(
            self,
            "Loading Molden File",
            f"Parsing {os.path.basename(path)}...",
            _parse,
            _on_parsed,
            _on_error,
        )

    def _get_grid_pts(self, default: int = 40) -> int:
        if hasattr(self, "combo_grid_points"):
            return int(self.combo_grid_points.currentData() or default)
        return default

    def _get_box_margin(self, default: float = 5.5) -> float:
        if hasattr(self, "spin_box_margin"):
            return float(self.spin_box_margin.value())
        return default

    def _warn_pyscf_or_failure(self, title: str, fallback_msg: str) -> None:
        """Show an actionable PySCF installation message when pyscf is absent, else fallback_msg."""
        import importlib.util

        if importlib.util.find_spec("pyscf") is None:
            from .multiwfn_analysis import PYSCF_MISSING_MESSAGE

            QtWidgets.QMessageBox.warning(self, "PySCF Required", PYSCF_MISSING_MESSAGE)
        else:
            QtWidgets.QMessageBox.warning(self, title, fallback_msg)

    def _on_grid_points_changed(self):
        if self.current_molden_path and self.grp_mo.isVisible():
            self._on_mo_selected(self.combo_mo.currentIndex())

    def _on_compute_esp(self):
        """Compute Molecular Electrostatic Potential (ESP) 3D grid and display isosurfaces."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "ESP Calculation", "Please load a .molden file first."
            )
            return

        n_pts = self._get_grid_pts(40)
        margin_b = max(5.5, self._get_box_margin(5.5))

        def _compute():
            return compute_molden_esp_grid(
                self.current_molden_path, nx=n_pts, ny=n_pts, nz=n_pts, margin_bohr=margin_b
            )

        def _on_done(esp_vol):
            if esp_vol is None:
                self._warn_pyscf_or_failure(
                    "ESP Calculation", "Could not calculate ESP from current Molden file."
                )
                return

            self.current_vol_data = esp_vol
            # Set chemical ESP lobe colors: Blue (+V electrophilic) and Red (-V nucleophilic)
            self.pos_color = (0.15, 0.50, 0.98)  # Vibrant Sky Blue (+V)
            self.neg_color = (0.95, 0.15, 0.15)  # Vibrant Crimson Red (-V)
            self.btn_pos_col.setStyleSheet(
                "background-color: #2563eb; color: #ffffff; font-weight: bold;"
            )
            self.btn_neg_col.setStyleSheet(
                "background-color: #dc2626; color: #ffffff; font-weight: bold;"
            )

            # Auto-scale suggested isovalue based on ESP range
            esp_data = esp_vol.grid_data
            min_v = float(np.min(esp_data))
            max_v = float(np.max(esp_data))

            # Choose sensible default isovalue within the grid's range
            if min_v < 0 < max_v:
                sugg_iso = min(abs(min_v), abs(max_v)) * 0.35
            elif min_v >= 0:
                sugg_iso = min_v + (max_v - min_v) * 0.25
            else:
                sugg_iso = max_v - (max_v - min_v) * 0.25

            sugg_iso = float(np.clip(sugg_iso, 0.001, 10.0))

            # Expand range for ESP
            self.spin_iso.setRange(-50.0, 50.0)
            self.slider_iso.setRange(1, 2000)

            self.spin_iso.blockSignals(True)
            self.spin_iso.setValue(sugg_iso)
            self.spin_iso.blockSignals(False)
            self.slider_iso.blockSignals(True)
            self.slider_iso.setValue(int(round(sugg_iso * 1000.0)))
            self.slider_iso.blockSignals(False)

            self.lbl_info.setText(
                f"<b>{esp_vol.title}</b>: Evaluated exact ESP grid ({esp_vol.voxels_x}×{esp_vol.voxels_y}×{esp_vol.voxels_z}). "
                f"<span style='color: #2563eb;'>Positive (+V) = Blue</span>, <span style='color: #dc2626;'>Negative (-V) = Red</span>. "
                f"Min: {min_v:.4f} a.u., Max: {max_v:.4f} a.u."
            )
            self._update_surface()

        def _on_error(e):
            if isinstance(e, ImportError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "PySCF Required",
                    f"Computing Electrostatic Potential (ESP) requires the 'pyscf' package:\n\n{e}\n\n"
                    "Install it with:  pip install pyscf  (or: pip install .[qm])",
                )
            else:
                QtWidgets.QMessageBox.critical(
                    self, "ESP Calculation Error", f"Failed to compute ESP:\n{e}"
                )

        run_in_background(
            self,
            "ESP Calculation",
            "Evaluating exact molecular electrostatic potential integrals (PySCF)...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_compute_electron_density(self):
        """Compute total electron density ρ(r) 3D grid from the loaded Molden file and display isosurface."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "Electron Density", "Please load a .molden file first."
            )
            return

        n_pts = self._get_grid_pts(40)
        margin_b = self._get_box_margin(5.5)

        def _compute():
            return compute_molden_electron_density_grid(
                self.current_molden_path, nx=n_pts, ny=n_pts, nz=n_pts, margin_bohr=margin_b
            )

        def _on_done(dens_vol):
            if dens_vol is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Electron Density",
                    "Could not calculate electron density from current Molden file.",
                )
                return

            self.current_vol_data = dens_vol
            max_val = float(np.max(dens_vol.grid_data))
            is_pos = "positron" in os.path.basename(self.current_molden_path).lower()
            if is_pos:
                sugg_iso = 0.001 if max_val > 0.0015 else max(0.0001, round(max_val * 0.25, 5))
                self.pos_color = (0.95, 0.72, 0.12)
            else:
                sugg_iso = 0.02 if max_val > 0.025 else max(0.0005, round(max_val * 0.25, 4))

            self.spin_iso.blockSignals(True)
            self.spin_iso.setMaximum(max(1.0, round(max_val * 1.1, 3)))
            self.spin_iso.setValue(sugg_iso)
            self.spin_iso.blockSignals(False)
            self.slider_iso.blockSignals(True)
            self.slider_iso.setMaximum(max(100, int(round(max_val * 1100.0))))
            self.slider_iso.setValue(max(1, int(round(sugg_iso * 1000.0))))
            self.slider_iso.blockSignals(False)

            dx = float(np.linalg.norm(dens_vol.step_x)) * 1.8897259886
            dy = float(np.linalg.norm(dens_vol.step_y)) * 1.8897259886
            dz = float(np.linalg.norm(dens_vol.step_z)) * 1.8897259886
            n_elec = float(np.sum(dens_vol.grid_data)) * dx * dy * dz

            self.lbl_info.setText(
                f"<b>{dens_vol.title}</b>: Evaluated electron density grid "
                f"({dens_vol.voxels_x}×{dens_vol.voxels_y}×{dens_vol.voxels_z}). "
                f"Max ρ: {max_val:.4f} e/a₀³, ∫ρ dV ≈ {n_elec:.2f} e⁻"
            )
            if hasattr(self, "grp_dens_cmap"):
                self.grp_dens_cmap.setVisible(True)
            self._update_surface()

        def _on_error(e):
            QtWidgets.QMessageBox.critical(
                self, "Electron Density Error", f"Failed to compute electron density:\n{e}"
            )

        run_in_background(
            self,
            "Electron Density",
            "Evaluating total electron density ρ(r) on 3D grid...",
            _compute,
            _on_done,
            _on_error,
        )

    def _update_density_colormap_slice(self):
        """Render or live-update the 3D color-mapped density surface (vdW) or slice plane."""
        if self.current_vol_data is None:
            return
        cmap_name = self.combo_dens_cmap.currentData() or "viridis"
        plane = self.combo_dens_plane.currentData() or "VDW"
        offset = float(self.spin_dens_offset.value())
        log_scale = self.chk_dens_log.isChecked()
        if plane == "VDW":
            mesh = build_density_mapped_vdw_mesh(
                self.current_vol_data,
                vdw_scale=max(0.5, 0.85 + 0.05 * offset),
                colormap_name=cmap_name,
                log_scale=log_scale,
            )
        else:
            mesh = build_density_colormap_slice_mesh(
                self.current_vol_data,
                plane=plane,
                offset_angstrom=offset,
                colormap_name=cmap_name,
                log_scale=log_scale,
            )
        opacity = self.slider_opacity.value() / 100.0
        self.surface_updated.emit([mesh], opacity)
        if hasattr(self, "grp_esp_mapped"):
            self.grp_esp_mapped.setVisible(False)
        self.grp_dens_cmap.setVisible(True)
        vmin, vmax = mesh.esp_range or (0.0, 1.0)
        self.lbl_stats.setText(
            f"Density Color Map ({cmap_name}, {plane} @ {offset:+.1f} Å): range [{vmin:.2g}, {vmax:.2g}]"
        )

    def _on_compute_density_colormap(self):
        """Plot total electron density ρ(r) as a 3D color-mapped slice (auto-computing from Molden if needed)."""
        if self.current_vol_data is not None and not getattr(
            self.current_vol_data, "is_orbital", False
        ):
            self._update_density_colormap_slice()
            return
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "Density Color Map", "Please load a .molden or .cube file first."
            )
            return

        n_pts = self._get_grid_pts(40)
        margin_b = self._get_box_margin(5.5)

        def _compute():
            return compute_molden_electron_density_grid(
                self.current_molden_path, nx=n_pts, ny=n_pts, nz=n_pts, margin_bohr=margin_b
            )

        def _on_done(dens_vol):
            if dens_vol is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Density Color Map",
                    "Could not calculate electron density from current Molden file.",
                )
                return
            self.current_vol_data = dens_vol
            self._update_density_colormap_slice()

        def _on_error(e):
            QtWidgets.QMessageBox.critical(
                self, "Density Color Map Error", f"Failed to compute density:\n{e}"
            )

        run_in_background(
            self,
            "Density Color Map",
            "Evaluating electron density ρ(r) for 3D color map...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_open_density_2d(self):
        """Open the 2D Slicer pre-selected to Electron Density (ρ) color contour map."""
        if not self.current_molden_path and not self.current_vol_data:
            return
        try:
            dlg = ESP2DContourDialog(
                self,
                molden_path=self.current_molden_path,
                vol_data=self.current_vol_data,
                initial_property="RHO",
            )
            dlg.exec()
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "2D Density Map Error", f"Could not launch 2D Density Map:\n{e}"
            )

    def _on_compute_spin_density(self):
        """Compute open-shell spin density 3D grid and display isosurfaces."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "Spin Density", "Please load a .molden file first."
            )
            return

        n_pts = self._get_grid_pts(40)

        def _compute():
            return compute_molden_spin_density_grid(
                self.current_molden_path, nx=n_pts, ny=n_pts, nz=n_pts
            )

        def _on_done(spin_vol):
            if spin_vol is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Spin Density",
                    "Could not calculate spin density from current Molden file.",
                )
                return

            self.current_vol_data = spin_vol
            # Set default isovalue for spin density
            self.spin_iso.blockSignals(True)
            self.spin_iso.setValue(0.005)
            self.spin_iso.blockSignals(False)
            self.slider_iso.blockSignals(True)
            self.slider_iso.setValue(5)
            self.slider_iso.blockSignals(False)

            self.lbl_info.setText(
                f"<b>{spin_vol.title}</b>: Evaluated exact spin density grid ({spin_vol.voxels_x}×{spin_vol.voxels_y}×{spin_vol.voxels_z}). "
                f"Min: {float(np.min(spin_vol.grid_data)):.5f}, Max: {float(np.max(spin_vol.grid_data)):.5f}"
            )
            self._update_surface()

        def _on_error(e):
            if isinstance(e, ImportError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "PySCF Required",
                    f"Computing Spin Density requires the 'pyscf' package:\n\n{e}\n\n"
                    "Install it with:  pip install pyscf  (or: pip install .[qm])",
                )
            else:
                QtWidgets.QMessageBox.critical(
                    self, "Spin Density Error", f"Failed to compute spin density:\n{e}"
                )

        run_in_background(
            self,
            "Spin Density",
            "Evaluating spin density grid (PySCF)...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_surface_style_changed(self):
        style = self.combo_surface_style.currentData() or "Solid"
        if self.viewer:
            self.viewer.surface_mesh_style = style
            self.viewer.update()

    def _schedule_esp_mapped_recompute(self, delay_ms: int = 250):
        """Debounce reactive changes to density isovalue, margin, or resolution."""
        if (
            not self.current_molden_path
            or not hasattr(self, "grp_esp_mapped")
            or not self.grp_esp_mapped.isVisible()
        ):
            return
        if self._esp_mapped_debounce_timer is None:
            self._esp_mapped_debounce_timer = QtCore.QTimer(self)
            self._esp_mapped_debounce_timer.setSingleShot(True)
            self._esp_mapped_debounce_timer.timeout.connect(self._recompute_esp_mapped_density)
        self._esp_mapped_debounce_timer.start(delay_ms)

    def _on_esp_palette_or_range_changed(self):
        """Instant (<5ms) recoloring when colormap palette or manual potential range changes."""
        auto_range = self.chk_esp_auto_range.isChecked()
        self.slider_esp_vlim.setEnabled(not auto_range)
        self.spin_esp_vlim.setEnabled(not auto_range)

        mesh = self._cached_esp_mapped_mesh
        if mesh is None or not hasattr(mesh, "surface_values") or mesh.surface_values is None:
            self._schedule_esp_mapped_recompute(delay_ms=50)
            return

        # Instant recolor of cached vertices
        cmap_name = self.combo_esp_cmap.currentData() or "bwr_r"
        v_esp_verts = mesh.surface_values

        if auto_range:
            abs_vals = np.abs(v_esp_verts)
            max_abs = float(np.percentile(abs_vals, 98.0)) if len(abs_vals) > 0 else 0.05
            lim = max(0.008, round(max_abs * 1.05, 3))
            eff_esp_min = -lim
            eff_esp_max = lim
        else:
            val_lim = float(self.spin_esp_vlim.value())
            eff_esp_min = -val_lim
            eff_esp_max = val_lim

        denom = max(1e-6, (eff_esp_max - eff_esp_min))
        norm_val = np.clip((v_esp_verts - eff_esp_min) / denom, 0.0, 1.0)

        import matplotlib as mpl

        try:
            cmap = mpl.colormaps.get(cmap_name, mpl.colormaps["bwr_r"])
            rgba = cmap(norm_val)
            colors = rgba[:, :3].astype(np.float32)
        except Exception:
            colors = np.empty((len(v_esp_verts), 3), dtype=np.float32)
            mask_low = norm_val < 0.5
            t_low = (norm_val[mask_low] / 0.5)[:, None]
            c_red = np.array([0.95, 0.15, 0.15], dtype=np.float32)
            c_mid = np.array([0.95, 0.95, 0.95], dtype=np.float32)
            c_blue = np.array([0.15, 0.50, 0.98], dtype=np.float32)
            colors[mask_low] = (1.0 - t_low) * c_red + t_low * c_mid
            t_high = ((norm_val[~mask_low] - 0.5) / 0.5)[:, None]
            colors[~mask_low] = (1.0 - t_high) * c_mid + t_high * c_blue

        mesh.vertex_colors = colors
        mesh.esp_range = (eff_esp_min, eff_esp_max)
        mesh.colormap_name = cmap_name

        opacity = (
            float(self.slider_opacity.value() if hasattr(self, "slider_opacity") else 85) / 100.0
        )
        self.surface_updated.emit([mesh], opacity)
        r_str = f"Range: [{eff_esp_min:+.3f}, {eff_esp_max:+.3f}] a.u."
        self.lbl_stats.setText(
            f"Instant recolor ({cmap_name}): {len(mesh.faces):,} triangles. {r_str}"
        )

    def _on_compute_esp_mapped_density(self):
        """Show reactive ESP-mapped controls and trigger calculation immediately without modal prompt."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "ESP-Mapped Density", "Please load a .molden file first."
            )
            return

        if hasattr(self, "grp_esp_mapped"):
            self.grp_esp_mapped.setVisible(True)

        self._recompute_esp_mapped_density()

    def _recompute_esp_mapped_density(self):
        """Evaluate ESP-mapped electron density isosurface reactively."""
        if not self.current_molden_path:
            return

        cmap_clean = (
            self.combo_esp_cmap.currentData() if hasattr(self, "combo_esp_cmap") else "bwr_r"
        )
        dens_iso = float(self.spin_esp_dens.value()) if hasattr(self, "spin_esp_dens") else 0.001
        selected_margin = (
            float(self.spin_esp_margin.value()) if hasattr(self, "spin_esp_margin") else 3.5
        )
        selected_opacity = (
            float(self.slider_opacity.value() if hasattr(self, "slider_opacity") else 85) / 100.0
        )
        do_extrema = self.chk_esp_extrema.isChecked() if hasattr(self, "chk_esp_extrema") else True
        if hasattr(self, "chk_esp_auto_range") and self.chk_esp_auto_range.isChecked():
            esp_lim_min = None
            esp_lim_max = None
        else:
            val_lim = float(self.spin_esp_vlim.value()) if hasattr(self, "spin_esp_vlim") else 0.05
            esp_lim_min = -val_lim
            esp_lim_max = val_lim

        n_pts = int(self.spin_esp_pts.value()) if hasattr(self, "spin_esp_pts") else 35

        def _compute():
            return compute_molden_esp_mapped_density(
                self.current_molden_path,
                density_isovalue=dens_iso,
                colormap_name=cmap_clean,
                esp_min=esp_lim_min,
                esp_max=esp_lim_max,
                find_extrema=do_extrema,
                margin_bohr=selected_margin,
                nx=n_pts,
                ny=n_pts,
                nz=n_pts,
            )

        def _on_done(mesh):
            if mesh is None:
                self._warn_pyscf_or_failure(
                    "ESP-Mapped Density",
                    "Could not generate ESP-mapped surface from current Molden file.",
                )
                return

            self._cached_esp_mapped_mesh = mesh
            opacity = selected_opacity
            if hasattr(self, "slider_opacity"):
                self.slider_opacity.blockSignals(True)
                self.slider_opacity.setValue(int(round(opacity * 100.0)))
                self.slider_opacity.blockSignals(False)
            self.surface_updated.emit([mesh], opacity)
            n_triangles = len(mesh.faces)
            n_ext = len(mesh.extrema_points) if mesh.extrema_points else 0
            r_str = (
                f"Range: [{mesh.esp_range[0]:+.3f}, {mesh.esp_range[1]:+.3f}] a.u."
                if getattr(mesh, "esp_range", None)
                else ""
            )
            self.lbl_stats.setText(
                f"ESP-Mapped Envelope: {n_triangles:,} triangles, {n_ext} surface extrema. {r_str}"
            )
            self.lbl_info.setText(
                f"<b>ESP-Mapped Isodensity Surface ({cmap_clean}, ρ={dens_iso}):</b> "
                f"<span style='color: #ef4444;'>Red = Negative (Nucleophilic δ−)</span>, "
                f"<span style='color: #38bdf8;'>Blue = Positive (Electrophilic δ+)</span>. {r_str} "
                f"Found {n_ext} local extrema (V_min / V_max) marked on surface."
            )

        def _on_error(e):
            if isinstance(e, ImportError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "PySCF Required",
                    f"Computing ESP-mapped surface requires the 'pyscf' package:\n\n{e}\n\n"
                    "Install it with:  pip install pyscf  (or: pip install .[qm])",
                )
            else:
                QtWidgets.QMessageBox.critical(
                    self, "ESP-Mapped Density Error", f"Failed to generate surface:\n{e}"
                )

        run_in_background(
            self,
            "ESP-Mapped Density",
            "Computing electron density and mapping electrostatic potential (PySCF)...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_compute_nci_rdg(self):
        """Compute Non-Covalent Interactions (NCI / RDG) isosurface."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "NCI / RDG Analysis", "Please load a .molden file first."
            )
            return

        n_pts = self._get_grid_pts(36)

        def _compute():
            return compute_molden_nci_rdg(
                self.current_molden_path, rdg_isovalue=0.5, nx=n_pts, ny=n_pts, nz=n_pts
            )

        def _on_done(mesh):
            if mesh is None:
                self._warn_pyscf_or_failure(
                    "NCI / RDG Analysis",
                    "Could not generate NCI/RDG surface from current Molden file.",
                )
                return

            opacity = self.slider_opacity.value() / 100.0
            self.surface_updated.emit([mesh], opacity)
            n_triangles = len(mesh.faces)
            self.lbl_stats.setText(
                f"Generated NCI/RDG Isosurface (s=0.5): {n_triangles:,} triangles."
            )
            self.lbl_info.setText(
                "<b>NCI / Reduced Density Gradient:</b> Blue = H-Bonding / Attractive, Green = van der Waals dispersion, Red = Steric clash."
            )

        def _on_error(e):
            if isinstance(e, ImportError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "PySCF Required",
                    f"Computing NCI/RDG requires the 'pyscf' package:\n\n{e}\n\n"
                    "Install it with:  pip install pyscf  (or: pip install .[qm])",
                )
            else:
                QtWidgets.QMessageBox.critical(
                    self, "NCI / RDG Error", f"Failed to compute NCI/RDG:\n{e}"
                )

        run_in_background(
            self,
            "NCI / RDG Analysis",
            "Computing reduced density gradient (RDG) and Hessian (PySCF)...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_open_nci_plot(self):
        """Open interactive 2D Reduced Density Gradient (RDG) vs sign(λ₂)ρ scatter plot."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "NCI 2D Plot", "Please load a .molden file first."
            )
            return
        from .dialog_nci_plot import NCIRdgPlotDialog

        dlg = NCIRdgPlotDialog(self, molden_path=self.current_molden_path)
        dlg.exec()

    def _on_compute_alie(self):
        """Compute Average Local Ionization Energy (ALIE) mapped density surface."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "ALIE Analysis", "Please load a .molden file first."
            )
            return

        n_pts = self._get_grid_pts(38)

        def _compute():
            return compute_molden_alie_mapped_density(
                self.current_molden_path, density_isovalue=0.002, nx=n_pts, ny=n_pts, nz=n_pts
            )

        def _on_done(mesh):
            if mesh is None:
                self._warn_pyscf_or_failure(
                    "ALIE Analysis", "Could not generate ALIE surface from current Molden file."
                )
                return

            opacity = self.slider_opacity.value() / 100.0
            self.surface_updated.emit([mesh], opacity)
            n_triangles = len(mesh.faces)
            n_min = len(mesh.extrema_points) if mesh.extrema_points else 0
            self.lbl_stats.setText(
                f"Generated ALIE Surface: {n_triangles:,} triangles, {n_min} reactive minima."
            )
            self.lbl_info.setText(
                f"<b>Average Local Ionization Energy (ALIE):</b> Red/Orange = Low ALIE (Most reactive electrophilic / radical attack sites). Found {n_min} minima."
            )

        def _on_error(e):
            if isinstance(e, ImportError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "PySCF Required",
                    f"Computing ALIE requires the 'pyscf' package:\n\n{e}\n\n"
                    "Install it with:  pip install pyscf  (or: pip install .[qm])",
                )
            else:
                QtWidgets.QMessageBox.critical(self, "ALIE Error", f"Failed to compute ALIE:\n{e}")

        run_in_background(
            self,
            "ALIE Analysis",
            "Computing average local ionization energy surface (PySCF)...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_compute_chelpg(self):
        """Compute CHELPG atomic partial charges from Molden and apply to 3D viewer."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "CHELPG Charges", "Please load a .molden file first."
            )
            return

        def _compute():
            return compute_molden_chelpg_charges(self.current_molden_path)

        def _on_done(res):
            if res is None or res[0] is None:
                self._warn_pyscf_or_failure(
                    "CHELPG Charges", "Could not calculate CHELPG charges from current Molden file."
                )
                return

            charges, rmse = res
            if self.viewer:
                self.viewer.custom_charges = charges
                self.viewer.show_charges = True
                self.viewer.update()

            msg_lines = [f"Calculated CHELPG partial charges (RMSE: {rmse:.5f} a.u.):\n"]
            syms = self.current_molden_data.symbols if self.current_molden_data else []
            for i, q in enumerate(charges):
                s = syms[i] if i < len(syms) else f"Atom {i + 1}"
                msg_lines.append(f"  {i + 1:>3}: {s:<4} {q:+.4f} e")
            msg_lines.append(f"\nSum of charges: {charges.sum():+.4f} e")

            QtWidgets.QMessageBox.information(self, "CHELPG Partial Charges", "\n".join(msg_lines))

        def _on_error(e):
            QtWidgets.QMessageBox.critical(
                self, "CHELPG Error", f"Failed to compute CHELPG charges:\n{e}"
            )

        run_in_background(
            self,
            "CHELPG Charges",
            "Fitting CHELPG electrostatic potential charges...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_open_multiwfn_suite(self):
        """Open the multi-feature Multiwfn Electronic Structure Dialog."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "Multiwfn Suite", "Please load a .molden file first."
            )
            return

        from .dialog_multiwfn import MultiwfnAnalysisDialog

        dlg = MultiwfnAnalysisDialog(self, molden_path=self.current_molden_path, viewer=self.viewer)
        dlg.exec()

    def _on_open_density_integration(self):
        """Open the Density Integration & Space Partitioning Dialog."""
        from .dialog_density_integration import DensityIntegrationDialog

        dlg = getattr(self, "_density_integration_dlg", None)
        if dlg is None:
            dlg = DensityIntegrationDialog(
                parent=self,
                vol_data=self.current_vol_data,
                molden_path=self.current_molden_path,
            )
            dlg.surface_updated.connect(lambda meshes, op: self.surface_updated.emit(meshes, op))
            self._density_integration_dlg = dlg
        else:
            if self.current_vol_data is not None:
                dlg.primary_vol = self.current_vol_data
            if self.current_molden_path is not None:
                dlg.molden_path = self.current_molden_path
        dlg.setModal(False)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_compute_elf(self):
        """Compute Becke-Edgecombe Electron Localization Function (ELF) 3D grid."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "ELF Calculation", "Please load a .molden file first."
            )
            return

        n_pts = self._get_grid_pts(40)

        def _compute():
            return compute_molden_elf_grid(self.current_molden_path, nx=n_pts, ny=n_pts, nz=n_pts)

        def _on_done(elf_vol):
            if elf_vol is None:
                self._warn_pyscf_or_failure(
                    "ELF Calculation", "Could not calculate ELF from current Molden file."
                )
                return

            self.current_vol_data = elf_vol
            # Standard chemical ELF isovalues are around 0.80 - 0.85 (showing covalent bonds and lone pairs)
            self.spin_iso.blockSignals(True)
            self.spin_iso.setValue(0.82)
            self.spin_iso.blockSignals(False)
            self.slider_iso.blockSignals(True)
            self.slider_iso.setValue(min(500, int(0.82 * 1000.0)))
            self.slider_iso.blockSignals(False)

            self.lbl_info.setText(
                f"<b>{elf_vol.title}</b>: Evaluated exact Becke-Edgecombe ELF grid ({elf_vol.voxels_x}×{elf_vol.voxels_y}×{elf_vol.voxels_z}). "
                f"Isovalue set to 0.82 (Bonds / Lone Pairs)."
            )
            self._update_surface()

        def _on_error(e):
            if isinstance(e, ImportError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "PySCF Required",
                    f"Computing Electron Localization Function (ELF) requires 'pyscf':\n\n{e}\n\n"
                    "Install it with:  pip install pyscf  (or: pip install .[qm])",
                )
            else:
                QtWidgets.QMessageBox.critical(
                    self, "ELF Calculation Error", f"Failed to compute ELF:\n{e}"
                )

        run_in_background(
            self,
            "ELF Calculation",
            "Computing Becke-Edgecombe ELF grid (PySCF)...",
            _compute,
            _on_done,
            _on_error,
        )

    def _on_compute_localized_orbitals(self):
        """Compute localized molecular orbitals (Boys or Pipek-Mezey) from Molden file."""
        if not self.current_molden_path:
            QtWidgets.QMessageBox.information(
                self, "Localized Orbitals", "Please load a .molden file first."
            )
            return

        method, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Orbital Localization Method",
            "Select Localization Procedure:",
            [
                "Boys (Foster-Boys - minimizes spatial extent)",
                "Pipek-Mezey (PM - preserves σ/π separation)",
            ],
            0,
            False,
        )
        if not ok:
            return

        loc_method = "Boys" if "Boys" in method else "PipekMezey"

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            res = compute_molden_localized_orbitals(self.current_molden_path, method=loc_method)
            if res is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Localized Orbitals",
                    "Could not localize orbitals from current Molden file.",
                )
                return

            self.current_lmo_orbitals = res
            lmo_coeff = res["lmo_coeff"]
            centroids = res["centroids"]
            n_lmo = lmo_coeff.shape[1]

            # Populate combo box with LMOs
            self.combo_mo.blockSignals(True)
            self.combo_mo.clear()
            for i in range(n_lmo):
                c = centroids[i] if i < len(centroids) else [0.0, 0.0, 0.0]
                self.combo_mo.addItem(
                    f"LMO #{i + 1} ({loc_method}) [Centroid: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})]",
                    f"LMO_{i}",
                )
            self.combo_mo.blockSignals(False)

            self.lbl_info.setText(
                f"<b>Localized MOs ({loc_method}):</b> Generated {n_lmo} localized orbitals. "
                "Select any LMO from the dropdown above to view 3D lobes."
            )
            self.combo_mo.setCurrentIndex(0)
            self._on_mo_selected(0)
        except ImportError as e:
            QtWidgets.QMessageBox.warning(
                self,
                "PySCF Required",
                f"Orbital localization requires 'pyscf':\n\n{e}\n\n"
                "Install it with:  pip install pyscf  (or: pip install .[qm])",
            )
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Localization Error", f"Failed to compute localized orbitals:\n{e}"
            )
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _on_open_esp_2d(self):
        """Open 2D Plane Slice & Contour Slicer Dialog (from .molden or loaded .cube grid)."""
        if not self.current_molden_path and not self.current_vol_data:
            QtWidgets.QMessageBox.information(
                self, "2D Slicer", "Please load a .molden file or a .cube volumetric grid first."
            )
            return

        try:
            if self.current_molden_path:
                try:
                    import pyscf

                    dlg = ESP2DContourDialog(self, molden_path=self.current_molden_path)
                except ImportError:
                    if self.current_vol_data:
                        dlg = ESP2DContourDialog(self, vol_data=self.current_vol_data)
                    else:
                        QtWidgets.QMessageBox.warning(
                            self,
                            "PySCF Required",
                            "Direct wavefunction 2D ESP slicing requires the 'pyscf' package.\n\n"
                            "Install it with:  pip install pyscf  (or load a .cube file).",
                        )
                        return
            else:
                dlg = ESP2DContourDialog(self, vol_data=self.current_vol_data)

            dlg.exec()
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "2D Slicer Error", f"Could not launch 2D Slicer:\n{e}"
            )
            QtWidgets.QMessageBox.critical(
                self, "2D ESP Slicer Error", f"Could not launch 2D ESP Slicer:\n{e}"
            )

    def _on_mo_selected(self, idx: int):
        if idx < 0:
            return

        n_pts = self._get_grid_pts(40)

        # Check if we are currently browsing Localized Molecular Orbitals (LMOs)
        if self.current_lmo_orbitals is not None and self.current_molden_path:
            lmo_coeff = self.current_lmo_orbitals["lmo_coeff"]
            if idx < lmo_coeff.shape[1]:

                def _eval_lmo():
                    return evaluate_lmo_orbital_grid(
                        self.current_molden_path,
                        lmo_coeff,
                        lmo_index=idx,
                        nx=n_pts,
                        ny=n_pts,
                        nz=n_pts,
                    )

                def _on_lmo_done(vol):
                    if vol is not None:
                        self.current_vol_data = vol
                        self.lbl_info.setText(
                            f"<b>{vol.title}</b>: Evaluated exact localized orbital GTO grid "
                            f"({vol.voxels_x}×{vol.voxels_y}×{vol.voxels_z})."
                        )
                        self._update_surface()

                run_in_background(
                    self,
                    "Orbital Evaluation",
                    f"Evaluating localized orbital #{idx + 1}...",
                    _eval_lmo,
                    _on_lmo_done,
                    lambda e: None,
                )
                return

        if not self.current_molden_data or idx >= len(self.current_molden_data.orbitals):
            return

        # Attempt exact analytic GTO evaluation first if basis is available
        if self.current_molden_path:
            margin_b = self._get_box_margin(5.5)

            def _eval_mo():
                vol = evaluate_molden_orbital_grid(
                    self.current_molden_path,
                    orbital_index=idx,
                    nx=n_pts,
                    ny=n_pts,
                    nz=n_pts,
                    margin_bohr=margin_b,
                )
                decomp = (
                    compute_molden_orbital_decomposition(
                        self.current_molden_path, orbital_index=idx
                    )
                    if vol
                    else []
                )
                return vol, decomp

            def _on_mo_done(res):
                vol, decomp = res
                if vol is not None:
                    self.current_vol_data = vol
                    # Auto-scale isovalue if current spin_iso exceeds the orbital's max amplitude (e.g. diffuse positron MOs)
                    max_abs = float(np.max(np.abs(vol.grid_data)))
                    if max_abs > 1e-5 and self.spin_iso.value() >= max_abs * 0.92:
                        sugg_iso = round(max_abs * 0.45, 4)
                        self.spin_iso.blockSignals(True)
                        self.spin_iso.setValue(sugg_iso)
                        self.spin_iso.blockSignals(False)
                        self.slider_iso.blockSignals(True)
                        self.slider_iso.setValue(max(1, int(round(sugg_iso * 1000.0))))
                        self.slider_iso.blockSignals(False)
                    decomp_str = ""
                    if decomp:
                        top_items = [
                            f"{d['symbol']}{d['atom_idx'] + 1}: {d['percentage']:.1f}%"
                            for d in decomp[:4]
                            if abs(d["percentage"]) >= 2.0
                        ]
                        if top_items:
                            decomp_str = f"<br><span style='color: #fbbf24;'>Composition:</span> {', '.join(top_items)}"

                    self.lbl_info.setText(
                        f"<b>{vol.title}</b>: Evaluated exact quantum mechanical GTO grid "
                        f"({vol.voxels_x}×{vol.voxels_y}×{vol.voxels_z}) from Molden basis.{decomp_str}"
                    )
                    self._update_surface()
                else:
                    log.warning("Exact GTO evaluation returned None for MO #%d", idx + 1)
                    self.lbl_info.setText(
                        f"<span style='color:#f59e0b;'><b>Cannot evaluate MO #{idx + 1}:</b> "
                        "exact Molden [GTO] basis data could not be evaluated.</span>"
                    )

            def _on_mo_error(exc):
                log.error("MO #%d evaluation failed: %s", idx + 1, exc)
                self.lbl_info.setText(
                    f"<span style='color:#ef4444;'><b>MO #{idx + 1} evaluation failed:</b> {exc}</span>"
                )

            run_in_background(
                self,
                "Orbital Evaluation",
                f"Evaluating MO #{idx + 1} on 3D grid...",
                _eval_mo,
                _on_mo_done,
                _on_mo_error,
            )
            return

        # Do not silently fabricate synthetic Gaussian orbitals when GTO data is missing
        log.warning("Molden [GTO] basis section missing or unparseable for MO #%d", idx + 1)
        self.lbl_info.setText(
            f"<span style='color:#f59e0b;'><b>Cannot evaluate MO #{idx + 1}:</b> "
            "Molden [GTO] basis section is missing or unparseable.</span>"
        )

    def _generate_synthetic_mo_grid(self, mo: MoldenMO):
        """Construct a 3D volumetric grid from atom coordinates and atomic orbital coefficients."""
        coords = self.current_molden_data.coords
        symbols = self.current_molden_data.symbols
        if len(coords) == 0:
            return

        # Voxel bounding box around molecule
        pad = 3.5
        min_c = np.min(coords, axis=0) - pad
        max_c = np.max(coords, axis=0) + pad
        nx, ny, nz = 36, 36, 36

        step = (max_c - min_c) / np.array([nx - 1, ny - 1, nz - 1])
        x = np.linspace(min_c[0], max_c[0], nx)
        y = np.linspace(min_c[1], max_c[1], ny)
        z = np.linspace(min_c[2], max_c[2], nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        grid = np.zeros((nx, ny, nz), dtype=np.float32)

        # Approximate MO density by superposition of atomic center Gaussian basis lobes
        coeff_list = list(mo.coefficients.values())
        for a_idx, c_pos in enumerate(coords):
            # Distance squared from atom
            r2 = (X - c_pos[0]) ** 2 + (Y - c_pos[1]) ** 2 + (Z - c_pos[2]) ** 2
            c_val = (
                coeff_list[a_idx % len(coeff_list)] if coeff_list else (1.0 if a_idx == 0 else -0.7)
            )
            sigma = 0.95
            grid += c_val * np.exp(-0.5 * r2 / (sigma**2)).astype(np.float32)

        vol = VolumetricData(
            title=f"MO {mo.sym} (E={mo.energy:.3f})",
            comment="Synthesized from Molden MO coefficients",
            symbols=symbols,
            atom_coords=coords,
            origin=min_c,
            voxels_x=nx,
            voxels_y=ny,
            voxels_z=nz,
            step_x=np.array([step[0], 0.0, 0.0]),
            step_y=np.array([0.0, step[1], 0.0]),
            step_z=np.array([0.0, 0.0, step[2]]),
            grid_data=grid,
            is_orbital=True,
        )
        self.current_vol_data = vol
        self._update_surface()

    def _configure_iso_controls_for_max(
        self, max_val: float, frac: float = 0.20, target_iso: Optional[float] = None
    ) -> float:
        """Dynamically configure spin_iso and slider_iso range/precision for any grid magnitude (including Δρ ~ 1e-6)."""
        max_abs = max(0.0, float(max_val))
        if target_iso is not None:
            sugg_iso = max(1e-7, float(target_iso))
        elif max_abs > 0.0:
            sugg_iso = max(1e-7, max_abs * frac)
        else:
            sugg_iso = 0.001

        if max_abs > 0.0 and max_abs < 0.01:
            # Fine-grained scale for difference densities / weak spin densities
            decimals = 6 if max_abs >= 1e-5 else 7
            step = max(10 ** (-decimals), round(max_abs * 0.02, decimals))
            slider_max = 1000
            self._iso_slider_scale = slider_max / max(max_abs * 1.05, sugg_iso * 2.0, 1e-6)
        else:
            decimals = 4
            step = 0.005
            self._iso_slider_scale = 1000.0
            slider_max = max(
                500, int(round(max(max_abs * 1.1, sugg_iso * 2.0, 0.5) * self._iso_slider_scale))
            )

        self.spin_iso.blockSignals(True)
        self.spin_iso.setDecimals(decimals)
        self.spin_iso.setRange(10 ** (-decimals), max(100.0, max_abs * 1.5))
        self.spin_iso.setSingleStep(step)
        self.spin_iso.setValue(sugg_iso)
        self.spin_iso.blockSignals(False)

        self.slider_iso.blockSignals(True)
        self.slider_iso.setRange(1, slider_max)
        self.slider_iso.setValue(
            max(1, min(slider_max, int(round(sugg_iso * self._iso_slider_scale))))
        )
        self.slider_iso.blockSignals(False)
        return sugg_iso

    def _on_slider_iso_changed(self, val: int):
        scale = getattr(self, "_iso_slider_scale", 1000.0) or 1000.0
        iso = val / scale
        self.spin_iso.blockSignals(True)
        self.spin_iso.setValue(iso)
        self.spin_iso.blockSignals(False)
        self._schedule_surface_update()

    def _on_spin_iso_changed(self, val: float):
        scale = getattr(self, "_iso_slider_scale", 1000.0) or 1000.0
        s_val = max(
            self.slider_iso.minimum(), min(self.slider_iso.maximum(), int(round(val * scale)))
        )
        self.slider_iso.blockSignals(True)
        self.slider_iso.setValue(s_val)
        self.slider_iso.blockSignals(False)
        self._schedule_surface_update()

    def _schedule_surface_update(self, delay_ms: int = 150):
        """Debounce rapid isovalue changes so dragging the slider does not spawn many meshing threads."""
        timer = getattr(self, "_iso_debounce_timer", None)
        if timer is None:
            timer = QtCore.QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._update_surface)
            self._iso_debounce_timer = timer
        timer.start(delay_ms)

    def _on_opacity_changed(self, val: int):
        self.lbl_opacity.setText(f"{val}%")
        self._update_surface()

    def _on_pick_pos_color(self):
        col = QtWidgets.QColorDialog.getColor(
            QtGui.QColor.fromRgbF(*self.pos_color), self, "Select (+) Lobe Color"
        )
        if col.isValid():
            self.pos_color = (col.redF(), col.greenF(), col.blueF())
            lum = 0.299 * col.redF() + 0.587 * col.greenF() + 0.114 * col.blueF()
            txt_col = "#000000" if lum > 0.5 else "#ffffff"
            self.btn_pos_col.setStyleSheet(
                f"background-color: {col.name()}; color: {txt_col}; font-weight: bold;"
            )
            self._update_surface()

    def _on_pick_neg_color(self):
        col = QtWidgets.QColorDialog.getColor(
            QtGui.QColor.fromRgbF(*self.neg_color), self, "Select (-) Lobe Color"
        )
        if col.isValid():
            self.neg_color = (col.redF(), col.greenF(), col.blueF())
            lum = 0.299 * col.redF() + 0.587 * col.greenF() + 0.114 * col.blueF()
            txt_col = "#000000" if lum > 0.5 else "#ffffff"
            self.btn_neg_col.setStyleSheet(
                f"background-color: {col.name()}; color: {txt_col}; font-weight: bold;"
            )
            self._update_surface()

    def _push_surface_state(self, new_meshes: list, new_opacity: float):
        """Record current viewer active isosurfaces before applying new meshes for undo/redo."""
        current_meshes = list(getattr(self.viewer, "active_isosurfaces", [])) if self.viewer else []
        current_opacity = (
            float(getattr(self.viewer, "surface_opacity", 0.8)) if self.viewer else 0.8
        )
        self._surface_undo_stack.append((current_meshes, current_opacity))
        if len(self._surface_undo_stack) > 25:
            self._surface_undo_stack.pop(0)
        self._surface_redo_stack.clear()
        self._update_undo_redo_buttons()
        self.surface_updated.emit(new_meshes, new_opacity)

    def _update_undo_redo_buttons(self):
        if hasattr(self, "btn_undo_surf"):
            self.btn_undo_surf.setEnabled(len(self._surface_undo_stack) > 0)
        if hasattr(self, "btn_redo_surf"):
            self.btn_redo_surf.setEnabled(len(self._surface_redo_stack) > 0)

    def _on_undo_surface(self):
        if not self._surface_undo_stack:
            return
        current_meshes = list(getattr(self.viewer, "active_isosurfaces", [])) if self.viewer else []
        current_opacity = (
            float(getattr(self.viewer, "surface_opacity", 0.8)) if self.viewer else 0.8
        )
        self._surface_redo_stack.append((current_meshes, current_opacity))
        prev_meshes, prev_opacity = self._surface_undo_stack.pop()
        self._update_undo_redo_buttons()
        self.surface_updated.emit(prev_meshes, prev_opacity)
        self.lbl_stats.setText(
            f"Surface restored from undo: {len(prev_meshes)} active mesh layer(s)."
        )

    def _on_redo_surface(self):
        if not self._surface_redo_stack:
            return
        current_meshes = list(getattr(self.viewer, "active_isosurfaces", [])) if self.viewer else []
        current_opacity = (
            float(getattr(self.viewer, "surface_opacity", 0.8)) if self.viewer else 0.8
        )
        self._surface_undo_stack.append((current_meshes, current_opacity))
        next_meshes, next_opacity = self._surface_redo_stack.pop()
        self._update_undo_redo_buttons()
        self.surface_updated.emit(next_meshes, next_opacity)
        self.lbl_stats.setText(
            f"Surface restored from redo: {len(next_meshes)} active mesh layer(s)."
        )

    def _on_clear_surface(self):
        self._push_surface_state([], 1.0)
        self.lbl_stats.setText("Isosurface cleared.")

    def _update_surface(self):
        if not self.chk_visible.isChecked() or not self.current_vol_data:
            self.surface_updated.emit([], 1.0)
            self.lbl_stats.setText("Surface hidden.")
            return

        iso = self.spin_iso.value()
        opacity = self.slider_opacity.value() / 100.0
        quality_scale = float(self.combo_mesh_res.currentData() or 1.0)
        vol_target = self.current_vol_data
        pos_col = self.pos_color
        neg_col = self.neg_color

        # If a background worker is already running, wait or disconnect
        if (
            hasattr(self, "_active_mc_thread")
            and self._active_mc_thread
            and self._active_mc_thread.isRunning()
        ):
            try:
                self._active_mc_thread.mesh_ready.disconnect()
                self._active_mc_thread.mesh_failed.disconnect()
            except Exception:
                logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

        if hasattr(self, "progress_bar"):
            self.progress_bar.setVisible(True)
        self.lbl_stats.setText("Computing Marching Cubes isosurface in background...")
        if self.parent() and hasattr(self.parent(), "statusBar") and self.parent().statusBar():
            self.parent().statusBar().showMessage(
                "Computing orbital isosurfaces in background...", 3000
            )

        class _MCSurfaceThread(QtCore.QThread):
            mesh_ready = QtCore.pyqtSignal(list, str)
            mesh_failed = QtCore.pyqtSignal(str)

            def run(self):
                try:
                    target = vol_target
                    if quality_scale > 1.01:
                        import scipy.ndimage

                        zoomed_grid = scipy.ndimage.zoom(
                            target.grid_data, zoom=quality_scale, order=2
                        ).astype(np.float32)
                        target = VolumetricData(
                            title=target.title,
                            comment=target.comment,
                            symbols=target.symbols,
                            atom_coords=target.atom_coords,
                            origin=target.origin,
                            voxels_x=zoomed_grid.shape[0],
                            voxels_y=zoomed_grid.shape[1],
                            voxels_z=zoomed_grid.shape[2],
                            step_x=target.step_x / quality_scale,
                            step_y=target.step_y / quality_scale,
                            step_z=target.step_z / quality_scale,
                            grid_data=zoomed_grid,
                            is_orbital=target.is_orbital,
                            orbital_index=target.orbital_index,
                        )

                    if target.is_orbital:
                        meshes = generate_orbital_surfaces(
                            target,
                            isovalue=iso,
                            pos_color=pos_col,
                            neg_color=neg_col,
                        )
                    else:
                        m = extract_isosurface(target, isovalue=iso, color=pos_col)
                        meshes = [m] if m is not None else []

                    n_triangles = sum(len(m.faces) for m in meshes)
                    n_verts = sum(len(m.vertices) for m in meshes)
                    stat = f"Extracted {len(meshes)} lobe(s): {n_triangles:,} triangles ({n_verts:,} vertices)."
                    self.mesh_ready.emit(meshes, stat)
                except Exception as e:
                    self.mesh_failed.emit(str(e))

        def on_done(meshes, stat_text):
            if hasattr(self, "progress_bar"):
                self.progress_bar.setVisible(False)
            if (
                self.chk_overlay_mode.isChecked()
                and self.viewer
                and getattr(self.viewer, "active_isosurfaces", None)
            ):
                combined = list(self.viewer.active_isosurfaces) + list(meshes)
            else:
                combined = meshes
            self._push_surface_state(combined, opacity)
            self.lbl_stats.setText(stat_text)
            if self.parent() and hasattr(self.parent(), "statusBar") and self.parent().statusBar():
                self.parent().statusBar().showMessage(stat_text, 4000)

        def on_error(err_msg):
            if hasattr(self, "progress_bar"):
                self.progress_bar.setVisible(False)
            self.lbl_stats.setText(f"Marching cubes error: {err_msg}")

        self._active_mc_thread = _MCSurfaceThread(self)
        self._active_mc_thread.mesh_ready.connect(on_done)
        self._active_mc_thread.mesh_failed.connect(on_error)
        self._active_mc_thread.start()
