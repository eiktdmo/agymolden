"""
Interactive Density Integration & Space Partitioning Dialog (Multiwfn-Style).

Provides:
- Plane & geometric region partitioning with sub-voxel linear clipping
- 1D planar-averaged & cumulative Charge Displacement Q(s) curve plotting
- Yu–Trinkle (2011) QTAIM / ELF basin partitioning with optional nuclear trust-sphere
- PySCF analytical Becke / Voronoi / Plane quadrature for Molden wavefunctions
- Multiwfn Option 17 external QTAIM basin integration (when Multiwfn is installed)
- Live 3D cutting-plane & zero-flux basin boundary preview in MoleculeViewer
"""

from __future__ import annotations

import csv
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .density_integration import (
    BasinPartitionResult,
    ChargeDisplacementResult,
    CuttingPlane,
    PlaneIntegrationResult,
    build_basin_boundary_mesh,
    build_cutting_plane_mesh,
    combine_region_weights,
    compute_charge_displacement_curve,
    export_basin_grid_cube,
    integrate_field_over_basins,
    integrate_molden_becke_quadrature,
    integrate_plane,
    integrate_region,
    partition_basins_yu_trinkle,
    voxel_volumes,
)
from .dialog_base import BaseToolDialog, apply_style_variant
from .volumetric import (
    VolumetricData,
    compute_molden_electron_density_grid,
    convert_gbw_to_molden_if_possible,
    parse_cube_file,
)
from .workers import run_in_background

log = logging.getLogger(__name__)


class DensityIntegrationDialog(BaseToolDialog):
    """Non-modal, theme-aware dialog for Multiwfn-style space partitioning and integration."""

    surface_updated = QtCore.pyqtSignal(list, float)  # (List[IsosurfaceMesh], opacity)

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        vol_data: Optional[VolumetricData] = None,
        molden_path: Optional[str] = None,
    ):
        super().__init__(
            parent=parent,
            title="Density Integration & Space Partitioning (Planes / QTAIM / Becke)",
            width=820,
            height=620,
            subtitle="Partition 3D space with cutting planes, slabs, or QTAIM/ELF zero-flux basins and integrate any scalar field.",
        )
        self.primary_vol: Optional[VolumetricData] = vol_data
        self.secondary_vol: Optional[VolumetricData] = None
        self.molden_path: Optional[str] = (
            molden_path if (molden_path and os.path.exists(molden_path)) else None
        )
        self.last_partition: Optional[BasinPartitionResult] = None
        self.last_becke_result: Optional[Dict[str, Any]] = None
        self.last_cd_result: Optional[ChargeDisplacementResult] = None

        self._init_ui()
        self._refresh_source_banner()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _init_ui(self) -> None:
        # 1. Data Source Bar
        grp_src = QtWidgets.QGroupBox("Data Sources (Boundaries & Integrand)")
        src_layout = QtWidgets.QVBoxLayout(grp_src)
        src_layout.setSpacing(6)

        btn_row = QtWidgets.QHBoxLayout()
        btn_open_cube = QtWidgets.QPushButton("Open Primary .cube...")
        btn_open_cube.setToolTip(
            "Load a 3D Gaussian .cube file (e.g. electron density ρ) as the primary grid"
        )
        apply_style_variant(btn_open_cube, "primary")
        btn_open_cube.clicked.connect(self._on_open_primary_cube)
        btn_row.addWidget(btn_open_cube)

        btn_open_molden = QtWidgets.QPushButton("Open .molden / .gbw...")
        btn_open_molden.setToolTip(
            "Load a .molden or ORCA .gbw wavefunction and evaluate its 3D electron density grid"
        )
        apply_style_variant(btn_open_molden, "success")
        btn_open_molden.clicked.connect(self._on_open_molden)
        btn_row.addWidget(btn_open_molden)

        self.btn_eval_molden_grid = QtWidgets.QPushButton("Evaluate ρ Grid")
        self.btn_eval_molden_grid.setToolTip(
            "Generate a 3D electron density grid from the currently loaded .molden file (needed for Plane / QTAIM grid tools)"
        )
        self.btn_eval_molden_grid.clicked.connect(lambda: self._evaluate_molden_grid())
        self.btn_eval_molden_grid.setEnabled(False)
        btn_row.addWidget(self.btn_eval_molden_grid)

        btn_open_sec = QtWidgets.QPushButton("Secondary Integrand (.cube)...")
        btn_open_sec.setToolTip(
            "Optional: define boundaries on Primary grid (e.g. QTAIM of rho), integrate Secondary grid (e.g. delta-rho or spin)"
        )
        btn_open_sec.clicked.connect(self._on_open_secondary_cube)
        btn_row.addWidget(btn_open_sec)

        self.btn_clear_sec = QtWidgets.QPushButton("Clear Secondary")
        self.btn_clear_sec.clicked.connect(self._on_clear_secondary)
        self.btn_clear_sec.setEnabled(False)
        btn_row.addWidget(self.btn_clear_sec)
        btn_row.addStretch()

        self.btn_guide_examples = QtWidgets.QPushButton("❓ Guide & Examples")
        self.btn_guide_examples.setToolTip(
            "Open a quick 3-step guide with worked examples (bond cuts, QTAIM basins, difference density)"
        )
        self.btn_guide_examples.clicked.connect(self._on_show_guide_dialog)
        btn_row.addWidget(self.btn_guide_examples)
        src_layout.addLayout(btn_row)

        self.lbl_source = QtWidgets.QLabel("No volumetric grid or Molden wavefunction loaded.")
        self.lbl_source.setWordWrap(True)
        apply_style_variant(self.lbl_source, "muted")
        src_layout.addWidget(self.lbl_source)

        self.main_layout.addWidget(grp_src)

        # 2. Tabbed Workspace
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_plane_tab(), "Planes & Geometric Cuts")
        self.tabs.addTab(self._build_basin_tab(), "QTAIM & Basin Integration")
        self.main_layout.addWidget(self.tabs, stretch=1)

        # 3. Bottom Close / Clear 3D Bar
        bot_row = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel("Ready.")
        apply_style_variant(self.lbl_status, "muted")
        bot_row.addWidget(self.lbl_status, stretch=1)

        btn_clear_3d = QtWidgets.QPushButton("Clear 3D Overlay")
        btn_clear_3d.clicked.connect(self._on_clear_3d)
        bot_row.addWidget(btn_clear_3d)

        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        bot_row.addWidget(btn_close)
        self.main_layout.addLayout(bot_row)

    def _build_plane_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        # Plane definition form
        grp_def = QtWidgets.QGroupBox("Plane Definition")
        form = QtWidgets.QGridLayout(grp_def)
        form.setSpacing(6)

        form.addWidget(QtWidgets.QLabel("Mode:"), 0, 0)
        self.combo_plane_mode = QtWidgets.QComboBox()
        self.combo_plane_mode.addItems(
            [
                "XY Plane (normal Z)",
                "XZ Plane (normal Y)",
                "YZ Plane (normal X)",
                "Bond Midpoint (2 Atoms)",
                "3 Atoms Plane",
                "Custom Point + Normal",
            ]
        )
        self.combo_plane_mode.currentIndexChanged.connect(self._on_plane_mode_changed)
        form.addWidget(self.combo_plane_mode, 0, 1, 1, 3)

        # Atom selectors
        form.addWidget(QtWidgets.QLabel("Atom 1:"), 1, 0)
        self.spin_a1 = QtWidgets.QSpinBox()
        self.spin_a1.setRange(1, 9999)
        self.spin_a1.setValue(1)
        form.addWidget(self.spin_a1, 1, 1)

        form.addWidget(QtWidgets.QLabel("Atom 2:"), 1, 2)
        self.spin_a2 = QtWidgets.QSpinBox()
        self.spin_a2.setRange(1, 9999)
        self.spin_a2.setValue(2)
        form.addWidget(self.spin_a2, 1, 3)

        form.addWidget(QtWidgets.QLabel("Atom 3 / Bond frac:"), 2, 0)
        self.spin_a3 = QtWidgets.QSpinBox()
        self.spin_a3.setRange(1, 9999)
        self.spin_a3.setValue(3)
        form.addWidget(self.spin_a3, 2, 1)

        self.spin_bond_frac = QtWidgets.QDoubleSpinBox()
        self.spin_bond_frac.setRange(0.0, 1.0)
        self.spin_bond_frac.setSingleStep(0.05)
        self.spin_bond_frac.setValue(0.50)
        form.addWidget(self.spin_bond_frac, 2, 2)

        # Custom origin & normal
        form.addWidget(QtWidgets.QLabel("Origin (Å):"), 3, 0)
        self.edit_origin = QtWidgets.QLineEdit("0.0, 0.0, 0.0")
        form.addWidget(self.edit_origin, 3, 1)

        form.addWidget(QtWidgets.QLabel("Normal:"), 3, 2)
        self.edit_normal = QtWidgets.QLineEdit("0.0, 0.0, 1.0")
        form.addWidget(self.edit_normal, 3, 3)

        # Offset slider + spinbox
        form.addWidget(QtWidgets.QLabel("Offset (Å):"), 4, 0)
        self.slider_offset = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider_offset.setRange(-100, 100)  # maps to -10.0 .. +10.0 Å
        self.slider_offset.setValue(0)
        self.slider_offset.valueChanged.connect(self._on_offset_slider_changed)
        form.addWidget(self.slider_offset, 4, 1, 1, 2)

        self.spin_offset = QtWidgets.QDoubleSpinBox()
        self.spin_offset.setRange(-50.0, 50.0)
        self.spin_offset.setSingleStep(0.1)
        self.spin_offset.setDecimals(2)
        self.spin_offset.setValue(0.0)
        self.spin_offset.valueChanged.connect(self._on_offset_spin_changed)
        form.addWidget(self.spin_offset, 4, 3)

        # Options row
        opt_row = QtWidgets.QHBoxLayout()
        self.chk_subvoxel = QtWidgets.QCheckBox("Sub-voxel plane clipping")
        self.chk_subvoxel.setChecked(True)
        self.chk_subvoxel.setToolTip(
            "Use linear sub-voxel interpolation along the cutting plane for higher accuracy"
        )
        opt_row.addWidget(self.chk_subvoxel)

        self.chk_slab = QtWidgets.QCheckBox("Slab thickness (Å):")
        self.chk_slab.setToolTip(
            "Integrate only inside a slab of this thickness centered on the plane instead of half-spaces"
        )
        opt_row.addWidget(self.chk_slab)
        self.spin_slab_width = QtWidgets.QDoubleSpinBox()
        self.spin_slab_width.setRange(0.05, 50.0)
        self.spin_slab_width.setValue(2.0)
        self.spin_slab_width.setSingleStep(0.25)
        opt_row.addWidget(self.spin_slab_width)

        self.chk_plane_rho_cut = QtWidgets.QCheckBox("ρ ≥")
        self.chk_plane_rho_cut.setToolTip(
            "Optional: restrict integration to voxels where Primary density ≥ cutoff"
        )
        opt_row.addWidget(self.chk_plane_rho_cut)
        self.spin_plane_rho_cut = QtWidgets.QDoubleSpinBox()
        self.spin_plane_rho_cut.setDecimals(6)
        self.spin_plane_rho_cut.setRange(0.0, 10.0)
        self.spin_plane_rho_cut.setValue(0.001)
        self.spin_plane_rho_cut.setSingleStep(0.001)
        opt_row.addWidget(self.spin_plane_rho_cut)
        opt_row.addStretch()

        form.addLayout(opt_row, 5, 0, 1, 4)
        layout.addWidget(grp_def)

        # Action buttons
        act_row = QtWidgets.QHBoxLayout()
        self.btn_integrate_plane = QtWidgets.QPushButton("Integrate Plane / Slab")
        self.btn_integrate_plane.setToolTip(
            "Integrate the density on both sides (+n / -n) of the plane, or inside the slab"
        )
        apply_style_variant(self.btn_integrate_plane, "primary")
        self.btn_integrate_plane.clicked.connect(self._on_integrate_plane)
        act_row.addWidget(self.btn_integrate_plane)

        self.btn_preview_plane = QtWidgets.QPushButton("Preview Plane in 3D")
        self.btn_preview_plane.setToolTip("Display the cutting plane in the 3D molecule viewer")
        self.btn_preview_plane.clicked.connect(self._on_preview_plane_3d)
        act_row.addWidget(self.btn_preview_plane)

        self.btn_plot_cd = QtWidgets.QPushButton("1D Charge Displacement Q(s)")
        self.btn_plot_cd.setToolTip(
            "Plot cumulative charge Q(s) and planar density dQ/ds along the plane normal"
        )
        self.btn_plot_cd.clicked.connect(self._on_plot_charge_displacement)
        act_row.addWidget(self.btn_plot_cd)

        self.btn_becke_plane = QtWidgets.QPushButton("Exact Becke Plane (Molden)")
        self.btn_becke_plane.setToolTip(
            "Integrate the .molden wavefunction directly on an analytical Becke grid (requires PySCF)"
        )
        apply_style_variant(self.btn_becke_plane, "success")
        self.btn_becke_plane.clicked.connect(self._on_becke_plane_check)
        act_row.addWidget(self.btn_becke_plane)
        layout.addLayout(act_row)

        # Results readout
        self.txt_plane_results = QtWidgets.QPlainTextEdit()
        self.txt_plane_results.setReadOnly(True)
        self.txt_plane_results.setMinimumHeight(140)
        self.txt_plane_results.setPlaceholderText(
            "1. Choose a plane mode above (e.g. Bond Midpoint for 2 atoms)\n"
            "2. Click 'Preview Plane in 3D' to inspect the cut\n"
            "3. Click 'Integrate Plane / Slab' or '1D Charge Displacement Q(s)'..."
        )
        layout.addWidget(self.txt_plane_results, stretch=1)

        self._on_plane_mode_changed()
        return tab

    def _build_basin_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        # Method & parameters
        ctrl_grid = QtWidgets.QGridLayout()
        ctrl_grid.addWidget(QtWidgets.QLabel("Partition Method:"), 0, 0)
        self.combo_basin_method = QtWidgets.QComboBox()
        self.combo_basin_method.addItem("Yu–Trinkle QTAIM / ELF Basins (3D Grid)", "yu_trinkle")
        self.combo_basin_method.addItem(
            "Hybrid Yu–Trinkle + Nuclear Trust-Sphere (Molden)", "hybrid_yu_trinkle"
        )
        self.combo_basin_method.addItem("Becke Fuzzy Atomic Space (PySCF Analytical)", "becke")
        self.combo_basin_method.addItem("Voronoi Atomic Cells (PySCF Analytical)", "voronoi")
        self.combo_basin_method.addItem("Multiwfn Option 17 (External)", "multiwfn")
        ctrl_grid.addWidget(self.combo_basin_method, 0, 1, 1, 3)

        ctrl_grid.addWidget(QtWidgets.QLabel("ρ Cutoff:"), 2, 0)
        self.spin_basin_cutoff = QtWidgets.QDoubleSpinBox()
        self.spin_basin_cutoff.setDecimals(7)
        self.spin_basin_cutoff.setRange(0.0, 1.0)
        self.spin_basin_cutoff.setValue(1e-6)
        self.spin_basin_cutoff.setSingleStep(1e-5)
        self.spin_basin_cutoff.setToolTip("Ignore voxels with Primary density below this threshold")
        ctrl_grid.addWidget(self.spin_basin_cutoff, 2, 1)

        ctrl_grid.addWidget(QtWidgets.QLabel("Merge Dist (Å):"), 2, 2)
        self.spin_merge_dist = QtWidgets.QDoubleSpinBox()
        self.spin_merge_dist.setRange(0.0, 2.0)
        self.spin_merge_dist.setValue(0.25)
        self.spin_merge_dist.setSingleStep(0.05)
        self.spin_merge_dist.setToolTip(
            "Merge nearby grid maxima within this distance into a single basin"
        )
        ctrl_grid.addWidget(self.spin_merge_dist, 2, 3)

        self.btn_compute_basins = QtWidgets.QPushButton("Compute Basins & Integrate")
        apply_style_variant(self.btn_compute_basins, "primary")
        self.btn_compute_basins.clicked.connect(self._on_compute_basins)
        ctrl_grid.addWidget(self.btn_compute_basins, 0, 4, 3, 1)

        self.lbl_basin_method_hint = QtWidgets.QLabel("")
        self.lbl_basin_method_hint.setWordWrap(True)
        apply_style_variant(self.lbl_basin_method_hint, "muted")
        ctrl_grid.addWidget(self.lbl_basin_method_hint, 1, 0, 1, 4)
        self.combo_basin_method.currentIndexChanged.connect(self._on_basin_method_changed)
        self._on_basin_method_changed()

        layout.addLayout(ctrl_grid)

        # Results Table
        self.tbl_basins = QtWidgets.QTableWidget(0, 7)
        self.tbl_basins.setHorizontalHeaderLabels(
            [
                "Basin",
                "Atom / NNA",
                "Population N(Ω)",
                "Charge q(Ω)",
                "Secondary ∫f dV",
                "Volume (Å³)",
                "Max Value",
            ]
        )
        self.tbl_basins.horizontalHeader().setStretchLastSection(True)
        self.tbl_basins.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.tbl_basins.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.tbl_basins, stretch=1)

        # Bottom Basin Actions
        act_row = QtWidgets.QHBoxLayout()
        self.lbl_basin_summary = QtWidgets.QLabel("No basin partition computed.")
        apply_style_variant(self.lbl_basin_summary, "muted")
        act_row.addWidget(self.lbl_basin_summary, stretch=1)

        self.btn_show_basin_3d = QtWidgets.QPushButton("Show Basin Boundary in 3D")
        self.btn_show_basin_3d.clicked.connect(self._on_show_basin_3d)
        act_row.addWidget(self.btn_show_basin_3d)

        self.btn_export_basin_cube = QtWidgets.QPushButton("Export Basins (.cube)")
        self.btn_export_basin_cube.clicked.connect(self._on_export_basin_cube)
        act_row.addWidget(self.btn_export_basin_cube)

        self.btn_export_basin_csv = QtWidgets.QPushButton("Export CSV")
        self.btn_export_basin_csv.clicked.connect(self._on_export_basin_csv)
        act_row.addWidget(self.btn_export_basin_csv)

        layout.addLayout(act_row)
        return tab

    # ------------------------------------------------------------------
    # Source Loading & Banner Updates
    # ------------------------------------------------------------------

    def _refresh_source_banner(self) -> None:
        parts: List[str] = []
        if self.primary_vol is not None:
            dv_bohr3, _ = voxel_volumes(self.primary_vol)
            tot = float(np.sum(self.primary_vol.grid_data) * dv_bohr3)
            nx, ny, nz = self.primary_vol.grid_data.shape
            parts.append(f"Primary Grid: {self.primary_vol.title} ({nx}×{ny}×{nz}, ∫ρ={tot:.4f})")
        if self.molden_path:
            note = (
                ""
                if self.primary_vol is not None
                else " (click 'Evaluate ρ Grid' or any Integrate button to build 3D density)"
            )
            parts.append(f"Wavefunction: {os.path.basename(self.molden_path)}{note}")
        if self.secondary_vol is not None:
            parts.append(f"Secondary Integrand: {self.secondary_vol.title}")

        self.lbl_source.setText(
            "  |  ".join(parts) if parts else "No volumetric grid or Molden wavefunction loaded."
        )
        self.btn_clear_sec.setEnabled(self.secondary_vol is not None)
        self.btn_becke_plane.setEnabled(self.molden_path is not None)
        self.btn_eval_molden_grid.setEnabled(self.molden_path is not None)

    def _on_basin_method_changed(self) -> None:
        hints = {
            "yu_trinkle": "Yu–Trinkle (2011): Exact QTAIM/ELF zero-flux basins on the 3D Primary grid (works with .cube or .molden).",
            "hybrid_yu_trinkle": "Hybrid Yu–Trinkle: Combines 3D grid basins with an analytical nuclear trust-sphere from .molden.",
            "becke": "Becke Fuzzy: Fast analytical atomic populations directly from .molden (requires PySCF).",
            "voronoi": "Voronoi Cells: Analytical nearest-atom polyhedral populations directly from .molden (requires PySCF).",
            "multiwfn": "Multiwfn Option 17: Delegates QTAIM basin integration to an external Multiwfn installation.",
        }
        method = self.combo_basin_method.currentData()
        self.lbl_basin_method_hint.setText(hints.get(method, ""))

    def _build_guide_dialog(self) -> QtWidgets.QDialog:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Density Integration — Guide & Worked Examples")
        dlg.resize(640, 520)
        vlay = QtWidgets.QVBoxLayout(dlg)

        browser = QtWidgets.QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setHtml(
            """
            <h3>Quick 3-Step Workflow</h3>
            <ol>
              <li><b>Load a Data Source:</b> Open a <code>.molden</code> / <code>.gbw</code> wavefunction or a <code>.cube</code> grid.
                  If you opened a <code>.molden</code> file, AgyMol automatically builds the 3D electron density grid when you click any integration button (or <i>Evaluate ρ Grid</i>).</li>
              <li><b>Choose a Partitioning Tool:</b> Use <i>Planes &amp; Geometric Cuts</i> to split space across a bond or plane, or <i>QTAIM &amp; Basin Integration</i> to compute atomic populations and charges.</li>
              <li><b>Inspect &amp; Integrate:</b> Preview the plane or basin boundary in the 3D viewer, then read the integrated electrons (<i>e</i>) and atomic charges.</li>
            </ol>

            <h3>Primary vs. Secondary Grid</h3>
            <p><b>Primary Grid</b> defines the scalar field (usually total electron density ρ) used to locate zero-flux QTAIM boundaries or cut planes.<br>
            <b>Secondary Integrand (.cube)</b> is optional: load a second <code>.cube</code> on the same grid (e.g. difference density Δρ or spin density ρ<sub>α</sub> − ρ<sub>β</sub>) to integrate it inside the Primary boundaries.</p>

            <h3>Worked Examples</h3>
            <ul>
              <li><b>Example 1 — Metal–Ligand Bond Cut (e.g. V–CO in [V(CO)<sub>6</sub>]<sup>−</sup>):</b><br>
                  Go to <i>Planes &amp; Geometric Cuts</i> → set Mode to <i>Bond Midpoint (2 Atoms)</i> → Atom 1 = metal (1), Atom 2 = carbonyl C (2) → click <i>Preview Plane in 3D</i> → click <i>Integrate Plane / Slab</i> or <i>1D Charge Displacement Q(s)</i>.</li>
              <li><b>Example 2 — Atomic Populations &amp; QTAIM Charges:</b><br>
                  Go to <i>QTAIM &amp; Basin Integration</i> → choose <i>Yu–Trinkle QTAIM / ELF Basins</i> (works on any <code>.cube</code> or <code>.molden</code>) or <i>Becke Fuzzy</i> → click <i>Compute Basins &amp; Integrate</i> → select a row and click <i>Show Basin Boundary in 3D</i>.</li>
              <li><b>Example 3 — Difference / Spin Density inside QTAIM Basins:</b><br>
                  Load total ρ <code>.cube</code> as Primary → load Δρ or spin <code>.cube</code> as <i>Secondary Integrand</i> → run <i>Yu–Trinkle QTAIM</i> → read the <i>Secondary ∫f dV</i> column.</li>
            </ul>
            """
        )
        vlay.addWidget(browser, stretch=1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch()
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_close)
        vlay.addLayout(btn_row)
        return dlg

    def _on_show_guide_dialog(self) -> None:
        self._build_guide_dialog().exec()

    def _evaluate_molden_grid(self, on_ready=None) -> None:
        if not self.molden_path:
            QtWidgets.QMessageBox.information(
                self, "No Molden", "Open a .molden / .gbw file first."
            )
            return
        path = self.molden_path
        self.lbl_status.setText("Evaluating 3D electron density grid from Molden...")

        def _task():
            return compute_molden_electron_density_grid(path, nx=50, ny=50, nz=50, margin_bohr=5.5)

        def _done(vol):
            if vol is not None:
                self.primary_vol = vol
                self.last_partition = None
                self._refresh_source_banner()
                self.lbl_status.setText(f"Loaded Molden & density grid: {os.path.basename(path)}")
                if on_ready is not None:
                    on_ready()
            else:
                self._refresh_source_banner()
                self.lbl_status.setText("Could not evaluate 3D density grid from Molden.")

        def _err(exc):
            self._refresh_source_banner()
            self.lbl_status.setText(f"Molden grid warning: {exc}")

        run_in_background(
            self, "Molden Density Grid", "Evaluating electron density grid...", _task, _done, _err
        )

    def _on_open_primary_cube(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Primary Volumetric .cube", "", "Gaussian Cube (*.cube *.cub);;All Files (*)"
        )
        if not path:
            return
        try:
            self.primary_vol = parse_cube_file(path)
            self.last_partition = None
            self._refresh_source_banner()
            self.lbl_status.setText(f"Loaded primary cube: {os.path.basename(path)}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Cube Load Error", str(exc))

    def _on_open_secondary_cube(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Secondary Integrand .cube",
            "",
            "Gaussian Cube (*.cube *.cub);;All Files (*)",
        )
        if not path:
            return
        try:
            sec = parse_cube_file(path)
            if (
                self.primary_vol is not None
                and sec.grid_data.shape != self.primary_vol.grid_data.shape
            ):
                raise ValueError(
                    f"Grid shape mismatch: primary {self.primary_vol.grid_data.shape} vs secondary {sec.grid_data.shape}"
                )
            self.secondary_vol = sec
            if self.last_partition is not None and self.primary_vol is not None:
                sec_vals = integrate_field_over_basins(self.last_partition, self.primary_vol, sec)
                for b, sv in zip(self.last_partition.basins, sec_vals):
                    b.secondary_integral = sv
                self._populate_basin_table_from_partition(self.last_partition)
            self._refresh_source_banner()
            self.lbl_status.setText(f"Loaded secondary integrand: {os.path.basename(path)}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Secondary Grid Error", str(exc))

    def _on_clear_secondary(self) -> None:
        self.secondary_vol = None
        if self.last_partition is not None:
            for b in self.last_partition.basins:
                b.secondary_integral = None
            self._populate_basin_table_from_partition(self.last_partition)
        self._refresh_source_banner()

    def _on_open_molden(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Molden / ORCA Wavefunction",
            "",
            "Wavefunction Files (*.molden *.input *.gbw);;All Files (*)",
        )
        if not path:
            return
        if path.lower().endswith(".gbw"):
            converted = convert_gbw_to_molden_if_possible(path)
            if not converted:
                QtWidgets.QMessageBox.warning(
                    self,
                    "GBW Conversion Unavailable",
                    "Could not convert .gbw to .molden (orca_2mkl not found). Please provide a .molden file.",
                )
                return
            path = converted

        self.molden_path = path
        self.lbl_status.setText("Computing 3D electron density grid from Molden...")

        def _task():
            return compute_molden_electron_density_grid(path, nx=50, ny=50, nz=50, margin_bohr=5.5)

        def _done(vol):
            if vol is not None:
                self.primary_vol = vol
                self.last_partition = None
            self._refresh_source_banner()
            self.lbl_status.setText(f"Loaded Molden & density grid: {os.path.basename(path)}")

        def _err(exc):
            self._refresh_source_banner()
            self.lbl_status.setText(f"Molden grid warning: {exc}")

        run_in_background(
            self, "Molden Density Grid", "Evaluating electron density grid...", _task, _done, _err
        )

    # ------------------------------------------------------------------
    # Plane Tab Logic
    # ------------------------------------------------------------------

    def _on_plane_mode_changed(self) -> None:
        idx = self.combo_plane_mode.currentIndex()
        is_bond = idx == 3
        is_three = idx == 4
        is_custom = idx == 5
        self.spin_a1.setEnabled(is_bond or is_three)
        self.spin_a2.setEnabled(is_bond or is_three)
        self.spin_a3.setEnabled(is_three)
        self.spin_bond_frac.setEnabled(is_bond)
        self.edit_origin.setEnabled(is_custom)
        self.edit_normal.setEnabled(is_custom)

    def _on_offset_slider_changed(self, val: int) -> None:
        self.spin_offset.blockSignals(True)
        self.spin_offset.setValue(val / 10.0)
        self.spin_offset.blockSignals(False)

    def _on_offset_spin_changed(self, val: float) -> None:
        self.slider_offset.blockSignals(True)
        self.slider_offset.setValue(int(round(max(-10.0, min(10.0, val)) * 10.0)))
        self.slider_offset.blockSignals(False)

    def _build_current_plane(self) -> CuttingPlane:
        idx = self.combo_plane_mode.currentIndex()
        coords = (
            self.primary_vol.atom_coords
            if (self.primary_vol is not None and len(self.primary_vol.atom_coords) > 0)
            else None
        )

        center = np.mean(coords, axis=0) if coords is not None else np.zeros(3, dtype=np.float64)

        if idx == 0:
            base = CuttingPlane.from_point_and_normal(center, [0.0, 0.0, 1.0], "XY Plane")
        elif idx == 1:
            base = CuttingPlane.from_point_and_normal(center, [0.0, 1.0, 0.0], "XZ Plane")
        elif idx == 2:
            base = CuttingPlane.from_point_and_normal(center, [1.0, 0.0, 0.0], "YZ Plane")
        elif idx == 3:
            if coords is None or len(coords) < 2:
                raise ValueError("Bond midpoint mode requires a loaded grid with at least 2 atoms.")
            i1, i2 = self.spin_a1.value() - 1, self.spin_a2.value() - 1
            if i1 >= len(coords) or i2 >= len(coords) or i1 == i2:
                raise ValueError("Select two distinct valid atom indices.")
            base = CuttingPlane.from_bond_midpoint(
                coords, i1, i2, fraction=self.spin_bond_frac.value()
            )
        elif idx == 4:
            if coords is None or len(coords) < 3:
                raise ValueError("3-Atom plane mode requires a loaded grid with at least 3 atoms.")
            i1, i2, i3 = (
                self.spin_a1.value() - 1,
                self.spin_a2.value() - 1,
                self.spin_a3.value() - 1,
            )
            if max(i1, i2, i3) >= len(coords) or len({i1, i2, i3}) < 3:
                raise ValueError("Select three distinct valid atom indices.")
            base = CuttingPlane.from_three_atoms(coords, i1, i2, i3)
        else:
            orig = [float(x.strip()) for x in self.edit_origin.text().split(",")]
            norm = [float(x.strip()) for x in self.edit_normal.text().split(",")]
            if len(orig) != 3 or len(norm) != 3:
                raise ValueError("Origin and Normal must each have 3 comma-separated numbers.")
            base = CuttingPlane.from_point_and_normal(orig, norm, "Custom Plane")

        return base.shifted(self.spin_offset.value())

    def _on_integrate_plane(self) -> None:
        if self.primary_vol is None:
            if self.molden_path is not None:
                self._evaluate_molden_grid(on_ready=self._on_integrate_plane)
                return
            QtWidgets.QMessageBox.information(
                self, "No Grid", "Open a .cube or .molden file first."
            )
            return
        try:
            plane = self._build_current_plane()
            rho_cut = (
                self.spin_plane_rho_cut.value() if self.chk_plane_rho_cut.isChecked() else None
            )
            subvoxel = self.chk_subvoxel.isChecked()

            if self.chk_slab.isChecked():
                half_w = 0.5 * self.spin_slab_width.value()
                weights = combine_region_weights(
                    [plane],
                    self.primary_vol,
                    mode="slab",
                    slab_bounds=(-half_w, half_w),
                    rho_cutoff=rho_cut,
                    subvoxel=subvoxel,
                )
                reg = integrate_region(self.primary_vol, weights, integrand=self.secondary_vol)
                self.txt_plane_results.setPlainText(
                    f"=== Slab Integration ({plane.label}, thickness = {2 * half_w:.3f} Å) ===\n"
                    f"Origin (Å): ({plane.origin_ang[0]:.4f}, {plane.origin_ang[1]:.4f}, {plane.origin_ang[2]:.4f})\n"
                    f"Normal:     ({plane.normal[0]:.4f}, {plane.normal[1]:.4f}, {plane.normal[2]:.4f})\n"
                    f"Inside Slab Integral:   {reg['integral']: .6f} e\n"
                    f"Outside Slab Integral:  {reg['complement_integral']: .6f} e\n"
                    f"Total Grid Integral:    {reg['total_integral']: .6f} e\n"
                    f"Slab Volume:            {reg['volume_ang3']: .3f} Å³\n"
                )
            else:
                res: PlaneIntegrationResult = integrate_plane(
                    self.primary_vol,
                    plane,
                    integrand=self.secondary_vol,
                    subvoxel=subvoxel,
                    rho_cutoff=rho_cut,
                )
                self.txt_plane_results.setPlainText(
                    f"=== Half-Space Plane Integration ({res.plane.label}, method={res.method}) ===\n"
                    f"Origin (Å): ({res.plane.origin_ang[0]:.4f}, {res.plane.origin_ang[1]:.4f}, {res.plane.origin_ang[2]:.4f})\n"
                    f"Normal:     ({res.plane.normal[0]:.4f}, {res.plane.normal[1]:.4f}, {res.plane.normal[2]:.4f})\n\n"
                    f"Positive Side (+n) Integral:  {res.positive_integral: .6f} e  ({100.0 * res.positive_fraction:.2f}%)\n"
                    f"Negative Side (-n) Integral:  {res.negative_integral: .6f} e  ({100.0 * (1.0 - res.positive_fraction):.2f}%)\n"
                    f"Total Integral:               {res.total_integral: .6f} e\n"
                    f"Positive / Negative Volume:   {res.positive_volume_ang3:.2f} / {res.negative_volume_ang3:.2f} Å³\n"
                )
            self.lbl_status.setText("Plane integration completed.")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Plane Integration Error", str(exc))

    def _on_preview_plane_3d(self) -> None:
        if self.primary_vol is None:
            if self.molden_path is not None:
                self._evaluate_molden_grid(on_ready=self._on_preview_plane_3d)
                return
            QtWidgets.QMessageBox.information(
                self, "No Grid", "Open a .cube or .molden file first."
            )
            return
        try:
            plane = self._build_current_plane()
            mesh = build_cutting_plane_mesh(self.primary_vol, plane)
            self.surface_updated.emit([mesh], 0.45)
            self.lbl_status.setText(f"Previewing {plane.label} in 3D viewer.")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "3D Preview Error", str(exc))

    def _on_plot_charge_displacement(self) -> None:
        if self.primary_vol is None:
            if self.molden_path is not None:
                self._evaluate_molden_grid(on_ready=self._on_plot_charge_displacement)
                return
            QtWidgets.QMessageBox.information(
                self, "No Grid", "Open a .cube or .molden file first."
            )
            return
        try:
            plane = self._build_current_plane()
            cd = compute_charge_displacement_curve(
                self.primary_vol, plane, n_bins=120, integrand=self.secondary_vol
            )
            self.last_cd_result = cd
            self._show_cd_plot_dialog(cd)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Charge Displacement Error", str(exc))

    def _show_cd_plot_dialog(self, cd: ChargeDisplacementResult) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"1D Charge Displacement Q(s) — {cd.plane.label}")
        dlg.resize(700, 480)
        vlay = QtWidgets.QVBoxLayout(dlg)

        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        canvas = FigureCanvasQTAgg(fig)
        ax1 = fig.add_subplot(111)
        ax1.plot(
            cd.s_angstrom,
            cd.cumulative_integral,
            color="#2563eb",
            linewidth=2.0,
            label="Cumulative Q(s) [e]",
        )
        ax1.axvline(0.0, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax1.set_xlabel("Distance along normal s (Å)")
        ax1.set_ylabel("Cumulative Integral Q(s) (e)", color="#2563eb")
        ax1.grid(True, alpha=0.25)

        ax2 = ax1.twinx()
        ax2.plot(
            cd.s_angstrom,
            cd.linear_density_per_ang,
            color="#059669",
            alpha=0.75,
            linestyle="-",
            label="Planar density dQ/ds [e/Å]",
        )
        ax2.set_ylabel("Planar Density dQ/ds (e/Å)", color="#059669")
        fig.tight_layout()
        vlay.addWidget(canvas, stretch=1)

        btn_row = QtWidgets.QHBoxLayout()
        btn_csv = QtWidgets.QPushButton("Export Curve CSV...")

        def _save_csv():
            p, _ = QtWidgets.QFileDialog.getSaveFileName(
                dlg, "Save Charge Displacement CSV", "charge_displacement.csv", "CSV (*.csv)"
            )
            if not p:
                return
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["s_angstrom", "linear_density_e_per_ang", "cumulative_integral_e"])
                for s_val, ld_val, q_val in zip(
                    cd.s_angstrom, cd.linear_density_per_ang, cd.cumulative_integral
                ):
                    w.writerow([f"{s_val:.6f}", f"{ld_val:.8f}", f"{q_val:.8f}"])

        btn_csv.clicked.connect(_save_csv)
        btn_row.addWidget(btn_csv)
        btn_row.addStretch()
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_close)
        vlay.addLayout(btn_row)
        dlg.exec()

    def _on_becke_plane_check(self) -> None:
        if not self.molden_path:
            QtWidgets.QMessageBox.information(
                self, "No Molden", "Load a .molden file for analytical Becke quadrature."
            )
            return
        try:
            plane = self._build_current_plane()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Plane Error", str(exc))
            return

        self.lbl_status.setText("Running analytical Becke plane quadrature...")

        def _task():
            return integrate_molden_becke_quadrature(
                self.molden_path, partition_mode="plane", plane=plane, grid_level=2
            )

        def _done(res):
            self.txt_plane_results.appendPlainText(
                f"\n--- PySCF Analytical Becke Quadrature ({plane.label}) ---\n"
                f"Positive Side (+n): {res['positive_integral']: .6f} e ({100.0 * res['positive_fraction']:.2f}%)\n"
                f"Negative Side (-n): {res['negative_integral']: .6f} e ({100.0 * (1.0 - res['positive_fraction']):.2f}%)\n"
                f"Total Electrons:    {res['total_integral']: .6f} e\n"
            )
            self.lbl_status.setText("Analytical Becke plane quadrature complete.")

        def _err(exc):
            QtWidgets.QMessageBox.warning(self, "Becke Quadrature Error", str(exc))
            self.lbl_status.setText("Becke quadrature failed.")

        run_in_background(
            self,
            "Becke Plane Quadrature",
            "Integrating Molden density on Becke grid...",
            _task,
            _done,
            _err,
        )

    # ------------------------------------------------------------------
    # Basin Tab Logic
    # ------------------------------------------------------------------

    def _on_compute_basins(self) -> None:
        method = self.combo_basin_method.currentData()
        if method in ("yu_trinkle", "hybrid_yu_trinkle") and self.primary_vol is None:
            if self.molden_path is not None:
                self._evaluate_molden_grid(on_ready=self._on_compute_basins)
                return
            QtWidgets.QMessageBox.information(
                self, "No Grid", "Open a .cube or .molden file first."
            )
            return
        if method in ("becke", "voronoi", "multiwfn", "hybrid_yu_trinkle") and not self.molden_path:
            QtWidgets.QMessageBox.information(
                self, "No Molden", "This method requires a loaded .molden wavefunction."
            )
            return

        rho_cut = self.spin_basin_cutoff.value()
        merge_d = self.spin_merge_dist.value()
        self.lbl_status.setText(f"Computing {self.combo_basin_method.currentText()}...")

        def _task():
            if method == "yu_trinkle":
                return (
                    "partition",
                    partition_basins_yu_trinkle(
                        self.primary_vol,
                        integrand=self.secondary_vol,
                        rho_cutoff=rho_cut,
                        merge_distance_ang=merge_d,
                    ),
                )
            if method == "hybrid_yu_trinkle":
                return (
                    "partition",
                    partition_basins_yu_trinkle(
                        self.primary_vol,
                        integrand=self.secondary_vol,
                        rho_cutoff=rho_cut,
                        merge_distance_ang=merge_d,
                        molden_path=self.molden_path,
                        trust_radius_bohr=0.45,
                    ),
                )
            if method in ("becke", "voronoi"):
                return (
                    "becke",
                    integrate_molden_becke_quadrature(
                        self.molden_path, partition_mode=method, grid_level=2
                    ),
                )
            from .multiwfn_analysis import compute_qtaim_basins_multiwfn

            return ("multiwfn", compute_qtaim_basins_multiwfn(self.molden_path, grid_quality=2))

        def _done(payload):
            kind, res = payload
            if kind == "partition":
                self.last_partition = res
                self.last_becke_result = None
                self._populate_basin_table_from_partition(res)
            elif kind == "becke":
                self.last_becke_result = res
                self._populate_basin_table_from_atoms(
                    res["atoms"], res["total_integral"], f"PySCF {res['mode'].title()}"
                )
            else:
                self.last_becke_result = res
                self._populate_basin_table_from_atoms(
                    res["atoms"], res["total_integral"], "Multiwfn Option 17"
                )
            self.lbl_status.setText("Basin partitioning & integration finished.")

        def _err(exc):
            QtWidgets.QMessageBox.warning(self, "Basin Integration Error", str(exc))
            self.lbl_status.setText("Basin integration failed.")

        run_in_background(
            self, "Basin Integration", "Partitioning space and integrating...", _task, _done, _err
        )

    def _populate_basin_table_from_partition(self, part: BasinPartitionResult) -> None:
        self.tbl_basins.setRowCount(len(part.basins))
        for r, b in enumerate(part.basins):
            atom_lbl = (
                f"{b.atom_symbol}{b.atom_index + 1}"
                if (b.atom_symbol and b.atom_index is not None)
                else "NNA"
            )
            q_str = f"{b.net_charge:+.4f}" if b.net_charge is not None else "—"
            sec_str = f"{b.secondary_integral:+.6f}" if b.secondary_integral is not None else "—"

            self.tbl_basins.setItem(r, 0, QtWidgets.QTableWidgetItem(str(b.basin_id)))
            self.tbl_basins.setItem(r, 1, QtWidgets.QTableWidgetItem(atom_lbl))
            self.tbl_basins.setItem(r, 2, QtWidgets.QTableWidgetItem(f"{b.population:.5f}"))
            self.tbl_basins.setItem(r, 3, QtWidgets.QTableWidgetItem(q_str))
            self.tbl_basins.setItem(r, 4, QtWidgets.QTableWidgetItem(sec_str))
            self.tbl_basins.setItem(r, 5, QtWidgets.QTableWidgetItem(f"{b.volume_ang3:.3f}"))
            self.tbl_basins.setItem(r, 6, QtWidgets.QTableWidgetItem(f"{b.max_value:.4e}"))

        sec_note = (
            f" | ∑Secondary = {part.total_secondary_integral:+.5f}"
            if part.total_secondary_integral is not None
            else ""
        )
        self.lbl_basin_summary.setText(
            f"{len(part.basins)} basins ({part.method}) | ∑N(Ω) = {part.total_integral:.5f} e | Vacuum = {part.vacuum_integral:.5e} e{sec_note}"
        )

    def _populate_basin_table_from_atoms(
        self, atoms: List[Dict[str, Any]], total_int: float, label: str
    ) -> None:
        self.tbl_basins.setRowCount(len(atoms))
        for r, a in enumerate(atoms):
            atom_lbl = f"{a['symbol']}{a['atom_index'] + 1}"
            q_val = a.get("charge")
            q_str = f"{q_val:+.4f}" if q_val is not None else "—"
            vol_val = a.get("volume_ang3")
            vol_str = f"{vol_val:.3f}" if vol_val is not None else "—"

            self.tbl_basins.setItem(r, 0, QtWidgets.QTableWidgetItem(str(r)))
            self.tbl_basins.setItem(r, 1, QtWidgets.QTableWidgetItem(atom_lbl))
            self.tbl_basins.setItem(r, 2, QtWidgets.QTableWidgetItem(f"{a['population']:.5f}"))
            self.tbl_basins.setItem(r, 3, QtWidgets.QTableWidgetItem(q_str))
            self.tbl_basins.setItem(r, 4, QtWidgets.QTableWidgetItem("—"))
            self.tbl_basins.setItem(r, 5, QtWidgets.QTableWidgetItem(vol_str))
            self.tbl_basins.setItem(r, 6, QtWidgets.QTableWidgetItem("—"))

        self.lbl_basin_summary.setText(
            f"{len(atoms)} atomic regions ({label}) | ∑N = {total_int:.5f} e"
        )

    def _on_show_basin_3d(self) -> None:
        if self.last_partition is None or self.primary_vol is None:
            QtWidgets.QMessageBox.information(
                self, "No Grid Basins", "Compute a Yu–Trinkle 3D grid basin partition first."
            )
            return
        row = self.tbl_basins.currentRow()
        if row < 0 or row >= len(self.last_partition.basins):
            row = 0
        b_id = self.last_partition.basins[row].basin_id
        mesh = build_basin_boundary_mesh(self.primary_vol, self.last_partition, b_id)
        if mesh is None:
            QtWidgets.QMessageBox.information(
                self, "Empty Mesh", f"Could not extract boundary mesh for basin {b_id}."
            )
            return
        self.surface_updated.emit([mesh], 0.55)
        self.lbl_status.setText(f"Showing 3D zero-flux boundary for basin {b_id}.")

    def _on_export_basin_cube(self) -> None:
        if self.last_partition is None or self.primary_vol is None:
            QtWidgets.QMessageBox.information(
                self, "No Grid Basins", "Compute a Yu–Trinkle 3D grid basin partition first."
            )
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Basin ID Map (.cube)", "basins.cube", "Gaussian Cube (*.cube)"
        )
        if not path:
            return
        try:
            export_basin_grid_cube(self.primary_vol, self.last_partition, path)
            self.lbl_status.setText(f"Exported basin map to {os.path.basename(path)}")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Export Error", str(exc))

    def _on_export_basin_csv(self) -> None:
        if self.tbl_basins.rowCount() == 0:
            QtWidgets.QMessageBox.information(self, "No Data", "Compute basins first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Basin Table (CSV)", "basin_integration.csv", "CSV (*.csv)"
        )
        if not path:
            return
        headers = [
            self.tbl_basins.horizontalHeaderItem(c).text()
            for c in range(self.tbl_basins.columnCount())
        ]
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(headers)
            for r in range(self.tbl_basins.rowCount()):
                w.writerow(
                    [
                        self.tbl_basins.item(r, c).text() if self.tbl_basins.item(r, c) else ""
                        for c in range(self.tbl_basins.columnCount())
                    ]
                )
        self.lbl_status.setText(f"Exported CSV to {os.path.basename(path)}")

    def _on_clear_3d(self) -> None:
        self.surface_updated.emit([], 1.0)
        self.lbl_status.setText("Cleared 3D overlay.")
