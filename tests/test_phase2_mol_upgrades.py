"""Regression tests for Milestone M2 (MOL-1..5) upgrades in AgyMolden."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from PyQt6 import QtCore, QtGui, QtWidgets


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# MOL-1: OpenGL 3.3+ Impostor-Sphere/Cylinder & SSAO Renderer (10,000+ atoms)
# ---------------------------------------------------------------------------
def test_mol1_impostor_shaders_and_10k_atom_geometry(qapp):
    from agymolden.viewer import MoleculeViewer
    from agymolden.viewer_meshes import (
        IMPOSTOR_CYLINDER_FRAG,
        IMPOSTOR_CYLINDER_VERT,
        IMPOSTOR_SPHERE_FRAG,
        IMPOSTOR_SPHERE_VERT,
        SSAO_FRAGMENT_SHADER,
        create_billboard_quad_mesh,
        create_fullscreen_quad_mesh,
    )

    for src in (
        IMPOSTOR_SPHERE_VERT,
        IMPOSTOR_SPHERE_FRAG,
        IMPOSTOR_CYLINDER_VERT,
        IMPOSTOR_CYLINDER_FRAG,
        SSAO_FRAGMENT_SHADER,
    ):
        assert "#version 330 core" in src

    assert "gl_FragDepth" in IMPOSTOR_SPHERE_FRAG
    assert "gl_FragDepth" in IMPOSTOR_CYLINDER_FRAG
    assert "u_enable_ssao" in SSAO_FRAGMENT_SHADER and "u_depth_cue" in SSAO_FRAGMENT_SHADER

    bv, bi = create_billboard_quad_mesh()
    assert len(bv) > 0 and len(bi) == 6
    fv, fi = create_fullscreen_quad_mesh()
    assert len(fv) > 0 and len(fi) == 6

    # Build a 10,050-atom synthetic crystal/grid (25 x 20 x 20 = 10,000 + 50)
    nx, ny, nz = 25, 20, 20
    xs, ys, zs = np.meshgrid(
        np.arange(nx) * 1.54,
        np.arange(ny) * 1.54,
        np.arange(nz) * 1.54,
        indexing="ij",
    )
    coords_10k = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    extra = np.column_stack([np.arange(50) * 1.54, np.zeros(50), np.full(50, -2.0)])
    coords_10k = np.vstack([coords_10k, extra])
    symbols_10k = ["C"] * len(coords_10k)
    assert len(symbols_10k) == 10050

    viewer = MoleculeViewer()
    viewer.set_molecule(symbols_10k, coords_10k)
    assert viewer.should_use_impostors() is True
    # Even if user toggles enable_impostors=False, >= 2,000 atoms keeps impostors active
    viewer.enable_impostors = False
    assert viewer.should_use_impostors() is True

    sphere_inst, cyl_inst = viewer.build_impostor_geometry()
    assert len(sphere_inst) == 10050
    assert cyl_inst.ndim == 2 and cyl_inst.shape[1] == 11
    assert len(cyl_inst) > 0

    # Verify small molecule respects enable_impostors and depth_cue properties
    viewer.set_molecule(["O", "H", "H"], np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]))
    viewer.enable_impostors = False
    assert viewer.should_use_impostors() is False
    viewer.enable_impostors = True
    assert viewer.should_use_impostors() is True
    viewer.depth_cue = False
    assert viewer.use_depth_cueing is False
    viewer.depth_cue = True
    assert viewer.use_depth_cueing is True

    # Lighting dialog exposes Impostors & SSAO checkboxes
    from agymolden.dialog_lighting import LightingStudioDialog

    ldlg = LightingStudioDialog(viewer=viewer)
    assert ldlg.chk_impostors.isChecked() is True
    assert ldlg.chk_ssao.isChecked() is True
    ldlg.chk_impostors.setChecked(False)
    ldlg.chk_ssao.setChecked(False)
    assert viewer.enable_impostors is False
    assert viewer.enable_ssao is False
    ldlg.close()


# ---------------------------------------------------------------------------
# MOL-2: SEQCROW-Style Steric & Catalysis Descriptors + 3D Overlay
# ---------------------------------------------------------------------------
def test_mol2_sterics_descriptors_and_3d_overlay(qapp):
    from agymolden.dialog_steric_descriptors import StericDescriptorsDialog
    from agymolden.dialog_sterics import StericsDialog
    from agymolden.sterics import (
        build_steric_overlay_data,
        compute_buried_volume,
        compute_sterimol,
        compute_tolman_cone_angle,
    )
    from agymolden.viewer import MoleculeViewer

    # Simple Pd-P(Me)3-like geometry
    symbols = ["Pd", "P", "C", "C", "C", "H", "H", "H"]
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.3],
            [1.5, 0.0, 3.2],
            [-0.75, 1.3, 3.2],
            [-0.75, -1.3, 3.2],
            [2.1, 0.5, 3.9],
            [-1.1, 1.9, 3.9],
            [-1.1, -1.9, 3.9],
        ],
        dtype=float,
    )

    v_with_h = compute_buried_volume(symbols, coords, center_idx=0, sphere_radius=3.5, z_axis_atoms=(0, 1), include_hydrogens=True)
    v_no_h = compute_buried_volume(symbols, coords, center_idx=0, sphere_radius=3.5, z_axis_atoms=(0, 1), include_hydrogens=False)
    assert v_with_h.percent_v_bur >= v_no_h.percent_v_bur > 0.0
    assert set(v_with_h.quadrants.keys()) == {"Q1_NE", "Q2_NW", "Q3_SW", "Q4_SE"}

    sm = compute_sterimol(symbols, coords, atom_base_idx=0, atom_substituent_idx=1)
    assert sm.l_value > 3.0 and sm.b5_value >= sm.b1_value > 0.0

    cone = compute_tolman_cone_angle(symbols, coords, center_idx=0, attached_idx=1)
    assert cone > 20.0

    overlay = build_steric_overlay_data(
        symbols, coords, center_idx=0, attached_idx=1, vbur_result=v_with_h, sterimol_result=sm, cone_angle_deg=cone
    )
    assert overlay["percent_v_bur"] == pytest.approx(v_with_h.percent_v_bur)
    assert overlay["cone_angle_deg"] == pytest.approx(cone)

    viewer = MoleculeViewer()
    viewer.set_molecule(symbols, coords)

    # StericsDialog wiring
    dlg1 = StericsDialog(symbols=symbols, coords=coords, viewer=viewer)
    assert hasattr(dlg1, "chk_include_h")
    assert hasattr(dlg1, "chk_3d_overlay")
    dlg1.chk_3d_overlay.setChecked(True)
    assert viewer.show_steric_overlay is True
    assert viewer.steric_overlay is not None

    # Render overlay onto QImage painter to verify zero painter crashes
    img = QtGui.QImage(640, 480, QtGui.QImage.Format.Format_ARGB32)
    painter = QtGui.QPainter(img)
    mvp = QtGui.QMatrix4x4()
    mvp.ortho(-5.0, 5.0, -5.0, 5.0, -10.0, 10.0)
    viewer._draw_steric_overlay(painter, mvp, 640, 480, is_white_vp=False)
    painter.end()

    dlg1.chk_3d_overlay.setChecked(False)
    assert viewer.show_steric_overlay is False
    dlg1.close()

    # StericDescriptorsDialog wiring
    dlg2 = StericDescriptorsDialog(symbols=symbols, coords=coords, viewer=viewer)
    assert hasattr(dlg2, "chk_3d_overlay")
    dlg2.chk_3d_overlay.setChecked(True)
    assert viewer.show_steric_overlay is True
    assert viewer.steric_overlay is not None
    dlg2.close()


# ---------------------------------------------------------------------------
# MOL-3: Q-Chem, NWChem, Quantum ESPRESSO, VASP, ADF/AMS + NMR Plotter
# ---------------------------------------------------------------------------
def test_mol3_multi_engine_parsers_and_output_viewer_nmr(qapp, tmp_path):
    from agymolden.dialog_output_viewer import QMOutputViewerDialog
    from agymolden.qm_log_parser import parse_qm_logfile

    # 1. Q-Chem fixture
    qchem_log = tmp_path / "qchem_nmr.out"
    qchem_log.write_text(
        """\
Welcome to Q-Chem
A Quantum Leap Into The Future Of Chemistry
Standard Nuclear Orientation (Angstroms)
I     Atom           X                Y                Z
----------------------------------------------------------------
1      O        0.000000         0.000000         0.117300
2      H        0.000000         0.757200        -0.469200
3      H        0.000000        -0.757200        -0.469200
----------------------------------------------------------------
Total energy in the final basis set = -76.42150123

Frequency:        1645.21      3810.45      3920.12
IR Intens:          72.10        5.30        42.80
               X      Y      Z        X      Y      Z        X      Y      Z
  1   O      0.00   0.00   0.07     0.00   0.00   0.05     0.00   0.07   0.00
  2   H      0.00   0.43  -0.56     0.00   0.58  -0.41     0.00   0.58  -0.41
  3   H      0.00  -0.43  -0.56     0.00  -0.58  -0.41     0.00   0.58   0.41

Nuclear Magnetic Shieldings (ppm)
Atom  1 (O):  Isotropic =   312.400   Anisotropy =   38.500
Atom  2 (H):  Isotropic =    30.850   Anisotropy =   12.100
Atom  3 (H):  Isotropic =    30.850   Anisotropy =   12.100
""",
        encoding="utf-8",
    )
    res_qc = parse_qm_logfile(str(qchem_log))
    assert res_qc.program_name == "Q-Chem"
    assert res_qc.symbols == ["O", "H", "H"]
    assert len(res_qc.trajectory_energies) == 1
    assert res_qc.vibrational_analysis is not None and res_qc.vibrational_analysis.n_modes == 3
    assert res_qc.nmr_shieldings and len(res_qc.nmr_shieldings) == 3

    # 2. NWChem fixture
    nw_log = tmp_path / "nwchem_nmr.out"
    nw_log.write_text(
        """\
Northwest Computational Chemistry Package (NWChem)
Output coordinates in angstroms (scale by  1.889725989 to convert to a.u.)

  No.       Tag          Charge          X              Y              Z
 ---- ---------------- ---------- -------------- -------------- --------------
    1 C                    6.0000     0.00000000     0.00000000     0.00000000
    2 H                    1.0000     0.00000000     0.00000000     1.08900000

Total DFT energy =      -40.51839210
 P.Frequency        1345.10     3050.25

NWChem NMR Shielding Analysis
Atom:    1  C
   isotropic =   189.4200   anisotropy =    0.0000
Atom:    2  H
   isotropic =    31.6500   anisotropy =    8.2000
""",
        encoding="utf-8",
    )
    res_nw = parse_qm_logfile(str(nw_log))
    assert res_nw.program_name == "NWChem"
    assert res_nw.symbols == ["C", "H"]
    assert len(res_nw.trajectory_energies) == 1
    assert res_nw.vibrational_analysis is not None and res_nw.vibrational_analysis.n_modes == 2
    assert res_nw.nmr_shieldings and len(res_nw.nmr_shieldings) == 2

    # 3. Quantum ESPRESSO fixture
    qe_log = tmp_path / "qe_pw.out"
    qe_log.write_text(
        """\
Program PWSCF v.7.2 starts on  1Jan2026 at 12:00:00
CELL_PARAMETERS (angstrom)
   5.430000   0.000000   0.000000
   0.000000   5.430000   0.000000
   0.000000   0.000000   5.430000
ATOMIC_POSITIONS (angstrom)
Si       0.000000000   0.000000000   0.000000000
Si       1.357500000   1.357500000   1.357500000

!    total energy              =     -15.84210000 Ry
     freq (    1) =      15.500000 [THz] =     517.024321 [cm-1]
Atom   1 (Si)  Total sigma:   480.25
Atom   2 (Si)  Total sigma:   480.25
""",
        encoding="utf-8",
    )
    res_qe = parse_qm_logfile(str(qe_log))
    assert res_qe.program_name == "Quantum ESPRESSO"
    assert res_qe.symbols == ["Si", "Si"]
    assert len(res_qe.trajectory_energies) == 1
    assert res_qe.vibrational_analysis is not None and res_qe.vibrational_analysis.n_modes == 1
    assert res_qe.nmr_shieldings and len(res_qe.nmr_shieldings) == 2

    # 4. VASP POSCAR + OUTCAR fixtures
    poscar = tmp_path / "POSCAR"
    poscar.write_text(
        """\
Silicon diamond cell
1.0
  5.43 0.00 0.00
  0.00 5.43 0.00
  0.00 0.00 5.43
Si C
1 1
Direct
  0.00 0.00 0.00
  0.25 0.25 0.25
""",
        encoding="utf-8",
    )
    res_pos = parse_qm_logfile(str(poscar))
    assert res_pos.program_name == "VASP"
    assert res_pos.symbols == ["Si", "C"]
    assert np.allclose(res_pos.trajectory_coords[0][1], [1.3575, 1.3575, 1.3575])

    outcar = tmp_path / "OUTCAR"
    outcar.write_text(
        """\
 vasp.6.4.1 25Jan23
   VRHFIN =C: s2p2
   VRHFIN =H: 1s1
   ions per type =               1   1
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.000100      0.000000      0.000000
      1.09000      0.00000      0.00000        -0.000100      0.000000      0.000000
 -----------------------------------------------------------------------------------
  free  energy   TOTEN  =       -10.254321 eV

   1 f  =   90.123456 THz   566.262375 2PiTHz 3006.191234 cm-1   372.720312 meV
            X         Y         Z           dx          dy          dz
      0.000000  0.000000  0.000000     0.100000    0.000000    0.000000
      1.090000  0.000000  0.000000    -0.900000    0.000000    0.000000

 CHEMICAL SHIELDING TENSORS (NMR)
  ion  1 (C):  isotropic = 185.20  anisotropy = 10.50
  ion  2 (H):  isotropic = 31.10   anisotropy = 5.20
""",
        encoding="utf-8",
    )
    res_outcar = parse_qm_logfile(str(outcar))
    assert res_outcar.program_name == "VASP"
    assert res_outcar.symbols == ["C", "H"]
    assert len(res_outcar.trajectory_energies) == 1
    assert res_outcar.vibrational_analysis is not None and res_outcar.vibrational_analysis.n_modes == 1
    assert res_outcar.nmr_shieldings and len(res_outcar.nmr_shieldings) == 2

    # 5. ADF / AMS fixture
    adf_log = tmp_path / "adf_nmr.out"
    adf_log.write_text(
        """\
Amsterdam Modeling Suite (AMS) / Amsterdam Density Functional (ADF)
 Coordinates (Cartesian)
   Atom         X           Y           Z
 --------------------------------------------
   1 C      0.000000    0.000000    0.000000
   2 O      0.000000    0.000000    1.128000

 Total Bonding Energy:  -0.543210 hartree
 Vibrations
   1   2143.20    65.40
 NMR Shielding Summary
 Nucleus   1 (C)   Isotropic shielding:   -8.40 ppm
 Nucleus   2 (O)   Isotropic shielding:  -42.10 ppm
""",
        encoding="utf-8",
    )
    res_adf = parse_qm_logfile(str(adf_log))
    assert res_adf.program_name == "ADF / AMS"
    assert res_adf.symbols == ["C", "O"]
    assert len(res_adf.trajectory_energies) == 1
    assert res_adf.vibrational_analysis is not None and res_adf.vibrational_analysis.n_modes == 1
    assert res_adf.nmr_shieldings and len(res_adf.nmr_shieldings) == 2

    # 6. QMOutputViewerDialog hierarchical tree + 1-click "Plot NMR Spectrum" -> NMRDialog
    ov = QMOutputViewerDialog(file_path=str(qchem_log))
    assert "Q-Chem" in ov.lbl_engine_badge.text()
    assert ov.tree_parsed.topLevelItemCount() >= 4
    assert ov.btn_plot_nmr.isEnabled() is True
    nmr_dlg = ov._on_plot_nmr_clicked()
    assert nmr_dlg is not None
    assert len(nmr_dlg.current_peaks) >= 2
    assert nmr_dlg.current_spectrum is not None
    nmr_dlg.close()
    ov.close()


# ---------------------------------------------------------------------------
# MOL-4: Live 3D Symmetry Element Overlay (C_n axes, sigma planes, i)
# ---------------------------------------------------------------------------
def test_mol4_symmetry_3d_overlay_and_dialogs(qapp):
    from agymolden.dialog_symmetry import SymmetryDialog
    from agymolden.dialog_symmetry_matrices import SymmetryMatricesDialog
    from agymolden.symmetry import find_symmetry_operations
    from agymolden.symmetry_tools import extract_symmetry_elements_3d
    from agymolden.viewer import MoleculeViewer

    # H2O -> C2v (C2 axis + 2 sigma planes, no inversion center)
    h2o_syms = ["O", "H", "H"]
    h2o_coords = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
    ov_h2o = extract_symmetry_elements_3d(h2o_syms, h2o_coords, tol=0.15)
    assert ov_h2o["point_group"] == "C2v"
    assert len(ov_h2o["cn_axes"]) >= 1
    assert len(ov_h2o["sigma_planes"]) >= 2
    assert ov_h2o["inversion_center"]["present"] is False

    # Benzene -> D6h (inversion center present)
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    bz_coords = []
    bz_syms = []
    for a in angles:
        bz_syms.append("C")
        bz_coords.append([1.39 * np.cos(a), 1.39 * np.sin(a), 0.0])
    for a in angles:
        bz_syms.append("H")
        bz_coords.append([2.47 * np.cos(a), 2.47 * np.sin(a), 0.0])
    bz_arr = np.asarray(bz_coords)
    ov_bz = extract_symmetry_elements_3d(bz_syms, bz_arr, tol=0.15)
    assert ov_bz["point_group"] == "D6h"
    assert len(ov_bz["cn_axes"]) >= 1
    assert len(ov_bz["sigma_planes"]) >= 1
    assert ov_bz["inversion_center"]["present"] is True

    viewer = MoleculeViewer()
    viewer.set_molecule(bz_syms, bz_arr)

    sym_dlg = SymmetryDialog(bz_syms, bz_arr, viewer=viewer)
    sym_dlg.chk_3d_sym.setChecked(True)
    assert viewer.show_symmetry_elements is True
    assert viewer.symmetry_overlay is not None

    # Exercise 2D QPainter symmetry element rendering directly
    img = QtGui.QImage(640, 480, QtGui.QImage.Format.Format_ARGB32)
    painter = QtGui.QPainter(img)
    mvp = QtGui.QMatrix4x4()
    mvp.ortho(-5.0, 5.0, -5.0, 5.0, -10.0, 10.0)
    viewer._draw_symmetry_overlay(painter, mvp, 640, 480, is_white_vp=False)
    painter.end()

    sym_dlg.chk_3d_sym.setChecked(False)
    assert viewer.show_symmetry_elements is False
    sym_dlg.close()

    # SymmetryMatricesDialog checkbox toggle
    class _DummyParent(QtWidgets.QWidget):
        def __init__(self, v):
            super().__init__()
            self.viewer = v

    dp = _DummyParent(viewer)
    sym_res = find_symmetry_operations(bz_syms, bz_arr, tolerance=0.15)
    mat_dlg = SymmetryMatricesDialog(parent=dp, sym_res=sym_res)
    mat_dlg.chk_3d_sym.setChecked(True)
    assert viewer.show_symmetry_elements is True
    assert viewer.symmetry_overlay["point_group"] == sym_res.symbol
    mat_dlg.close()
    dp.close()


# ---------------------------------------------------------------------------
# MOL-5: Startup Trim Regression + Preferences & Shortcut Customization
# ---------------------------------------------------------------------------
def test_mol5_startup_deferred_imports():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import sys; "
        "import agymolden, agymolden.main_window; "
        "bad = [m for m in ('matplotlib', 'scipy', 'OpenGL.GL') "
        "if m in sys.modules or any(k.startswith(m + '.') for k in sys.modules)]; "
        "assert not bad, f'Eager imports detected on startup: {bad}'"
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_mol5_preferences_and_custom_shortcuts(qapp):
    from agymolden import ui_scale
    from agymolden.dialog_preferences import PreferencesDialog
    from agymolden.main_window import MainWindow
    from agymolden.mw_theme_and_shortcuts import ThemeAndShortcutsMixin
    from agymolden.session_state import get_settings

    s = get_settings("Preferences")
    s_agy = get_settings("AgyMol")
    saved_keys = [
        "viewport/background",
        "viewport/show_labels",
        "viewport/show_indices",
        "viewport/msaa",
        "viewport/modern_shaders",
        "viewport/impostors",
        "viewport/ssao",
        "viewport/depth_cue",
        "viewport/symmetry_overlay",
        "viewport/mouse_mode",
        "export/default_dpi",
        "calc/default_engine",
        "calc/nprocs",
        "calc/memory",
        "calc/sym_tol",
        *[f"shortcuts/{sc_key}" for sc_key, _, _, _ in ThemeAndShortcutsMixin.CUSTOM_SHORTCUT_SPECS],
    ]
    backup = {k: s.value(k) for k in saved_keys}
    agy_keys = ["ui/font_size_pt", "ui/scale_factor"]
    agy_backup = {k: s_agy.value(k) for k in agy_keys}

    orig_font = QtGui.QFont(qapp.font())
    orig_app_qss = qapp.styleSheet()
    orig_app_pal = QtGui.QPalette(qapp.palette())
    orig_icon_theme = QtGui.QIcon.themeName()
    orig_font_pt = ui_scale._current_font_pt
    orig_base_qss = qapp.property("_agymolden_base_qss")
    orig_scaled_qss = qapp.property("_agymolden_scaled_qss")

    mw = None
    pref = None
    try:
        mw = MainWindow()
        assert hasattr(mw, "act_toggle_impostors")
        assert hasattr(mw, "act_toggle_ssao")
        assert hasattr(mw, "act_toggle_depth_cue")
        assert hasattr(mw, "act_toggle_symmetry_overlay")

        pref = PreferencesDialog(mw)
        pref.chk_modern_shaders.setChecked(False)
        pref.chk_ssao.setChecked(False)
        pref.chk_depth_cue.setChecked(False)
        pref.chk_sym_overlay.setChecked(True)
        pref.shortcut_edits["toggle_symmetry_overlay"].setKeySequence(
            QtGui.QKeySequence("Alt+Shift+S")
        )
        pref._save_settings()

        assert mw.viewer.enable_impostors is False
        assert mw.viewer.enable_ssao is False
        assert mw.viewer.depth_cue is False
        assert mw.viewer.show_symmetry_elements is True
        assert mw.act_toggle_symmetry_overlay.shortcut().toString() == "Alt+Shift+S"

        pref._reset_shortcut_defaults()
        pref._save_settings()
        assert mw.act_toggle_symmetry_overlay.shortcut().toString() == "Alt+Shift+Y"
    finally:
        if pref is not None:
            pref.close()
            pref.deleteLater()
        if mw is not None:
            mw.close()
            mw.deleteLater()
        for k, v in backup.items():
            if v is None:
                s.remove(k)
            else:
                s.setValue(k, v)
        s.sync()
        for k, v in agy_backup.items():
            if v is None:
                s_agy.remove(k)
            else:
                s_agy.setValue(k, v)
        s_agy.sync()
        ui_scale._current_font_pt = orig_font_pt
        qapp.setFont(orig_font)
        qapp.setPalette(orig_app_pal)
        qapp.setProperty("_agymolden_base_qss", orig_base_qss)
        qapp.setProperty("_agymolden_scaled_qss", orig_scaled_qss)
        qapp.setStyleSheet(orig_app_qss)
        if orig_icon_theme:
            QtGui.QIcon.setThemeName(orig_icon_theme)
        qapp.processEvents()
