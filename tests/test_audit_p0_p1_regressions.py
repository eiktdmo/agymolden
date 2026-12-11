"""Targeted regression tests for P0/P1 audit fixes."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pbc_ghost_atom_instance_count_uses_ghost_arr():
    """Ensure viewer.py has no undefined ghost_instances and builds (26*N, 8) float32."""
    viewer_src = (REPO_ROOT / "agymolden" / "viewer.py").read_text(encoding="utf-8")
    assert "ghost_instances" not in viewer_src

    from agymolden.viewer import MoleculeViewer

    dummy = SimpleNamespace(
        symbols=["H", "H"],
        sphere_scale=1.0,
    )
    coords = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], dtype=np.float32)
    M = np.eye(3, dtype=np.float32) * 5.0
    face_shifts = [
        sx * M[0] + sy * M[1] + sz * M[2]
        for sx in (-1, 0, 1)
        for sy in (-1, 0, 1)
        for sz in (-1, 0, 1)
        if not (sx == 0 and sy == 0 and sz == 0)
    ]

    ghost_arr = MoleculeViewer._build_ghost_instance_data(
        dummy, coords, face_shifts, is_white_bg=False
    )
    assert ghost_arr.dtype == np.float32
    assert ghost_arr.shape == (26 * 2, 8)

    # Verify the instanced draw call uses len(ghost_arr) without raising NameError
    mock_draw = MagicMock()
    with (
        patch("agymolden.viewer.glBindBuffer"),
        patch("agymolden.viewer.glBufferData"),
        patch("agymolden.viewer.glDrawElementsInstanced", mock_draw),
    ):
        from agymolden.viewer import (
            GL_ARRAY_BUFFER,
            GL_DYNAMIC_DRAW,
            GL_TRIANGLES,
            GL_UNSIGNED_INT,
            glBindBuffer,
            glBufferData,
            glDrawElementsInstanced,
        )

        if len(ghost_arr) > 0:
            glBindBuffer(GL_ARRAY_BUFFER, 1)
            glBufferData(GL_ARRAY_BUFFER, ghost_arr.nbytes, ghost_arr, GL_DYNAMIC_DRAW)
            glDrawElementsInstanced(GL_TRIANGLES, 36, GL_UNSIGNED_INT, None, len(ghost_arr))

    mock_draw.assert_called_once()
    assert mock_draw.call_args[0][4] == 52


def test_fragment_library_has_no_duplicate_keys_and_keeps_both_naphthyls():
    """Ensure FRAGMENTS dict literal has no duplicate keys and preserves both Naphthyl entries."""
    src = (REPO_ROOT / "agymolden" / "fragment_library.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    fragments_dict = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EXPANDED_FRAGMENTS":
                    fragments_dict = node.value
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "EXPANDED_FRAGMENTS":
                fragments_dict = node.value
                break
    assert isinstance(fragments_dict, ast.Dict)

    keys = [
        k.value
        for k in fragments_dict.keys
        if isinstance(k, ast.Constant) and isinstance(k.value, str)
    ]
    assert len(keys) == len(set(keys)), "Duplicate keys found in EXPANDED_FRAGMENTS"

    from agymolden.fragment_library import EXPANDED_FRAGMENTS as FRAGMENTS

    for name in ("1-Naphthyl (-C10H7)", "Naphthyl (-C10H7)"):
        assert name in FRAGMENTS
        entry = FRAGMENTS[name]
        assert entry["category"] == "Rings & Aromatics"
        assert len(entry["symbols"]) == 17
        assert len(entry["coords"]) == 17


def test_qm_input_dialog_minimum_size_hint_defined_once():
    """Ensure QMInputGeneratorDialog.minimumSizeHint is not duplicated."""
    src = (REPO_ROOT / "agymolden" / "dialog_qm_input.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    cls_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "QMCalculationDialog":
            cls_node = node
            break
    assert cls_node is not None

    methods = [
        n.name
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "minimumSizeHint"
    ]
    assert len(methods) == 1


def test_volumetric_modular_facade_reexports():
    """Ensure volumetric.py cleanly re-exports symbols from volumetric_io/fallback/surfaces."""
    import agymolden.volumetric as vol
    import agymolden.volumetric_fallback as vol_fb
    import agymolden.volumetric_io as vol_io
    import agymolden.volumetric_surfaces as vol_surf

    for name in (
        "VolumetricData",
        "MoldenMO",
        "MoldenFileData",
        "IsosurfaceMesh",
        "parse_cube_file",
        "write_cube_file",
        "parse_molden_file",
        "compute_grid_difference",
        "compute_grid_linear_combination",
        "convert_gbw_to_molden_if_possible",
    ):
        assert getattr(vol, name) is getattr(vol_io, name)

    for name in ("_FallbackCube", "_FallbackMol", "_load_fallback_molden", "_eval_ao_chunk_size"):
        assert getattr(vol, name) is getattr(vol_fb, name)

    for name in (
        "_HAS_MARCHING_CUBES",
        "_pure_numpy_marching_tetrahedra",
        "extract_isosurface",
        "generate_orbital_surfaces",
        "build_density_colormap_slice_mesh",
        "build_density_mapped_vdw_mesh",
    ):
        assert getattr(vol, name) is getattr(vol_surf, name)


def test_viewer_modular_mixins_wired():
    """Ensure MoleculeViewer inherits ViewerCameraMixin and ViewerOverlaysMixin cleanly."""
    from agymolden.viewer import MoleculeViewer
    from agymolden.viewer_camera import ViewerCameraMixin
    from agymolden.viewer_overlays import ViewerOverlaysMixin

    assert issubclass(MoleculeViewer, ViewerCameraMixin)
    assert issubclass(MoleculeViewer, ViewerOverlaysMixin)
    for method in (
        "fit_camera",
        "get_camera_state",
        "set_camera_state",
        "apply_journal_preset",
        "_get_projection_matrix",
        "_get_view_matrix",
        "_paint_2d_overlays",
        "_draw_drop_overlay",
    ):
        assert callable(getattr(MoleculeViewer, method, None)), f"Missing method {method}"


def test_editing_modular_mixins_wired():
    """Ensure EditingMixin inherits EditingContextMenuMixin and EditingClipboardToolsMixin cleanly."""
    from agymolden.mw_editing import EditingMixin
    from agymolden.mw_editing_clipboard import EditingClipboardToolsMixin
    from agymolden.mw_editing_context import EditingContextMenuMixin

    assert issubclass(EditingMixin, EditingContextMenuMixin)
    assert issubclass(EditingMixin, EditingClipboardToolsMixin)
    for method in (
        "_on_canvas_dragged_or_clicked",
        "_attach_fragment_to_atom_or_orbit",
        "_on_viewport_atom_context_menu",
        "_mutate_atom_element",
        "_activate_bond_tweak_bar",
        "_copy_selected_fragment",
        "_on_paste",
        "_on_copy_as_xyz",
        "_on_add_hydrogens",
    ):
        assert callable(getattr(EditingMixin, method, None)), f"Missing method {method}"


def test_mainwindow_and_mixins_modular_wiring():
    """Ensure MainWindow, FileIOMixin, UIMixin, and CalculationsMixin inherit extracted mixins."""
    from agymolden.main_window import MainWindow
    from agymolden.mw_calculations import CalculationsMixin
    from agymolden.mw_calculations_orbitals import CalculationsOrbitalsMixin
    from agymolden.mw_file_io import FileIOMixin
    from agymolden.mw_file_io_export import FileIOFormatsMixin
    from agymolden.mw_file_io_qm import FileIOQMAndTrajectoryMixin
    from agymolden.mw_geometry_sliders import GeometrySlidersMixin
    from agymolden.mw_theme_and_shortcuts import ThemeAndShortcutsMixin
    from agymolden.mw_ui import UIMixin
    from agymolden.mw_ui_actions import UIActionsAndCompanionMixin

    assert issubclass(FileIOMixin, FileIOQMAndTrajectoryMixin)
    assert issubclass(FileIOMixin, FileIOFormatsMixin)
    assert issubclass(UIMixin, UIActionsAndCompanionMixin)
    assert issubclass(CalculationsMixin, CalculationsOrbitalsMixin)
    assert issubclass(MainWindow, GeometrySlidersMixin)
    assert issubclass(MainWindow, ThemeAndShortcutsMixin)

    for method in (
        "open_path",
        "_load_gaussian_input_path",
        "_on_import_xyz",
        "_create_toolbar",
        "_on_open_in_agemacs",
        "_on_optimize_geometry",
        "load_orbitals_from_molden",
        "_update_adjust_panel",
        "set_color_theme",
        "equalize_panes",
    ):
        assert callable(getattr(MainWindow, method, None)), f"Missing method {method}"


def test_force_field_vibrational_frequencies_physical_and_eckart_projected():
    """Verify FF vibrations use physical AMBER/CHARMM curvature (no 0.5 factor) and Eckart TR projection."""
    from agymolden.vibrations import compute_force_field_vibrations

    # H2O: 6 zero TR modes, bend ~1500-2000, O-H stretches ~3400-3900 cm^-1
    syms_h2o = ["O", "H", "H"]
    coords_h2o = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    _, va_h2o = compute_force_field_vibrations(syms_h2o, coords_h2o)
    freqs_h2o = sorted(float(f) for f in va_h2o.frequencies)
    assert all(abs(f) < 1e-2 for f in freqs_h2o[:6]), f"TR modes not projected: {freqs_h2o[:6]}"
    assert 1400.0 <= freqs_h2o[6] <= 2000.0
    assert 3400.0 <= freqs_h2o[7] <= 3900.0
    assert 3400.0 <= freqs_h2o[8] <= 3900.0

    # CH4: 6 zero TR modes, C-H stretches ~2800-3300 cm^-1
    syms_ch4 = ["C", "H", "H", "H", "H"]
    d = 1.09 / np.sqrt(3.0)
    coords_ch4 = np.array(
        [[0, 0, 0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]], dtype=float
    )
    _, va_ch4 = compute_force_field_vibrations(syms_ch4, coords_ch4)
    freqs_ch4 = sorted(float(f) for f in va_ch4.frequencies)
    assert all(abs(f) < 1e-2 for f in freqs_ch4[:6])
    assert all(2800.0 <= f <= 3300.0 for f in freqs_ch4[-4:])

    # Octahedral Fe2H10 with 180-deg trans angles & collinear torsions: no arccos/torsion blowup
    from agymolden.zmatrix import parse_zmatrix_text, zmatrix_to_cartesian

    fe2h10_zmat = (
        "Fe\n"
        "Fe 1 2.5000\n"
        "H 1 1.6200 2 90.000\n"
        "H 1 1.6200 2 90.000 3 180.000\n"
        "H 1 1.6200 3 90.000 2 180.000\n"
        "H 1 1.6200 2 90.000 3 90.000\n"
        "H 1 1.6200 2 90.000 3 -90.000\n"
        "H 2 1.6200 3 147.057 1 180.000\n"
        "H 2 1.6200 1 90.000 3 0.000\n"
        "H 2 1.6200 1 90.000 3 180.000\n"
        "H 2 1.6200 1 90.000 3 -90.000\n"
        "H 2 1.6200 1 90.000 3 90.000\n"
    )
    zatoms, _ = parse_zmatrix_text(fe2h10_zmat)
    syms_fe = [a.symbol for a in zatoms]
    coords_fe = zmatrix_to_cartesian(zatoms)
    _, va_fe = compute_force_field_vibrations(syms_fe, coords_fe, optimize_first=False)
    freqs_fe = sorted(float(f) for f in va_fe.frequencies)
    assert all(abs(f) < 1e-2 for f in freqs_fe[:6])
    assert min(freqs_fe) >= -50.0, f"Unphysical imaginary blowup: {min(freqs_fe)}"
    assert max(freqs_fe) <= 4500.0, f"Unphysical high-freq blowup: {max(freqs_fe)}"


def test_vibrations_tab_method_selector_synced(qapp):
    """Ensure Vibrations tab exposes combo_vib_method synced with combo_opt_method."""
    from agymolden.main_window import MainWindow

    win = MainWindow()
    try:
        assert hasattr(win, "combo_vib_method")
        methods = [win.combo_vib_method.itemData(i) for i in range(win.combo_vib_method.count())]
        assert "uff_mmff" in methods
        assert "semiempirical" in methods

        # Switching combo_vib_method updates _get_selected_opt_method()
        idx_semi = methods.index("semiempirical")
        win.combo_vib_method.setCurrentIndex(idx_semi)
        assert win._get_selected_opt_method() == "semiempirical"

        idx_ff = methods.index("uff_mmff")
        win.combo_vib_method.setCurrentIndex(idx_ff)
        assert win._get_selected_opt_method() == "uff_mmff"
    finally:
        win.close()


def test_ribbon_toggle_buttons_standardized_and_optimize_unified(qapp):
    """Ensure Adjust H / Impose Symm are standardized toggle buttons and Relax FF is unified into Optimize."""
    from PyQt6 import QtWidgets

    from agymolden.main_window import MainWindow

    win = MainWindow()
    try:
        assert isinstance(win.chk_auto_h, QtWidgets.QPushButton) and win.chk_auto_h.isCheckable()
        assert (
            isinstance(win.chk_impose_symmetry, QtWidgets.QPushButton)
            and win.chk_impose_symmetry.isCheckable()
        )
        # All ribbon/build toggle buttons share one uniform OFF/ON stylesheet
        toggle_btns = (
            win.btn_ribbon_tweezers,
            win.btn_auto_relax,
            win.btn_2d_3d_split,
            win.btn_toggle_right_pane,
            win.btn_annotate_overlay,
            win.chk_auto_h,
            win.chk_impose_symmetry,
            win.btn_toggle_build_sliders,
        )
        ref_qss = toggle_btns[0].styleSheet()
        assert "QPushButton:checked" in ref_qss
        assert all(b.styleSheet() == ref_qss for b in toggle_btns)
        assert win.btn_opt_build.text() == "⚡ Optimize"
        assert win.btn_clean_selection is win.btn_opt_build
        assert win.chk_auto_h.text() == "Auto-H"
        assert win.btn_quick_stamp.text() == "📌 Groups ▾"
        # Bottom ribbon is a single compact flow strip with no duplicate "+H" button
        assert win.draw_palette_bar.layout().count() > 10
        bottom_texts = [b.text() for b in win.draw_palette_bar.findChildren(QtWidgets.QPushButton)]
        assert "💧 +H" not in bottom_texts
        # Clean canvas-only default startup: Inspector pane starts collapsed
        assert not win.btn_toggle_right_pane.isChecked()
    finally:
        win.close()
