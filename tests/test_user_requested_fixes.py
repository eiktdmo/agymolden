"""Regression tests for pen overlay, multi-cube arithmetic, Hückel studio, FF H-bonds, and Vibrations."""

import numpy as np
import pytest
from PyQt6 import QtCore, QtGui, QtWidgets


def test_annotation_overlay_arrow_esc_and_space_passthrough(qapp):
    from agymolden.annotation_overlay import (
        AnnotationOverlay,
        GlobalAnnotationShortcutFilter,
        get_or_create_overlay,
    )

    win = QtWidgets.QMainWindow()
    ed = QtWidgets.QPlainTextEdit()
    ed.setPlainText("\n".join(f"Line {i}" for i in range(120)))
    win.setCentralWidget(ed)
    win.resize(600, 400)
    win.show()

    ov = get_or_create_overlay(win)
    flt = GlobalAnnotationShortcutFilter(win)

    # Enable drawing and test Arrow tool
    ov.set_drawing_enabled(True)
    assert ov.is_drawing_enabled()
    ov.set_tool("arrow")
    ov._begin_stroke(QtCore.QPointF(20.0, 20.0))
    ov._extend_stroke(QtCore.QPointF(80.0, 60.0))
    ov._extend_stroke(QtCore.QPointF(120.0, 90.0))
    ov._end_stroke()
    assert ov.stroke_count() == 1
    assert ov._strokes[0].tool == "arrow"
    assert len(ov._strokes[0].points) == 2

    # Lock to text on QPlainTextEdit uses pixel offset, not raw block number
    ov.set_lock_to_text(True)
    ed.verticalScrollBar().setValue(0)
    _, sy0 = ov._doc_viewport_origin_and_scroll()
    ed.verticalScrollBar().setValue(10)
    _, sy10 = ov._doc_viewport_origin_and_scroll()
    assert (sy10 - sy0) > 50.0  # 10 lines * lineSpacing >> 10 pixels

    # Hold Space -> temporary passthrough; release Space -> drawing restored
    ev_space_down = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Space, QtCore.Qt.KeyboardModifier.NoModifier
    )
    assert flt.eventFilter(win, ev_space_down) is True
    assert ov.is_temp_passthrough() is True
    assert ov.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True

    ev_space_up = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyRelease,
        QtCore.Qt.Key.Key_Space,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    assert flt.eventFilter(win, ev_space_up) is True
    assert ov.is_temp_passthrough() is False
    assert ov.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents) is False

    # Esc closes pen
    ev_esc = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Escape, QtCore.Qt.KeyboardModifier.NoModifier
    )
    assert flt.eventFilter(win, ev_esc) is True
    assert ov.is_drawing_enabled() is False


def test_multi_cube_linear_combination_three_grids():
    from agymolden.volumetric import VolumetricData, compute_grid_linear_combination

    def _mk(val: float, name: str) -> VolumetricData:
        return VolumetricData(
            title=name,
            comment="",
            symbols=["H"],
            atom_coords=np.zeros((1, 3)),
            origin=np.zeros(3),
            voxels_x=3,
            voxels_y=3,
            voxels_z=3,
            step_x=np.array([0.5, 0.0, 0.0]),
            step_y=np.array([0.0, 0.5, 0.0]),
            step_z=np.array([0.0, 0.0, 0.5]),
            grid_data=np.full((3, 3, 3), val, dtype=np.float32),
        )

    ab = _mk(5.0, "AB")
    a = _mk(2.0, "A")
    b = _mk(1.5, "B")
    res = compute_grid_linear_combination([(ab, 1.0), (a, -1.0), (b, -1.0)], mode="linear")
    assert np.allclose(res.grid_data, 1.5, atol=1e-5)

    prod = compute_grid_linear_combination([(ab, 1.0), (a, 0.5), (b, 2.0)], mode="product")
    assert np.allclose(prod.grid_data, 5.0 * 1.0 * 3.0, atol=1e-5)


def test_huckel_heteroatom_dropdown_and_full_report(qapp):
    from agymolden.dialog_huckel import HuckelTeachingDialog

    dlg = HuckelTeachingDialog()

    # Benzene starts with 6 C atoms, 6 pi electrons
    assert dlg.spin_nelec.value() == 6
    report_txt = dlg.txt_report.toPlainText()
    assert "MOLECULAR ORBITAL ENERGIES" in report_txt
    assert "ATOMIC π-DENSITIES" in report_txt
    assert "π-BOND ORDERS" in report_txt
    assert "LCAO EIGENVECTOR MATRIX" in report_txt
    assert "SECULAR MATRIX H" in report_txt

    # Switch atom 0 to N (pyridine, 1e) via the dropdown
    combo = dlg.table_atoms.cellWidget(0, 1)
    assert isinstance(combo, QtWidgets.QComboBox)
    idx_n = combo.findText("N (pyridine, 1e)")
    assert idx_n >= 0
    combo.setCurrentIndex(idx_n)
    assert dlg._atoms[0][1] == "N"
    assert abs(dlg._atoms[0][2] - 0.5) < 1e-6


def test_force_field_water_dimer_hbond():
    from agymolden.forcefield import optimize_geometry_force_field

    syms = ["O", "H", "H", "O", "H", "H"]
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [3.1, 0.4, 0.1],
            [3.7, 0.9, 0.1],
            [3.5, -0.4, 0.1],
        ]
    )
    opt, _ = optimize_geometry_force_field(syms, coords)
    d_ho = float(np.linalg.norm(opt[1] - opt[3]))
    v1 = opt[0] - opt[1]
    v2 = opt[3] - opt[1]
    ang = float(
        np.degrees(
            np.arccos(
                np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
            )
        )
    )
    assert 1.75 <= d_ho <= 2.25
    assert ang >= 150.0


def test_mlip_optimization_accepts_strict_bonds():
    from agymolden.mlip_engine import optimize_geometry_mlip

    syms = ["O", "H", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    opt_coords, final_e, props = optimize_geometry_mlip(
        syms,
        coords,
        user_bonds=[(0, 1), (0, 2)],
        max_iter=20,
        strict_bonds=True,
        user_bond_orders={(0, 1): 1, (0, 2): 1},
    )
    assert opt_coords.shape == (3, 3)
    assert isinstance(final_e, float)
    assert "mlip_backend" in props


def test_huckel_3d_mo_grid_generation():
    from agymolden.dialog_huckel import HUCKEL_PRESETS, build_huckel_3d_mo_grid, solve_huckel
    from agymolden.volumetric import generate_orbital_surfaces

    atoms, bonds, _nref = HUCKEL_PRESETS["Benzene (C6H6)"]
    res = solve_huckel([a[2] for a in atoms], bonds, 6)
    vol = build_huckel_3d_mo_grid(atoms, res["coeffs"][:, 0], mo_label="Benzene ψ1", grid_pts=24)
    assert vol.grid_data.shape == (24, 24, 24) or vol.grid_data.ndim == 3
    assert float(np.max(vol.grid_data)) > 0.1
    assert float(np.min(vol.grid_data)) < -0.1
    meshes = generate_orbital_surfaces(vol, isovalue=0.04)
    assert len(meshes) == 2  # positive (+) and negative (-) 2p_z lobes


def test_huckel_opens_with_canvas_molecule(qapp):
    from types import SimpleNamespace

    from agymolden.dialog_huckel import HuckelTeachingDialog

    parent = QtWidgets.QWidget()
    parent.zatoms = [SimpleNamespace(symbol="C"), SimpleNamespace(symbol="O")]
    parent.coords = np.array([[0.0, 0.0, 0.0], [1.21, 0.0, 0.0]])
    dlg = HuckelTeachingDialog(parent)
    assert len(dlg._atoms) == 2
    assert [a[1] for a in dlg._atoms] == ["C", "O"]
