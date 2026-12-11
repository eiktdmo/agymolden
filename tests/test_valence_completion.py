"""Regression tests for valence completion with Adjust H on (single-valence, halogens, Be, Group 1/2)."""

from __future__ import annotations

import numpy as np
import pytest

from agymolden.forcefield import DEFAULT_VALENCES, adjust_hydrogens_to_valence
from agymolden.topology import fix_valence_explicit


@pytest.mark.parametrize(
    "elem,expected_h",
    [
        ("H", 1),
        ("Li", 1),
        ("Na", 1),
        ("K", 1),
        ("Be", 2),
        ("Mg", 2),
        ("B", 3),
        ("C", 4),
        ("N", 3),
        ("O", 2),
        ("F", 1),
        ("Cl", 1),
        ("Br", 1),
        ("I", 1),
    ],
)
def test_fix_valence_explicit_completes_isolated_atom(elem, expected_h):
    syms, coords, bonds, _bo = fix_valence_explicit(
        [elem],
        np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        [],
        add_h=True,
    )
    assert len(syms) == 1 + expected_h
    assert syms[0] == elem
    assert syms[1:] == ["H"] * expected_h
    assert len(bonds) == expected_h
    # Re-running fix_valence_explicit must preserve the diatomic / hydride bonds
    syms2, _coords2, bonds2, _bo2 = fix_valence_explicit(syms, coords, bonds, add_h=True)
    assert syms2 == syms
    assert len(bonds2) == expected_h


def test_fix_valence_explicit_does_not_over_hydrogenate_bonded_halogen():
    syms, coords, bonds, _bo = fix_valence_explicit(
        ["C", "F"],
        np.array([[0.0, 0.0, 0.0], [1.35, 0.0, 0.0]], dtype=np.float64),
        [(0, 1)],
        add_h=True,
    )
    # C gets 3 H (CH3F); F already has 1 bond so it gets 0 H
    assert syms.count("H") == 3
    assert len(bonds) == 4


def test_fix_valence_explicit_strips_spurious_h_h_bond_on_polyvalent_molecule():
    syms, _coords, bonds, _bo = fix_valence_explicit(
        ["C", "H", "H"],
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        [(0, 1), (0, 2), (1, 2)],
        add_h=False,
    )
    assert (1, 2) not in bonds
    assert (0, 1) in bonds and (0, 2) in bonds


@pytest.mark.parametrize(
    "elem,expected_h", [("Li", 1), ("Be", 2), ("F", 1), ("Cl", 1), ("Br", 1), ("I", 1)]
)
def test_adjust_hydrogens_to_valence_main_group(elem, expected_h):
    assert elem in DEFAULT_VALENCES
    syms, coords = adjust_hydrogens_to_valence(
        [elem],
        np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
    )
    assert len(syms) == 1 + expected_h
    assert syms[0] == elem
    assert syms[1:] == ["H"] * expected_h
    assert coords.shape == (1 + expected_h, 3)


def test_double_click_atom_suppresses_trailing_move_and_release(qapp, monkeypatch):
    """Real Qt double-click sequence must emit atom_double_clicked once and not orbit or re-trigger drag."""
    from PyQt6 import QtCore, QtGui, QtWidgets

    from agymolden.viewer import MoleculeViewer

    viewer = MoleculeViewer()
    viewer.resize(400, 300)
    viewer.set_molecule(["C"], np.array([[0.0, 0.0, 0.0]], dtype=np.float64), [])
    monkeypatch.setattr(viewer, "_pick_atom", lambda _pos, tolerance_px=32.0: 0)

    dbl_hits = []
    drag_hits = []
    viewer.atom_double_clicked.connect(lambda idx: dbl_hits.append(idx))
    viewer.quick_add_atom_dragged.connect(lambda idx, dx, dy: drag_hits.append((idx, dx, dy)))

    rot_before = (viewer.rot_x, viewer.rot_y)
    pt = QtCore.QPointF(200.0, 150.0)
    pt_moved = QtCore.QPointF(220.0, 165.0)

    # Full Qt double-click sequence: Press -> Release -> DblClick -> Move -> Release
    for etype, pos, btn, btns in [
        (
            QtCore.QEvent.Type.MouseButtonPress,
            pt,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        ),
        (
            QtCore.QEvent.Type.MouseButtonRelease,
            pt,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        ),
        (
            QtCore.QEvent.Type.MouseButtonDblClick,
            pt,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        ),
        (
            QtCore.QEvent.Type.MouseMove,
            pt_moved,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        ),
        (
            QtCore.QEvent.Type.MouseButtonRelease,
            pt_moved,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        ),
    ]:
        ev = QtGui.QMouseEvent(etype, pos, pos, btn, btns, QtCore.Qt.KeyboardModifier.NoModifier)
        QtWidgets.QApplication.sendEvent(viewer, ev)

    assert dbl_hits == [0]
    assert drag_hits == []
    assert (viewer.rot_x, viewer.rot_y) == rot_before
    viewer.deleteLater()


def test_double_click_p_with_h_no_adjust_h_adds_non_clashing_hydrogens(qapp):
    """Double-clicking P repeatedly with H brush (Adjust H off) must add distinct non-clashing H atoms."""
    from agymolden.main_window import MainWindow

    win = MainWindow()
    win.chk_auto_h.setChecked(False)
    win._commit_explicit_structure(
        ["P"],
        np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        [],
        {},
        relax_iters=0,
        add_h=False,
        fix_valence=False,
    )
    win._on_select_brush_element("H")

    # 1st, 2nd, 3rd double-click on P -> PH, PH2, PH3 with no clashing H atoms
    for expected_h in (1, 2, 3):
        win._on_atom_double_clicked(0)
        syms = [a.symbol for a in win.zatoms]
        assert syms == ["P"] + ["H"] * expected_h
        h_coords = win.coords[1:]
        for i in range(len(h_coords)):
            for j in range(i + 1, len(h_coords)):
                assert float(np.linalg.norm(h_coords[i] - h_coords[j])) > 1.2

    win.close()
    win.deleteLater()


def test_inspector_pane_close_and_detach_redock(qapp):
    """Inspector pane header must allow intuitive 1-click hide (✕) and detach/re-dock (↗/↙)."""
    from agymolden.main_window import MainWindow

    win = MainWindow()
    assert hasattr(win, "btn_close_inspector")
    assert hasattr(win, "btn_detach_inspector")

    # 1. Close button hides the inspector pane
    win.btn_close_inspector.click()
    assert win.right_stack.isHidden() is True

    # 2. Re-open and detach into floating window
    win._on_toggle_right_pane(True)
    assert win.right_stack.isHidden() is False
    win.btn_detach_inspector.click()
    assert getattr(win, "_detached_right_window", None) is not None
    assert win.btn_detach_inspector.text() == "↙"

    # 3. Click again to re-dock into main_splitter
    win.btn_detach_inspector.click()
    assert getattr(win, "_detached_right_window", None) is None
    assert win.btn_detach_inspector.text() == "↗"
    assert win.main_splitter.indexOf(win.right_stack) >= 0

    # 4. _open_inspector_tab reveals hidden Inspector and jumps to Vibrations / Symmetry / Orbitals
    win.btn_close_inspector.click()
    assert win.right_stack.isHidden() is True
    assert win.btn_toggle_right_pane.text() == "◧ Inspector"
    assert win._open_inspector_tab("vibrations") is True
    assert win.right_stack.isHidden() is False
    assert "vibrations" in win.tabs.tabText(win.tabs.currentIndex()).lower()

    win.close()
    win.deleteLater()


def test_qm_summary_card_displays_rich_properties_and_exports_text(qapp):
    """QMSummaryCardDialog must surface opt ΔE, forces, vibrations/IR peaks, charges, UV-Vis, NMR, and build_summary_text."""
    from types import SimpleNamespace

    from agymolden.dialog_summary_card import QMSummaryCardDialog
    from agymolden.qm_log_parser import QMLogParseResult

    vib = SimpleNamespace(frequencies=[1595.2, 3657.0, 3756.1], intensities=[72.5, 4.1, 55.2])
    res = QMLogParseResult(
        program_name="ORCA",
        symbols=["O", "H", "H"],
        trajectory_coords=[
            np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            np.array([[0.0, 0.0, 0.0], [0.958, 0.0, 0.0], [-0.24, 0.927, 0.0]]),
        ],
        trajectory_energies=[-76.4000 * 27.211386245988, -76.4050 * 27.211386245988],
        vibrational_analysis=vib,
        converged=True,
        charges=np.array([-0.68, 0.34, 0.34]),
        et_energies=[7.45, 9.12],
        et_oscs=[0.052, 0.110],
        homo_ev=-8.25,
        lumo_ev=1.75,
        dipole_debye=1.855,
        zpe_ha=0.0213,
        enthalpy_ha=-76.3800,
        gibbs_ha=-76.4015,
        trajectory_max_forces=[0.012, 0.00004],
        trajectory_rms_forces=[0.006, 0.00001],
        nmr_shieldings=[
            {"atom_index": 0, "symbol": "O", "sigma_iso": 325.4},
            {"atom_index": 1, "symbol": "H", "sigma_iso": 30.2},
            {"atom_index": 2, "symbol": "H", "sigma_iso": 30.2},
        ],
    )
    dlg = QMSummaryCardDialog(None, res, "/tmp/water_opt_freq.out", point_group="C2v")
    txt = dlg.build_summary_text()
    assert "H2O (3 atoms)" in txt
    assert "C2v" in txt
    assert "-76.40500000 Ha" in txt
    assert "ΔE =" in txt
    assert "Imaginary: 0" in txt
    assert "Charges: min O1 (-0.680)" in txt
    dlg.deleteLater()


def test_workspace_dock_widget_has_detach_redock_and_close_buttons(qapp):
    """All WorkspaceDockWidget panels must expose 1-click Detach/Re-dock (↗/↙) and Close (✕) buttons."""
    from PyQt6 import QtCore, QtWidgets

    from agymolden.dock_panels import WorkspaceDockWidget

    mw = QtWidgets.QMainWindow()
    dock = WorkspaceDockWidget("Test Panel", mw, object_name="dock_test")
    mw.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)

    assert dock.btn_detach_dock.text() == "↗"
    assert dock.btn_close_dock.text() == "✕"
    assert dock.isFloating() is False

    dock.btn_detach_dock.click()
    assert dock.isFloating() is True
    assert dock.btn_detach_dock.text() == "↙"

    dock.btn_detach_dock.click()
    assert dock.isFloating() is False
    assert dock.btn_detach_dock.text() == "↗"

    dock.setWindowTitle("Renamed Panel")
    assert dock._title_lbl.text() == "Renamed Panel"

    mw.close()
    mw.deleteLater()
