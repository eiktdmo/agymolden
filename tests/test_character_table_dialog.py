"""Tests for the non-modal Point Group Character Table dialog."""

import pytest
from PyQt6 import QtWidgets

from agymolden.dialog_character_table import (
    BASIS_FUNCTIONS,
    CharacterTableDialog,
    get_all_character_tables,
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_every_point_group_has_complete_basis_functions():
    """Every irrep in every supported character table must have linear/rot + quadratic basis data."""
    tables = get_all_character_tables()
    assert "C2v" in tables
    assert "D4h" in tables
    assert "Td" in tables
    assert "Oh" in tables

    for pg, tbl in tables.items():
        assert pg in BASIS_FUNCTIONS, f"Missing BASIS_FUNCTIONS for point group {pg}"
        for irrep in tbl["irreps"]:
            assert irrep in BASIS_FUNCTIONS[pg], f"Missing basis entry for {pg}:{irrep}"
            lin_rot, quad, ir_act, raman_act = BASIS_FUNCTIONS[pg][irrep]
            assert isinstance(lin_rot, str) and lin_rot
            assert isinstance(quad, str) and quad
            assert isinstance(ir_act, bool)
            assert isinstance(raman_act, bool)


def test_character_table_dialog_renders_and_selects_irrep(qapp):
    """CharacterTableDialog must be non-modal and display linear/rot, quadratic, and activity columns."""
    dlg = CharacterTableDialog(initial_group="C2v")
    try:
        assert not dlg.isModal()
        assert dlg.combo_group.currentText() == "C2v"
        assert dlg.table.rowCount() == 4  # A1, A2, B1, B2
        # Columns: Irrep + 4 classes + Linear/Rot + Quadratic + Activity = 8
        assert dlg.table.columnCount() == 8
        assert "R" in dlg.table.horizontalHeaderItem(5).text()
        assert "Quadratic" in dlg.table.horizontalHeaderItem(6).text()
        assert dlg.table.item(2, 0).text() == "B1"
        assert "x" in dlg.table.item(2, 5).text()
        assert "xz" in dlg.table.item(2, 6).text()

        # Selecting a row updates the LCAO/vibrational readout
        dlg.table.selectRow(2)
        qapp.processEvents()
        assert "B1" in dlg.lbl_readout.text()
        assert "IR-active" in dlg.lbl_readout.text()

        # Switching to Oh works cleanly
        dlg.set_point_group("Oh")
        assert dlg.table.rowCount() == 10
        assert "h = 48" in dlg.lbl_order.text()
    finally:
        dlg.close()


def test_mainwindow_character_table_buttons_open_non_modally(qapp):
    """Symmetry, Vibrations, and Orbitals tabs must expose Character Table buttons."""
    from agymolden.main_window import MainWindow

    win = MainWindow()
    win.viewer.initializeGL = lambda: None
    win.viewer.paintGL = lambda: None
    win.viewer.resizeGL = lambda *a: None
    try:
        assert hasattr(win, "btn_vib_char_table")
        assert hasattr(win, "btn_sym_char_table")
        assert hasattr(win, "btn_mo_char_table")

        dlg = win._on_open_character_table("D3h")
        assert dlg is not None
        assert not dlg.isModal()
        assert dlg.combo_group.currentText() == "D3h"
        dlg.close()
    finally:
        win.close()
