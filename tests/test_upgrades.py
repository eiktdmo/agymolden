"""Unit tests for AgyMolden upgrades (F6, F7, F10)."""
from __future__ import annotations

import numpy as np

from agymolden.bonding_analysis import charge_to_rgb
from agymolden.povray_export import export_povray
from agymolden.symmetry_tools import detect_point_group, symmetrize_inversion


def test_export_povray(tmp_path):
    out = tmp_path / "water.pov"
    export_povray(
        ["O", "H", "H"],
        [(0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)],
        [(0, 1), (0, 2)],
        out,
    )
    text = out.read_text(encoding="utf-8")
    assert "#version 3.7;" in text
    assert "sphere {" in text
    assert "cylinder {" in text


def test_detect_point_group_water_c2v():
    syms = ["O", "H", "H"]
    coords = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]])
    assert detect_point_group(syms, coords) == "C2v"


def test_symmetrize_inversion():
    syms = ["C", "C"]
    coords = np.array([[0.7, 0.0, 0.0], [-0.68, 0.0, 0.0]])
    sym = symmetrize_inversion(syms, coords, tol=0.2)
    center = sym.mean(axis=0)
    assert np.allclose((sym[0] - center) + (sym[1] - center), 0.0)


def test_charge_to_rgb():
    assert charge_to_rgb(0.0) == (1.0, 1.0, 1.0)
    r_pos, g_pos, b_pos = charge_to_rgb(0.5)
    assert r_pos > b_pos
    r_neg, g_neg, b_neg = charge_to_rgb(-0.5)
    assert b_neg > r_neg


def test_symmetry_dialog_import():
    from agymolden.dialog_symmetry import SymmetryDialog
    assert SymmetryDialog is not None
