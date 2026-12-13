"""Regression tests for ORCA 7.0 keywords/parser, chemfig export, figure recipes, and headless PNG render."""

from __future__ import annotations

import tempfile
from pathlib import Path

from agymolden.orca7_and_viby import (
    ORCA7_KEYWORDS,
    atoms_to_chemfig,
    is_orca7_keyword,
    load_figure_recipe,
    parse_orca7_features,
    render_headless_png,
    save_figure_recipe,
)


def test_orca7_keywords_and_log_parser() -> None:
    assert is_orca7_keyword("SURFF")
    assert is_orca7_keyword("!SmartSCF(AH)")
    assert is_orca7_keyword("AutoDeltaSCF")
    assert is_orca7_keyword("cuEST")
    assert "Skala" in ORCA7_KEYWORDS

    log = "ORCA 7.0.0\nUsing SmartSCF and SURFF with cuEST acceleration\n"
    res = parse_orca7_features(log)
    assert res["orca7_detected"] is True
    assert "SURFF" in res["features"]
    assert "SmartSCF" in res["features"]
    assert "cuEST" in res["features"]


def test_atoms_to_chemfig_export() -> None:
    out = atoms_to_chemfig(
        symbols=["C", "O", "H"],
        coords_2d=[(0.0, 0.0), (1.2, 0.0), (-0.8, 0.6)],
        bonds=[(0, 1, 2), (0, 2, 1)],
        style="ACS",
    )
    assert r"\chemfig{" in out
    assert "C(" in out
    assert "=" in out


def test_figure_recipe_and_headless_png_render() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        xyz = tmp_p / "water.xyz"
        xyz.write_text(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0\n",
            encoding="utf-8",
        )
        recipe_p = tmp_p / "fig.agyfig"
        save_figure_recipe(recipe_p, {"bg_color": "#ffffff", "style": "ACS"})
        loaded = load_figure_recipe(recipe_p)
        assert loaded["bg_color"] == "#ffffff"

        png_p = tmp_p / "water.png"
        out = render_headless_png(xyz, png_p, recipe_path=recipe_p, width=320, height=240)
        assert out.is_file()
        assert out.stat().st_size > 200
