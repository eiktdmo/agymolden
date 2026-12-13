"""ORCA 7.0 keyword/parser support, Vibyverse-inspired chemfig export,
reproducible Figure Recipes (.agyfig), and headless PNG rendering.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

ORCA7_KEYWORDS: dict[str, str] = {
    "SURFF": "Simple, Universal, and Robust Force Field (millions of atoms)",
    "SmartSCF": "Adaptive ORCA 7 SCF convergence solver",
    "SmartSCF(AH)": "SmartSCF with Augmented Hessian step",
    "SmartSCF(BFGS)": "SmartSCF with BFGS quasi-Newton step",
    "AutoDeltaSCF": "Automated DeltaSCF excited-state spectra",
    "RIJK-MP2": "RI-JK reference MP2 energy & analytical gradients",
    "SCS-MP2": "Spin-Component-Scaled RIJK-MP2",
    "COS-BUPO/J": "Linearly scaling semi-numerical Coulomb method",
    "Skala": "ORCA 7 Skala density functional",
    "cuEST": "NVIDIA cuEST GPU acceleration for HF/hybrid DFT",
}

JOURNAL_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "ACS": {"bond_len_pt": 14.4, "font_pt": 10, "line_width_pt": 0.6, "angle_sep_deg": 30},
    "RSC": {"bond_len_pt": 12.0, "font_pt": 9, "line_width_pt": 0.5, "angle_sep_deg": 30},
    "Wiley": {"bond_len_pt": 13.5, "font_pt": 9.5, "line_width_pt": 0.55, "angle_sep_deg": 30},
}


def is_orca7_keyword(kw: str) -> bool:
    """Return True if kw is a recognized ORCA 7.0 keyword (case-insensitive)."""
    norm = kw.strip().lstrip("!").upper()
    return any(k.upper() == norm for k in ORCA7_KEYWORDS)


def parse_orca7_features(log_text: str) -> dict[str, Any]:
    """Detect ORCA 7.0 features/solvers used in an ORCA output log."""
    upper = log_text.upper()
    found = [k for k in ORCA7_KEYWORDS if k.upper() in upper]
    return {
        "orca7_detected": ("ORCA" in upper and "7.0" in upper) or bool(found),
        "features": found,
    }


def atoms_to_chemfig(
    symbols: list[str],
    coords_2d: list[tuple[float, float]],
    bonds: list[tuple[int, int, int]],
    style: str = "ACS",
) -> str:
    """Convert a 2D molecular graph into a LaTeX \\chemfig{...} string."""
    if not symbols:
        return r"\chemfig{}"
    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(len(symbols))}
    for u, v, order in bonds:
        if 0 <= u < len(symbols) and 0 <= v < len(symbols) and u != v:
            adj[u].append((v, max(1, min(3, int(order)))))
            adj[v].append((u, max(1, min(3, int(order)))))

    visited: set[int] = set()
    bond_sym = {1: "-", 2: "=", 3: "~"}

    def _walk(u: int) -> str:
        visited.add(u)
        lbl = symbols[u]
        out = lbl
        children = [(v, o) for v, o in adj[u] if v not in visited]
        for idx, (v, o) in enumerate(children):
            if v in visited:
                continue
            dx = coords_2d[v][0] - coords_2d[u][0] if v < len(coords_2d) and u < len(coords_2d) else 1.0
            dy = coords_2d[v][1] - coords_2d[u][1] if v < len(coords_2d) and u < len(coords_2d) else 0.0
            ang = int(round(math.degrees(math.atan2(-dy, dx)))) % 360
            b = bond_sym.get(o, "-")
            frag = f"{b}[:{ang}]{_walk(v)}"
            if idx < len(children) - 1:
                out += f"({frag})"
            else:
                out += frag
        return out

    preset = JOURNAL_STYLE_PRESETS.get(style, JOURNAL_STYLE_PRESETS["ACS"])
    body = _walk(0)
    return f"% Style: {style} (bond={preset['bond_len_pt']}pt)\n\\chemfig{{{body}}}"


def save_figure_recipe(path: str | Path, recipe: dict[str, Any]) -> None:
    """Save a reproducible .agyfig figure recipe as JSON."""
    Path(path).write_text(json.dumps(recipe, indent=2), encoding="utf-8")


def load_figure_recipe(path: str | Path) -> dict[str, Any]:
    """Load a reproducible .agyfig figure recipe from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def render_headless_png(
    xyz_path: str | Path,
    out_png: str | Path,
    recipe_path: Optional[str | Path] = None,
    width: int = 800,
    height: int = 600,
) -> Path:
    """Render an XYZ structure to a PNG headlessly (for CLI / agemacs integration)."""
    lines = Path(xyz_path).read_text(encoding="utf-8", errors="replace").splitlines()
    coords: list[tuple[str, float, float, float]] = []
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) >= 4:
            try:
                coords.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                pass

    recipe = load_figure_recipe(recipe_path) if recipe_path else {}
    bg = recipe.get("bg_color", "#1e1e24")

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QColor, QImage, QPainter, QPen
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor(bg))
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    if coords:
        xs = [c[1] for c in coords]
        ys = [c[2] for c in coords]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        scale = min(width, height) * 0.7 / span
        pts = [(width * 0.5 + (x - cx) * scale, height * 0.5 - (y - cy) * scale, sym) for sym, x, y, _z in coords]

        painter.setPen(QPen(QColor("#94a3b8"), 2.0))
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                d2 = (coords[i][1] - coords[j][1]) ** 2 + (coords[i][2] - coords[j][2]) ** 2 + (coords[i][3] - coords[j][3]) ** 2
                if d2 < 3.4:
                    painter.drawLine(int(pts[i][0]), int(pts[i][1]), int(pts[j][0]), int(pts[j][1]))

        elem_colors = {"H": "#f8fafc", "C": "#64748b", "N": "#3b82f6", "O": "#ef4444", "S": "#eab308"}
        for px, py, sym in pts:
            col = QColor(elem_colors.get(sym, "#38bdf8"))
            painter.setBrush(col)
            painter.setPen(QPen(Qt.GlobalColor.black, 1.0))
            r = 8 if sym == "H" else 14
            painter.drawEllipse(int(px - r), int(py - r), 2 * r, 2 * r)

    painter.end()
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_p), "PNG")
    return out_p
