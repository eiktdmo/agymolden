"""POV-Ray (.pov) publication-grade scene exporter for AgyMolden (F6)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

CPK_COLORS = {
    "H": (0.95, 0.95, 0.95),
    "C": (0.25, 0.25, 0.28),
    "N": (0.18, 0.35, 0.95),
    "O": (0.90, 0.15, 0.15),
    "F": (0.20, 0.85, 0.35),
    "S": (0.92, 0.80, 0.15),
    "P": (0.95, 0.50, 0.10),
    "Cl": (0.15, 0.82, 0.25),
    "Br": (0.65, 0.15, 0.15),
}


def export_povray(
    symbols: list[str],
    coords: list[tuple[float, float, float]],
    bonds: Iterable[tuple[int, int]],
    out_path: str | Path,
    *,
    bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Path:
    """Write a clean POV-Ray 3.7 scene file for the given molecular geometry."""
    if len(symbols) != len(coords):
        raise ValueError("symbols and coords length mismatch")

    cx = sum(c[0] for c in coords) / max(1, len(coords))
    cy = sum(c[1] for c in coords) / max(1, len(coords))
    cz = sum(c[2] for c in coords) / max(1, len(coords))
    span = max(
        (max(abs(c[0] - cx), abs(c[1] - cy), abs(c[2] - cz)) for c in coords),
        default=3.0,
    )
    cam_z = cz + max(6.0, span * 3.2)

    lines = [
        "#version 3.7;",
        "global_settings { assumed_gamma 1.0 }",
        f"background {{ color rgb <{bg_rgb[0]:.3f}, {bg_rgb[1]:.3f}, {bg_rgb[2]:.3f}> }}",
        f"camera {{ location <{cx:.3f}, {cy:.3f}, {cam_z:.3f}> look_at <{cx:.3f}, {cy:.3f}, {cz:.3f}> angle 38 }}",
        f"light_source {{ <{cx + 10:.2f}, {cy + 12:.2f}, {cam_z + 8:.2f}> color rgb <1, 1, 1> }}",
        f"light_source {{ <{cx - 10:.2f}, {cy - 6:.2f}, {cam_z + 4:.2f}> color rgb <0.45, 0.45, 0.50> shadowless }}",
    ]

    for sym, (x, y, z) in zip(symbols, coords):
        r, g, b = CPK_COLORS.get(sym.capitalize(), (0.7, 0.45, 0.85))
        rad = 0.28 if sym.upper() == "H" else 0.42
        lines.append(
            f"sphere {{ <{x:.5f}, {y:.5f}, {z:.5f}>, {rad:.3f} "
            f"pigment {{ color rgb <{r:.3f}, {g:.3f}, {b:.3f}> }} "
            f"finish {{ phong 0.6 phong_size 40 }} }}"
        )

    for i, j in bonds:
        if 0 <= i < len(coords) and 0 <= j < len(coords):
            x1, y1, z1 = coords[i]
            x2, y2, z2 = coords[j]
            lines.append(
                f"cylinder {{ <{x1:.5f}, {y1:.5f}, {z1:.5f}>, <{x2:.5f}, {y2:.5f}, {z2:.5f}>, 0.11 "
                "pigment { color rgb <0.65, 0.65, 0.68> } finish { phong 0.4 } }"
            )

    out = Path(out_path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
