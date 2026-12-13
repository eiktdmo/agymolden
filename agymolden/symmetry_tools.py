"""Point-group symmetry detection and coordinate symmetrization (F7)."""
from __future__ import annotations

import numpy as np


def _is_close_perm(coords: np.ndarray, symbols: list[str], mat: np.ndarray, tol: float) -> bool:
    transformed = coords @ mat.T
    used = [False] * len(coords)
    for i, (sym, pt) in enumerate(zip(symbols, transformed)):
        dists = np.linalg.norm(coords - pt, axis=1)
        best = -1
        best_d = tol
        for j, d in enumerate(dists):
            if not used[j] and symbols[j] == sym and d < best_d:
                best_d = d
                best = j
        if best < 0:
            return False
        used[best] = True
    return True


def detect_point_group(symbols: list[str], coords: np.ndarray, tol: float = 0.2) -> str:
    """Detect basic molecular point group (C1, Cs, Ci, C2, C2v, D2h, etc.)."""
    if len(coords) <= 1:
        return "Kh"
    c = np.asarray(coords, dtype=float)
    centered = c - c.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    aligned = centered @ vt.T

    has_i = _is_close_perm(aligned, symbols, -np.eye(3), tol)
    planes = [
        _is_close_perm(aligned, symbols, np.diag([-1.0, 1.0, 1.0]), tol),
        _is_close_perm(aligned, symbols, np.diag([1.0, -1.0, 1.0]), tol),
        _is_close_perm(aligned, symbols, np.diag([1.0, 1.0, -1.0]), tol),
    ]
    c2s = [
        _is_close_perm(aligned, symbols, np.diag([1.0, -1.0, -1.0]), tol),
        _is_close_perm(aligned, symbols, np.diag([-1.0, 1.0, -1.0]), tol),
        _is_close_perm(aligned, symbols, np.diag([-1.0, -1.0, 1.0]), tol),
    ]
    n_planes = sum(planes)
    n_c2 = sum(c2s)

    if n_c2 == 3 and n_planes == 3 and has_i:
        return "D2h"
    if n_c2 == 1 and n_planes == 2:
        return "C2v"
    if n_c2 == 1 and n_planes == 1 and has_i:
        return "C2h"
    if n_c2 == 1:
        return "C2"
    if n_planes >= 1:
        return "Cs"
    if has_i:
        return "Ci"
    return "C1"


def symmetrize_inversion(symbols: list[str], coords: np.ndarray, tol: float = 0.2) -> np.ndarray:
    """Symmetrize coordinates under inversion center if present within tolerance."""
    c = np.asarray(coords, dtype=float)
    center = c.mean(axis=0)
    shifted = c - center
    if not _is_close_perm(shifted, symbols, -np.eye(3), tol):
        return c.copy()
    out = shifted.copy()
    for i, pt in enumerate(shifted):
        dists = np.linalg.norm(shifted + pt, axis=1)
        j = int(np.argmin(dists))
        if symbols[j] == symbols[i] and dists[j] < tol:
            avg = 0.5 * (pt - shifted[j])
            out[i] = avg
            out[j] = -avg
    return out + center


def extract_symmetry_elements_3d(
    symbols: list[str], coords: np.ndarray, tol: float = 0.15
) -> dict:
    """Return 3D geometric symmetry elements (C_n axes, sigma planes, inversion center i)."""
    from .symmetry import extract_symmetry_elements_3d as _extract_sym_3d

    return _extract_sym_3d(symbols, coords, tolerance=tol)
