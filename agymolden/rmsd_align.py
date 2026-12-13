"""Pure-NumPy Kabsch RMSD alignment for molecular geometries."""

from __future__ import annotations

import numpy as np


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Align ``mobile`` (N, 3) onto ``target`` (N, 3) via Kabsch SVD.

    Returns ``(aligned_mobile, rmsd_angstrom)``.
    """
    mob = np.asarray(mobile, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if mob.shape != tgt.shape or mob.ndim != 2 or mob.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {mob.shape} and {tgt.shape}")
    if len(mob) == 0:
        return mob.copy(), 0.0

    mob_center = mob.mean(axis=0)
    tgt_center = tgt.mean(axis=0)
    p = mob - mob_center
    q = tgt - tgt_center

    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T

    aligned = (p @ rot.T) + tgt_center
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - tgt) ** 2, axis=1))))
    return aligned, rmsd
