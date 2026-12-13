"""Modular bonding analysis and vectorized Gaussian grid evaluation helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def evaluate_gaussian_grid(
    coords: np.ndarray,
    centers: np.ndarray,
    exponents: np.ndarray,
    coefficients: np.ndarray,
    angular_momenta: np.ndarray,
    mo_coeffs: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate Cartesian Gaussian-type orbitals (or MOs) on a 3D coordinate grid.

    Parameters
    ----------
    coords:
        Array of 3D coordinates with shape ``(..., 3)`` (e.g. ``(N, 3)`` or
        ``(nx, ny, nz, 3)``).
    centers:
        Gaussian centers with shape ``(M, 3)``.
    exponents:
        Non-negative Gaussian exponents with shape ``(M,)``.
    coefficients:
        Contraction/normalization coefficients with shape ``(M,)``.
    angular_momenta:
        Integer Cartesian angular momentum powers ``(lx, ly, lz)`` with shape
        ``(M, 3)``.
    mo_coeffs:
        Optional molecular orbital coefficient vector ``(M,)`` or matrix
        ``(M, K)``. When provided, returns the evaluated MO(s) instead of raw
        AO values.

    Returns
    -------
    np.ndarray
        Evaluated AO values of shape ``(..., M)`` if ``mo_coeffs`` is ``None``,
        or MO values of shape ``(...)`` / ``(..., K)`` if ``mo_coeffs`` is
        provided.
    """
    coords_arr = np.asarray(coords, dtype=np.float64)
    if coords_arr.ndim < 1 or coords_arr.shape[-1] != 3:
        raise ValueError(f"coords must have shape (..., 3), got {coords_arr.shape}")

    centers_arr = np.asarray(centers, dtype=np.float64)
    exponents_arr = np.asarray(exponents, dtype=np.float64)
    coefficients_arr = np.asarray(coefficients, dtype=np.float64)
    ang_arr = np.asarray(angular_momenta, dtype=np.int64)

    n_basis = centers_arr.shape[0] if centers_arr.ndim == 2 else -1
    if centers_arr.ndim != 2 or centers_arr.shape[1] != 3:
        raise ValueError(f"centers must have shape (M, 3), got {centers_arr.shape}")
    if exponents_arr.shape != (n_basis,):
        raise ValueError(
            f"exponents must have shape ({n_basis},), got {exponents_arr.shape}"
        )
    if coefficients_arr.shape != (n_basis,):
        raise ValueError(
            f"coefficients must have shape ({n_basis},), got {coefficients_arr.shape}"
        )
    if ang_arr.shape != (n_basis, 3):
        raise ValueError(
            f"angular_momenta must have shape ({n_basis}, 3), got {ang_arr.shape}"
        )
    if np.any(exponents_arr < 0.0):
        raise ValueError("exponents must be non-negative")
    if np.any(ang_arr < 0):
        raise ValueError("angular_momenta must be non-negative")

    grid_shape = coords_arr.shape[:-1]
    flat_coords = coords_arr.reshape(-1, 3)

    if n_basis == 0 or flat_coords.shape[0] == 0:
        if mo_coeffs is None:
            return np.zeros((*grid_shape, n_basis), dtype=np.float64)
        mo_arr = np.asarray(mo_coeffs, dtype=np.float64)
        out_tail = () if mo_arr.ndim == 1 else (mo_arr.shape[1],)
        return np.zeros((*grid_shape, *out_tail), dtype=np.float64)

    # Vectorized displacement: (N, M, 3)
    diff = flat_coords[:, None, :] - centers_arr[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    radial = coefficients_arr[None, :] * np.exp(-exponents_arr[None, :] * r2)

    # Cartesian angular factor: prod_d (x_d - X_d)^{l_d}
    angular = np.prod(diff ** ang_arr[None, :, :], axis=-1)
    ao_values = radial * angular

    if mo_coeffs is None:
        return ao_values.reshape(*grid_shape, n_basis)

    mo_arr = np.asarray(mo_coeffs, dtype=np.float64)
    if mo_arr.ndim not in (1, 2) or mo_arr.shape[0] != n_basis:
        raise ValueError(
            f"mo_coeffs must have shape ({n_basis},) or ({n_basis}, K), got {mo_arr.shape}"
        )

    mo_values = ao_values @ mo_arr
    if mo_arr.ndim == 1:
        return mo_values.reshape(grid_shape)
    return mo_values.reshape(*grid_shape, mo_arr.shape[1])


def compute_mayer_bond_orders(
    density_matrix: np.ndarray,
    overlap_matrix: np.ndarray,
    atom_basis_ranges: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Compute the interatomic Mayer bond order matrix.

    Parameters
    ----------
    density_matrix:
        Total density matrix ``P`` of shape ``(N, N)``.
    overlap_matrix:
        Basis overlap matrix ``S`` of shape ``(N, N)``.
    atom_basis_ranges:
        Sequence of ``(start, end)`` basis function index slices for each atom,
        with ``0 <= start <= end <= N``.

    Returns
    -------
    np.ndarray
        Symmetric ``(n_atoms, n_atoms)`` matrix of Mayer bond orders with
        diagonal entries set to ``0.0``.
    """
    p_mat = np.asarray(density_matrix, dtype=np.float64)
    s_mat = np.asarray(overlap_matrix, dtype=np.float64)

    if p_mat.ndim != 2 or p_mat.shape[0] != p_mat.shape[1]:
        raise ValueError(
            f"density_matrix must be a square 2D array, got {p_mat.shape}"
        )
    if s_mat.shape != p_mat.shape:
        raise ValueError(
            f"overlap_matrix shape {s_mat.shape} does not match density_matrix {p_mat.shape}"
        )
    if not (np.all(np.isfinite(p_mat)) and np.all(np.isfinite(s_mat))):
        raise ValueError("density_matrix and overlap_matrix must contain finite values")

    n_basis = p_mat.shape[0]
    n_atoms = len(atom_basis_ranges)
    if n_atoms == 0:
        return np.zeros((0, 0), dtype=np.float64)

    for idx, (start, end) in enumerate(atom_basis_ranges):
        if start < 0 or end < start or end > n_basis:
            raise ValueError(
                f"Invalid basis range {(start, end)} for atom {idx} with N={n_basis}"
            )

    ps = p_mat @ s_mat
    ps_pair = ps * ps.T

    bond_orders = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    for a_idx, (a_start, a_end) in enumerate(atom_basis_ranges):
        if a_start == a_end:
            continue
        for b_idx in range(a_idx + 1, n_atoms):
            b_start, b_end = atom_basis_ranges[b_idx]
            if b_start == b_end:
                continue
            val = float(np.sum(ps_pair[a_start:a_end, b_start:b_end]))
            bond_orders[a_idx, b_idx] = val
            bond_orders[b_idx, a_idx] = val

    return bond_orders


def charge_to_rgb(charge: float, vmax: float = 0.5) -> tuple[float, float, float]:
    """Map partial atomic charge to a blue-white-red diverging RGB tuple (F10)."""
    v = max(-1.0, min(1.0, float(charge) / max(1e-6, float(vmax))))
    if v >= 0.0:
        # White (1,1,1) -> Red (0.9, 0.2, 0.2)
        return (1.0 - 0.1 * v, 1.0 - 0.8 * v, 1.0 - 0.8 * v)
    t = -v
    # White (1,1,1) -> Blue (0.2, 0.45, 0.95)
    return (1.0 - 0.8 * t, 1.0 - 0.55 * t, 1.0 - 0.05 * t)
