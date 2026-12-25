"""Regression and performance checks for Item D pure-NumPy/SciPy speedups in AgyMolden."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from agymolden import forcefield, volumetric_io, zmatrix


def _make_water_box(n_mol: int, seed: int = 42) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    syms: list[str] = []
    coords: list[np.ndarray] = []
    for _ in range(n_mol):
        c = rng.uniform(0, 30, size=3)
        syms.extend(["O", "H", "H"])
        coords.append(c)
        coords.append(c + np.array([0.96, 0.0, 0.0]))
        coords.append(c + np.array([-0.24, 0.93, 0.0]))
    return syms, np.asarray(coords, dtype=np.float64)


def test_cartesian_to_zmatrix_roundtrip_and_collinear() -> None:
    syms, coords = _make_water_box(100)  # 300 atoms
    t0 = time.perf_counter()
    zatoms = zmatrix.cartesian_to_zmatrix(syms, coords)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(zatoms) == 300
    assert elapsed_ms < 1000.0, f"Expected fast cartesian_to_zmatrix, got {elapsed_ms:.1f}ms"
    rebuilt = zmatrix.zmatrix_to_cartesian(zatoms)
    assert rebuilt.shape == coords.shape

    # Collinear 4-atom linear chain (exercises fallback ref2/ref3 tiers)
    lin_syms = ["C", "O", "C", "O"]
    lin_coords = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.4, 0.0, 0.0], [3.6, 0.0, 0.0]])
    lin_z = zmatrix.cartesian_to_zmatrix(lin_syms, lin_coords)
    assert len(lin_z) == 4


def test_detect_connectivity_large_water_box() -> None:
    syms, coords = _make_water_box(500)  # 1500 atoms
    t0 = time.perf_counter()
    bonds = forcefield.detect_connectivity(syms, coords)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(bonds) >= 1000
    assert elapsed_ms < 500.0, f"Expected fast detect_connectivity, got {elapsed_ms:.1f}ms"
    # Every hydrogen must have at most 1 bond
    h_deg: dict[int, int] = {}
    for u, v in bonds:
        for a in (u, v):
            if syms[a] == "H":
                h_deg[a] = h_deg.get(a, 0) + 1
    assert all(d <= 1 for d in h_deg.values())


def test_cube_io_roundtrip_and_fortran_d_exponents() -> None:
    rng = np.random.default_rng(7)
    grid = rng.normal(size=(5, 5, 5)).astype(np.float32)  # 125 (non-multiple of 6)
    vol = volumetric_io.VolumetricData(
        title="Test",
        comment="Roundtrip",
        symbols=["O", "H", "H"],
        atom_coords=np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
        origin=np.array([0.0, 0.0, 0.0]),
        voxels_x=5,
        voxels_y=5,
        voxels_z=5,
        step_x=np.array([0.2, 0.0, 0.0]),
        step_y=np.array([0.0, 0.2, 0.0]),
        step_z=np.array([0.0, 0.0, 0.2]),
        grid_data=grid,
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "rt.cube"
        volumetric_io.write_cube_file(str(p), vol)
        loaded = volumetric_io.parse_cube_file(str(p))
        assert loaded.grid_data.shape == (5, 5, 5)
        np.testing.assert_allclose(loaded.grid_data, grid, rtol=1e-4, atol=1e-5)

        # Fortran D-exponent retry path
        d_text = p.read_text(encoding="utf-8").replace("e+", "D+").replace("e-", "D-")
        p_d = Path(tmp) / "d_exp.cube"
        p_d.write_text(d_text, encoding="utf-8")
        loaded_d = volumetric_io.parse_cube_file(str(p_d))
        np.testing.assert_allclose(loaded_d.grid_data, grid, rtol=1e-4, atol=1e-5)


def test_parse_multi_xyz_with_fortran_d_exponents() -> None:
    content = (
        "2\n"
        "Frame 1\n"
        "O 0.0 0.0 0.0\n"
        "H 1.0D+00 0.0 0.0\n"
        "2\n"
        "Frame 2\n"
        "O 0.1 0.0 0.0\n"
        "H 1.1D+00 0.0 0.0\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "traj.xyz"
        p.write_text(content, encoding="utf-8")
        syms, frames = zmatrix.parse_multi_xyz(str(p))
        assert syms == ["O", "H"]
        assert len(frames) == 2
        assert frames[0][0] == "Frame 1"
        assert abs(frames[1][1][1, 0] - 1.1) < 1e-12
