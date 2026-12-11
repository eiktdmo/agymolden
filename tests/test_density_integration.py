"""Stringent verification tests for real-space density integration and space partitioning."""

import math
import os
import sys

import numpy as np
import pytest

from agymolden.density_integration import (
    ANGSTROM_TO_BOHR,
    CuttingPlane,
    build_basin_boundary_mesh,
    build_cutting_plane_mesh,
    combine_region_weights,
    compute_charge_displacement_curve,
    export_basin_grid_cube,
    integrate_field_over_basins,
    integrate_molden_becke_quadrature,
    integrate_plane,
    integrate_region,
    partition_basins_yu_trinkle,
)
from agymolden.volumetric import BOHR_TO_ANGSTROM, VolumetricData, parse_cube_file


def _make_gaussian_volumetric(
    centers_bohr,
    weights,
    alphas,
    symbols=None,
    n=51,
    half_extent_bohr=6.0,
) -> VolumetricData:
    """Create an exact VolumetricData grid from a sum of normalized 3D Gaussians (in e/Bohr^3)."""
    coords_1d_bohr = np.linspace(-half_extent_bohr, half_extent_bohr, n, dtype=np.float64)
    dx_bohr = coords_1d_bohr[1] - coords_1d_bohr[0]
    X, Y, Z = np.meshgrid(coords_1d_bohr, coords_1d_bohr, coords_1d_bohr, indexing="ij")

    rho = np.zeros((n, n, n), dtype=np.float64)
    for (cx, cy, cz), w, alpha in zip(centers_bohr, weights, alphas):
        norm = (2.0 * alpha / math.pi) ** 1.5
        r2 = (X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2
        rho += w * norm * np.exp(-2.0 * alpha * r2)

    origin_ang = (
        np.array([-half_extent_bohr, -half_extent_bohr, -half_extent_bohr]) * BOHR_TO_ANGSTROM
    )
    step_ang = dx_bohr * BOHR_TO_ANGSTROM
    atom_coords_ang = np.asarray(centers_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM
    if symbols is None:
        symbols = ["H"] * len(centers_bohr)

    return VolumetricData(
        title="Synthetic Gaussian Density",
        comment="Test grid",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=n,
        voxels_y=n,
        voxels_z=n,
        step_x=np.array([step_ang, 0.0, 0.0]),
        step_y=np.array([0.0, step_ang, 0.0]),
        step_z=np.array([0.0, 0.0, step_ang]),
        grid_data=rho.astype(np.float32),
        is_orbital=False,
    )


def test_plane_integration_analytical_gaussian():
    """Verify total integral, symmetric split, shifted erfc split, and oblique sub-voxel accuracy."""
    alpha = 0.8
    vol = _make_gaussian_volumetric([(0.0, 0.0, 0.0)], [1.0], [alpha], n=55, half_extent_bohr=6.0)

    # 1. Symmetric plane through origin
    pl_sym = CuttingPlane.from_point_and_normal([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], "YZ")
    res_sym = integrate_plane(vol, pl_sym, subvoxel=True)
    assert res_sym.total_integral == pytest.approx(1.0, abs=1e-3)
    assert res_sym.positive_integral == pytest.approx(0.5, abs=1e-4)
    assert res_sym.negative_integral == pytest.approx(0.5, abs=1e-4)
    assert res_sym.positive_integral + res_sym.negative_integral == pytest.approx(
        res_sym.total_integral, abs=1e-12
    )

    # 2. Shifted plane at x = d_bohr -> analytical 0.5 * erfc(sqrt(2*alpha) * d_bohr)
    d_bohr = 0.75
    d_ang = d_bohr * BOHR_TO_ANGSTROM
    pl_shift = pl_sym.shifted(d_ang)
    res_shift = integrate_plane(vol, pl_shift, subvoxel=True)
    expected_pos = 0.5 * math.erfc(math.sqrt(2.0 * alpha) * d_bohr)
    assert res_shift.positive_integral == pytest.approx(expected_pos, abs=5e-3)
    assert res_shift.positive_integral + res_shift.negative_integral == pytest.approx(
        res_shift.total_integral, abs=1e-12
    )

    # 3. Oblique 45-degree plane: sub-voxel clipping beats binary masking
    pl_oblique = CuttingPlane.from_point_and_normal([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], "Oblique")
    res_sub = integrate_plane(vol, pl_oblique, subvoxel=True)
    res_bin = integrate_plane(vol, pl_oblique, subvoxel=False)
    err_sub = abs(res_sub.positive_integral - 0.5)
    err_bin = abs(res_bin.positive_integral - 0.5)
    assert err_sub < 1e-3
    assert err_sub <= err_bin


def test_slab_and_charge_displacement_curve():
    """Verify slab region integration and 1D Charge Displacement Q(s) on a dipole difference density."""
    alpha = 0.8
    vol = _make_gaussian_volumetric([(0.0, 0.0, 0.0)], [1.0], [alpha], n=51, half_extent_bohr=6.0)
    pl_z = CuttingPlane.from_point_and_normal([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], "XY")
    half_bohr = 1.0
    half_ang = half_bohr * BOHR_TO_ANGSTROM
    w_slab = combine_region_weights(
        [pl_z], vol, mode="slab", slab_bounds=(-half_ang, half_ang), subvoxel=True
    )
    reg = integrate_region(vol, w_slab)
    expected_slab = math.erf(math.sqrt(2.0 * alpha) * half_bohr)
    assert reg["integral"] == pytest.approx(expected_slab, abs=8e-3)
    assert reg["integral"] + reg["complement_integral"] == pytest.approx(
        reg["total_integral"], abs=1e-12
    )

    # Dipole difference density: +1 e at z=-1.5 Bohr, -1 e at z=+1.5 Bohr
    diff_vol = _make_gaussian_volumetric(
        [(0.0, 0.0, -1.5), (0.0, 0.0, 1.5)],
        [1.0, -1.0],
        [0.9, 0.9],
        n=51,
        half_extent_bohr=6.0,
    )
    cd = compute_charge_displacement_curve(diff_vol, pl_z, n_bins=100)
    assert abs(cd.total_integral) < 1e-3
    assert abs(cd.cumulative_integral[-1]) < 1e-3
    # Peak cumulative charge transfer near midplane s=0 should be close to +1.0 e
    mid_idx = int(np.argmin(np.abs(cd.s_angstrom)))
    assert cd.cumulative_integral[mid_idx] == pytest.approx(1.0, abs=0.04)


def test_yu_trinkle_qtaim_basins_and_secondary_integrand(tmp_path):
    """Verify Yu-Trinkle QTAIM basin partitioning, conservation, secondary field, 3D mesh, and .cube export."""
    # Symmetric homonuclear diatomic: 2.0 e on atom 0, 2.0 e on atom 1
    vol_sym = _make_gaussian_volumetric(
        [(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
        [2.0, 2.0],
        [0.9, 0.9],
        symbols=["He", "He"],
        n=49,
        half_extent_bohr=6.5,
    )
    part_sym = partition_basins_yu_trinkle(vol_sym, rho_cutoff=1e-7)
    assert len(part_sym.basins) == 2
    pops = sorted(b.population for b in part_sym.basins)
    assert pops[0] == pytest.approx(2.0, abs=0.02)
    assert pops[1] == pytest.approx(2.0, abs=0.02)
    assert part_sym.total_integral == pytest.approx(4.0, abs=0.02)
    assert {b.atom_index for b in part_sym.basins} == {0, 1}

    # Secondary integrand: +1.0 on atom 0, -1.0 on atom 1, integrated inside vol_sym's basins
    sec_vol = _make_gaussian_volumetric(
        [(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
        [1.0, -1.0],
        [0.9, 0.9],
        symbols=["He", "He"],
        n=49,
        half_extent_bohr=6.5,
    )
    sec_vals = integrate_field_over_basins(part_sym, vol_sym, sec_vol)
    by_atom = {b.atom_index: val for b, val in zip(part_sym.basins, sec_vals)}
    assert by_atom[0] == pytest.approx(1.0, abs=0.02)
    assert by_atom[1] == pytest.approx(-1.0, abs=0.02)

    # 3D mesh builders & cube export
    pl = CuttingPlane.from_bond_midpoint(vol_sym.atom_coords, 0, 1)
    plane_mesh = build_cutting_plane_mesh(vol_sym, pl)
    assert len(plane_mesh.vertices) == 4 and len(plane_mesh.faces) == 2
    assert np.all(np.isfinite(plane_mesh.vertices))

    basin_mesh = build_basin_boundary_mesh(vol_sym, part_sym, basin_id=0)
    assert basin_mesh is not None and len(basin_mesh.vertices) > 0 and len(basin_mesh.faces) > 0

    cube_out = tmp_path / "basins.cube"
    export_basin_grid_cube(vol_sym, part_sym, str(cube_out))
    parsed = parse_cube_file(str(cube_out))
    assert parsed.grid_data.shape == vol_sym.grid_data.shape


def test_real_molden_hybrid_qtaim_and_becke_quadrature(tmp_path):
    """End-to-end test on a real PySCF RHF/STO-3G H2O Molden file."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import gto, scf
    from pyscf.tools import molden as pyscf_molden

    mol = gto.M(
        atom="O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    molden_path = tmp_path / "h2o.molden"
    pyscf_molden.from_scf(mf, str(molden_path))

    # 1. Analytical Becke & Voronoi quadrature
    res_becke = integrate_molden_becke_quadrature(
        str(molden_path), partition_mode="becke", grid_level=2
    )
    assert res_becke["total_integral"] == pytest.approx(10.0, abs=0.01)
    assert res_becke["atoms"][0]["charge"] < 0.0  # Oxygen is negative
    assert res_becke["atoms"][1]["charge"] > 0.0  # Hydrogens are positive
    assert res_becke["atoms"][1]["population"] == pytest.approx(
        res_becke["atoms"][2]["population"], abs=1e-4
    )

    res_vor = integrate_molden_becke_quadrature(
        str(molden_path), partition_mode="voronoi", grid_level=2
    )
    assert res_vor["total_integral"] == pytest.approx(10.0, abs=0.01)

    # Symmetry plane x=0 splits H2O into 5.0 / 5.0 electrons
    sym_plane = CuttingPlane.from_point_and_normal(
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], "Symmetry Plane"
    )
    res_plane = integrate_molden_becke_quadrature(
        str(molden_path), partition_mode="plane", plane=sym_plane, grid_level=2
    )
    assert res_plane["positive_integral"] == pytest.approx(5.0, abs=0.05)
    assert res_plane["negative_integral"] == pytest.approx(5.0, abs=0.05)

    # 2. Hybrid Yu-Trinkle + Nuclear Trust-Sphere on 3D grid (medium grid ~0.12 Bohr spacing)
    from agymolden.volumetric import compute_molden_electron_density_grid

    vol = compute_molden_electron_density_grid(
        str(molden_path), nx=64, ny=64, nz=64, margin_bohr=3.5
    )
    assert vol is not None
    part = partition_basins_yu_trinkle(
        vol,
        rho_cutoff=1e-6,
        merge_distance_ang=0.25,
        molden_path=str(molden_path),
        trust_radius_bohr=0.45,
    )
    assert len(part.basins) == 3
    assert part.total_integral == pytest.approx(10.0, abs=0.35)
    by_sym = {}
    for b in part.basins:
        by_sym.setdefault(b.atom_symbol, []).append(b)
    assert by_sym["O"][0].net_charge < 0.0
    assert by_sym["H"][0].net_charge > 0.0
    assert by_sym["H"][0].population == pytest.approx(by_sym["H"][1].population, abs=0.05)


def test_density_integration_dialog_headless():
    """Verify DensityIntegrationDialog works end-to-end under QT_QPA_PLATFORM=offscreen."""
    from PyQt6 import QtWidgets

    from agymolden import workers
    from agymolden.dialog_density_integration import DensityIntegrationDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    vol = _make_gaussian_volumetric(
        [(-1.5, 0.0, 0.0), (1.5, 0.0, 0.0)],
        [2.0, 2.0],
        [0.9, 0.9],
        symbols=["He", "He"],
        n=31,
        half_extent_bohr=5.0,
    )

    old_sync = workers.SYNCHRONOUS
    workers.SYNCHRONOUS = True
    try:
        dlg = DensityIntegrationDialog(vol_data=vol)
        emitted = []
        dlg.surface_updated.connect(lambda meshes, op: emitted.append((meshes, op)))

        dlg._on_integrate_plane()
        assert "Positive Side (+n) Integral" in dlg.txt_plane_results.toPlainText()

        dlg._on_preview_plane_3d()
        assert len(emitted) == 1 and len(emitted[0][0]) == 1

        dlg._on_compute_basins()
        assert dlg.tbl_basins.rowCount() == 2

        dlg._on_show_basin_3d()
        assert len(emitted) == 2
        dlg.close()
    finally:
        workers.SYNCHRONOUS = old_sync
