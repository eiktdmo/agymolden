"""
Real-Space Density Integration & Space Partitioning Engine for AgyMol.

Provides Multiwfn-style real-space integration and space partitioning:
1. Plane & Geometric Region Partitioning (with sub-voxel linear clipping):
   - Cutting planes from point+normal, 3 atoms, or bond midpoint/fraction
   - Multi-plane boolean regions ("and", "or", "slab"), spheres, and isodensity cutoffs
   - 1D Charge Displacement (CD) curve Q(s) along any plane normal
2. Yu–Trinkle (2011) Near-Grid Weight Basin Partitioning:
   - QTAIM zero-flux basins on electron density (rho) or ELF/LOL/-Laplacian grids
   - Eliminates Cartesian lattice bias via flux-weighted fractional boundary assignment
   - Optional hybrid nuclear trust-sphere refinement from Molden GTOs
   - Reusable partition masks for integrating secondary fields (delta-rho, spin, MOs)
3. Analytical Becke / Voronoi / Plane Quadrature (via PySCF):
   - High-precision atom-centered quadrature directly from Molden wavefunctions
4. 3D Mesh Builders & Cube Export:
   - Translucent cutting-plane quad mesh and smooth zero-flux basin boundary isosurface
   - Gaussian .cube export of basin ID maps

Units convention:
    VolumetricData.origin, step_x, step_y, step_z, and atom_coords are in Angstroms.
    VolumetricData.grid_data for electron density rho(r) is in e/Bohr^3.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .elements import ELEMENT_DATA
from .volumetric import (
    BOHR_TO_ANGSTROM,
    IsosurfaceMesh,
    VolumetricData,
    extract_isosurface,
    write_cube_file,
)

log = logging.getLogger(__name__)

ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CuttingPlane:
    """Oriented 3D cutting plane defined by an origin (Angstrom) and unit normal."""

    origin_ang: np.ndarray
    normal: np.ndarray
    label: str = "Plane"

    def __post_init__(self) -> None:
        self.origin_ang = np.asarray(self.origin_ang, dtype=np.float64).reshape(3)
        n = np.asarray(self.normal, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(n))
        if norm < 1e-12:
            raise ValueError("CuttingPlane normal vector cannot be zero.")
        self.normal = n / norm

    @classmethod
    def from_point_and_normal(
        cls,
        point: Any,
        normal: Any,
        label: str = "Plane",
    ) -> "CuttingPlane":
        """Create a normalized CuttingPlane from a point (Angstrom) and normal."""
        return cls(
            origin_ang=np.asarray(point, dtype=np.float64),
            normal=np.asarray(normal, dtype=np.float64),
            label=label,
        )

    @classmethod
    def from_three_atoms(
        cls,
        coords: np.ndarray,
        idx1: int,
        idx2: int,
        idx3: int,
        label: str = "3-Atom Plane",
    ) -> "CuttingPlane":
        """Create a plane passing through three atoms (0-based indices)."""
        c = np.asarray(coords, dtype=np.float64)
        p1, p2, p3 = c[idx1], c[idx2], c[idx3]
        normal = np.cross(p2 - p1, p3 - p1)
        if float(np.linalg.norm(normal)) < 1e-10:
            raise ValueError("Selected three atoms are collinear; cannot define a plane.")
        origin = (p1 + p2 + p3) / 3.0
        return cls(origin_ang=origin, normal=normal, label=label)

    @classmethod
    def from_bond_midpoint(
        cls,
        coords: np.ndarray,
        idx1: int,
        idx2: int,
        fraction: float = 0.5,
        label: str = "Bond Plane",
    ) -> "CuttingPlane":
        """Create a plane perpendicular to the bond idx1->idx2 at the given fraction."""
        c = np.asarray(coords, dtype=np.float64)
        p1, p2 = c[idx1], c[idx2]
        vec = p2 - p1
        if float(np.linalg.norm(vec)) < 1e-10:
            raise ValueError("Selected two atoms coincide; cannot define a bond plane.")
        origin = (1.0 - float(fraction)) * p1 + float(fraction) * p2
        return cls(origin_ang=origin, normal=vec, label=label)

    def shifted(self, offset_ang: float) -> "CuttingPlane":
        """Return a parallel plane shifted by offset_ang along the unit normal."""
        return CuttingPlane(
            origin_ang=self.origin_ang + float(offset_ang) * self.normal,
            normal=self.normal.copy(),
            label=self.label,
        )


@dataclass
class PlaneIntegrationResult:
    """Result of integrating a 3D field across a cutting plane."""

    total_integral: float
    positive_integral: float
    negative_integral: float
    positive_volume_ang3: float
    negative_volume_ang3: float
    total_volume_ang3: float
    positive_fraction: float
    plane: CuttingPlane
    method: str


@dataclass
class ChargeDisplacementResult:
    """1D planar-averaged and cumulative Charge Displacement (CD) curve along a normal."""

    s_angstrom: np.ndarray
    linear_density_per_ang: np.ndarray
    cumulative_integral: np.ndarray
    plane: CuttingPlane
    total_integral: float


@dataclass
class BasinInfo:
    """Integrated properties for a single QTAIM / ELF real-space basin."""

    basin_id: int
    attractor_voxel: Tuple[int, int, int]
    attractor_coord_ang: np.ndarray
    max_value: float
    population: float
    secondary_integral: Optional[float]
    volume_ang3: float
    voxel_count: int
    atom_index: Optional[int]
    atom_symbol: Optional[str]
    atomic_number: Optional[int]
    net_charge: Optional[float]
    trust_sphere_correction: float = 0.0


@dataclass
class BasinPartitionResult:
    """Complete space partition into real-space basins with fractional boundaries."""

    basins: List[BasinInfo]
    basin_id_grid: np.ndarray
    boundary_weights: Dict[int, Dict[int, float]]
    total_integral: float
    vacuum_integral: float
    total_secondary_integral: Optional[float]
    method: str
    grid_shape: Tuple[int, int, int]


# ---------------------------------------------------------------------------
# Grid Geometry & Sub-Voxel Region Helpers
# ---------------------------------------------------------------------------


def voxel_volumes(vol: VolumetricData) -> Tuple[float, float]:
    """Return (dv_bohr3, dv_ang3) for a VolumetricData grid."""
    step_mat = np.column_stack(
        [
            np.asarray(vol.step_x, dtype=np.float64),
            np.asarray(vol.step_y, dtype=np.float64),
            np.asarray(vol.step_z, dtype=np.float64),
        ]
    )
    dv_ang3 = abs(float(np.linalg.det(step_mat)))
    dv_bohr3 = dv_ang3 * (ANGSTROM_TO_BOHR**3)
    return dv_bohr3, dv_ang3


def compute_voxel_centers(vol: VolumetricData) -> np.ndarray:
    """Return voxel center coordinates in Angstroms with shape (nx, ny, nz, 3)."""
    ix = np.arange(vol.voxels_x, dtype=np.float64)[:, None, None, None]
    iy = np.arange(vol.voxels_y, dtype=np.float64)[None, :, None, None]
    iz = np.arange(vol.voxels_z, dtype=np.float64)[None, None, :, None]
    origin = np.asarray(vol.origin, dtype=np.float64).reshape(1, 1, 1, 3)
    sx = np.asarray(vol.step_x, dtype=np.float64).reshape(1, 1, 1, 3)
    sy = np.asarray(vol.step_y, dtype=np.float64).reshape(1, 1, 1, 3)
    sz = np.asarray(vol.step_z, dtype=np.float64).reshape(1, 1, 1, 3)
    return origin + ix * sx + iy * sy + iz * sz


def plane_subvoxel_weights(
    vol: VolumetricData,
    plane: CuttingPlane,
    subvoxel: bool = True,
    centers: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute per-voxel weights w in [0, 1] for the positive half-space (r - r0) . n >= 0.

    When subvoxel=True, voxels straddling the plane receive a linear fractional weight
    based on the projected voxel half-extent h along the plane normal.
    """
    if centers is None:
        centers = compute_voxel_centers(vol)
    s = np.tensordot(centers - plane.origin_ang.reshape(1, 1, 1, 3), plane.normal, axes=([3], [0]))
    if not subvoxel:
        return (s >= 0.0).astype(np.float64)

    h = 0.5 * (
        abs(float(np.dot(vol.step_x, plane.normal)))
        + abs(float(np.dot(vol.step_y, plane.normal)))
        + abs(float(np.dot(vol.step_z, plane.normal)))
    )
    if h < 1e-12:
        return (s >= 0.0).astype(np.float64)
    return np.clip((s + h) / (2.0 * h), 0.0, 1.0)


def _check_matching_grid(a: VolumetricData, b: VolumetricData) -> None:
    if a.grid_data.shape != b.grid_data.shape:
        raise ValueError(
            f"Grid shape mismatch: primary {a.grid_data.shape} vs integrand {b.grid_data.shape}"
        )


def combine_region_weights(
    planes: List[CuttingPlane],
    vol: VolumetricData,
    mode: str = "and",
    slab_bounds: Optional[Tuple[float, float]] = None,
    sphere: Optional[Tuple[np.ndarray, float]] = None,
    rho_cutoff: Optional[float] = None,
    reference_grid: Optional[VolumetricData] = None,
    subvoxel: bool = True,
) -> np.ndarray:
    """
    Combine geometric constraints into a per-voxel weight array in [0, 1].

    Args:
        planes: List of CuttingPlane objects.
        vol: Target VolumetricData grid.
        mode: "and" (intersection of positive half-spaces),
              "or" (union of positive half-spaces),
              or "slab" (uses planes[0] and slab_bounds=(d_min, d_max) in Angstroms).
        slab_bounds: (d_min, d_max) signed distance range in Angstroms for mode="slab".
        sphere: Optional (center_ang, radius_ang) spherical inclusion constraint.
        rho_cutoff: Optional minimum scalar value cutoff on reference_grid (or vol).
        reference_grid: Grid used for rho_cutoff (defaults to vol).
        subvoxel: Whether to use linear sub-voxel boundary weights.
    """
    shape = vol.grid_data.shape
    centers = compute_voxel_centers(vol)
    mode_l = (mode or "and").lower()

    if mode_l == "slab":
        if not planes:
            raise ValueError("mode='slab' requires at least one CuttingPlane.")
        if slab_bounds is None:
            raise ValueError("mode='slab' requires slab_bounds=(d_min, d_max).")
        d_min, d_max = min(slab_bounds), max(slab_bounds)
        p_low = planes[0].shifted(d_min)
        p_high = CuttingPlane(
            origin_ang=planes[0].origin_ang + d_max * planes[0].normal,
            normal=-planes[0].normal,
            label=planes[0].label,
        )
        w = plane_subvoxel_weights(
            vol, p_low, subvoxel=subvoxel, centers=centers
        ) * plane_subvoxel_weights(vol, p_high, subvoxel=subvoxel, centers=centers)
    elif not planes:
        w = np.ones(shape, dtype=np.float64)
    elif mode_l == "or":
        inv_prod = np.ones(shape, dtype=np.float64)
        for pl in planes:
            wp = plane_subvoxel_weights(vol, pl, subvoxel=subvoxel, centers=centers)
            inv_prod *= 1.0 - wp
        w = 1.0 - inv_prod
    else:  # "and"
        w = np.ones(shape, dtype=np.float64)
        for pl in planes:
            w *= plane_subvoxel_weights(vol, pl, subvoxel=subvoxel, centers=centers)

    if sphere is not None:
        center_ang, radius_ang = (
            np.asarray(sphere[0], dtype=np.float64).reshape(3),
            float(sphere[1]),
        )
        dist = np.linalg.norm(centers - center_ang.reshape(1, 1, 1, 3), axis=3)
        if subvoxel:
            h_sph = 0.5 * max(
                float(np.linalg.norm(vol.step_x)),
                float(np.linalg.norm(vol.step_y)),
                float(np.linalg.norm(vol.step_z)),
            )
            w_sph = np.clip((radius_ang - dist + h_sph) / max(2.0 * h_sph, 1e-12), 0.0, 1.0)
        else:
            w_sph = (dist <= radius_ang).astype(np.float64)
        w *= w_sph

    if rho_cutoff is not None:
        ref = reference_grid if reference_grid is not None else vol
        _check_matching_grid(vol, ref)
        w *= (np.asarray(ref.grid_data, dtype=np.float64) >= float(rho_cutoff)).astype(np.float64)

    return w


def integrate_plane(
    vol: VolumetricData,
    plane: CuttingPlane,
    integrand: Optional[VolumetricData] = None,
    subvoxel: bool = True,
    rho_cutoff: Optional[float] = None,
) -> PlaneIntegrationResult:
    """
    Integrate vol (or secondary integrand) on both sides of a CuttingPlane.

    Conserves positive_integral + negative_integral == total_integral.
    """
    target = integrand if integrand is not None else vol
    _check_matching_grid(vol, target)

    dv_bohr3, dv_ang3 = voxel_volumes(vol)
    data = np.asarray(target.grid_data, dtype=np.float64)
    w_pos = plane_subvoxel_weights(vol, plane, subvoxel=subvoxel)

    if rho_cutoff is not None:
        mask = np.asarray(vol.grid_data, dtype=np.float64) >= float(rho_cutoff)
        active = mask.astype(np.float64)
        w_pos_eff = w_pos * active
        w_neg_eff = (1.0 - w_pos) * active
    else:
        w_pos_eff = w_pos
        w_neg_eff = 1.0 - w_pos

    pos_int = float(np.sum(data * w_pos_eff) * dv_bohr3)
    neg_int = float(np.sum(data * w_neg_eff) * dv_bohr3)
    tot_int = pos_int + neg_int

    pos_vol = float(np.sum(w_pos_eff) * dv_ang3)
    neg_vol = float(np.sum(w_neg_eff) * dv_ang3)
    tot_vol = pos_vol + neg_vol

    pos_frac = (pos_int / tot_int) if abs(tot_int) > 1e-12 else 0.0
    method = "subvoxel_linear" if subvoxel else "binary"

    return PlaneIntegrationResult(
        total_integral=tot_int,
        positive_integral=pos_int,
        negative_integral=neg_int,
        positive_volume_ang3=pos_vol,
        negative_volume_ang3=neg_vol,
        total_volume_ang3=tot_vol,
        positive_fraction=pos_frac,
        plane=plane,
        method=method,
    )


def integrate_region(
    vol: VolumetricData,
    weights: np.ndarray,
    integrand: Optional[VolumetricData] = None,
) -> Dict[str, float]:
    """Integrate vol (or integrand) over an arbitrary weight mask w in [0, 1]."""
    target = integrand if integrand is not None else vol
    _check_matching_grid(vol, target)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != target.grid_data.shape:
        raise ValueError(f"Weight shape {w.shape} does not match grid {target.grid_data.shape}")

    dv_bohr3, dv_ang3 = voxel_volumes(vol)
    data = np.asarray(target.grid_data, dtype=np.float64)

    reg_int = float(np.sum(data * w) * dv_bohr3)
    comp_int = float(np.sum(data * (1.0 - w)) * dv_bohr3)
    reg_vol = float(np.sum(w) * dv_ang3)
    comp_vol = float(np.sum(1.0 - w) * dv_ang3)

    return {
        "integral": reg_int,
        "complement_integral": comp_int,
        "total_integral": reg_int + comp_int,
        "volume_ang3": reg_vol,
        "complement_volume_ang3": comp_vol,
    }


def compute_charge_displacement_curve(
    vol: VolumetricData,
    plane: CuttingPlane,
    n_bins: int = 120,
    integrand: Optional[VolumetricData] = None,
) -> ChargeDisplacementResult:
    """
    Compute 1D planar-averaged density and cumulative Charge Displacement Q(s) along plane.normal.

    Uses linear 2-bin splatting so oblique planes remain smooth and conserve total integral.
    """
    target = integrand if integrand is not None else vol
    _check_matching_grid(vol, target)
    nb = max(16, int(n_bins))

    dv_bohr3, _ = voxel_volumes(vol)
    centers = compute_voxel_centers(vol)
    s = np.tensordot(
        centers - plane.origin_ang.reshape(1, 1, 1, 3), plane.normal, axes=([3], [0])
    ).ravel()
    q = (np.asarray(target.grid_data, dtype=np.float64) * dv_bohr3).ravel()

    s_min = float(np.min(s))
    s_max = float(np.max(s))
    if s_max - s_min < 1e-9:
        s_max = s_min + 1.0

    ds = (s_max - s_min) / (nb - 1)
    u = (s - s_min) / ds
    idx0 = np.clip(np.floor(u).astype(np.int64), 0, nb - 2)
    frac = np.clip(u - idx0, 0.0, 1.0)

    hist = np.zeros(nb, dtype=np.float64)
    np.add.at(hist, idx0, q * (1.0 - frac))
    np.add.at(hist, idx0 + 1, q * frac)

    s_axis = np.linspace(s_min, s_max, nb, dtype=np.float64)
    linear_density = hist / ds
    cumulative = np.cumsum(hist)

    return ChargeDisplacementResult(
        s_angstrom=s_axis,
        linear_density_per_ang=linear_density,
        cumulative_integral=cumulative,
        plane=plane,
        total_integral=float(np.sum(q)),
    )


# ---------------------------------------------------------------------------
# Yu–Trinkle (2011) Near-Grid Weight Basin Partitioner (QTAIM / ELF / LOL)
# ---------------------------------------------------------------------------


def _atomic_number_for_symbol(symbol: str) -> Optional[int]:
    sym_alpha = "".join(ch for ch in (symbol or "") if ch.isalpha())
    sym = sym_alpha.capitalize()
    info = ELEMENT_DATA.get(sym)
    if info:
        z = int(info.get("atomic_number", 0))
        return z if z > 0 else None
    return None


def _is_grid_orthogonal(vol: VolumetricData, tol: float = 1e-4) -> bool:
    sx = np.asarray(vol.step_x, dtype=np.float64)
    sy = np.asarray(vol.step_y, dtype=np.float64)
    sz = np.asarray(vol.step_z, dtype=np.float64)
    nx = float(np.linalg.norm(sx))
    ny = float(np.linalg.norm(sy))
    nz = float(np.linalg.norm(sz))
    if nx < 1e-12 or ny < 1e-12 or nz < 1e-12:
        return False
    return (
        abs(float(np.dot(sx, sy))) / (nx * ny) < tol
        and abs(float(np.dot(sx, sz))) / (nx * nz) < tol
        and abs(float(np.dot(sy, sz))) / (ny * nz) < tol
    )


def _hybrid_trust_sphere_correction(
    molden_path: str,
    vol: VolumetricData,
    centers: np.ndarray,
    basins_by_atom: Dict[int, BasinInfo],
    trust_radius_bohr: float,
) -> None:
    """
    Replace coarse Cartesian grid integration inside r < r_trust around each nucleus
    with accurate Gauss-Legendre radial x Fibonacci spherical quadrature of Molden GTOs.
    """
    from .volumetric import (
        _eval_molden_density_on_coords,
        _load_fallback_molden,
        _load_pyscf_molden,
    )

    res = _load_pyscf_molden(molden_path)
    if res is None:
        res = _load_fallback_molden(molden_path)
    if res is None:
        raise RuntimeError(
            f"Could not load Molden wavefunction from '{molden_path}' for trust-sphere refinement."
        )
    mol = res[0]
    atom_coords_bohr = np.asarray(mol.atom_coords(), dtype=np.float64)
    natm = len(atom_coords_bohr)
    if natm == 0:
        return

    # Fibonacci sphere quadrature (110 points, equal-area weights 4*pi/N)
    n_ang = 110
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx_a = np.arange(n_ang, dtype=np.float64) + 0.5
    z_ang = 1.0 - 2.0 * idx_a / n_ang
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z_ang * z_ang))
    phi = golden_angle * idx_a
    ang_dirs = np.column_stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z_ang])
    ang_w = (4.0 * math.pi) / n_ang

    # 24-point Gauss-Legendre radial quadrature on [0, 1]
    gl_x, gl_w = np.polynomial.legendre.leggauss(24)
    u_rad = 0.5 * (gl_x + 1.0)
    w_rad = 0.5 * gl_w

    dv_bohr3, _ = voxel_volumes(vol)
    rho_grid = np.asarray(vol.grid_data, dtype=np.float64)
    centers_bohr = centers * ANGSTROM_TO_BOHR

    for atom_idx, b_info in basins_by_atom.items():
        if atom_idx < 0 or atom_idx >= natm:
            continue
        if natm > 1:
            dists = np.linalg.norm(atom_coords_bohr - atom_coords_bohr[atom_idx], axis=1)
            dists[atom_idx] = np.inf
            d_min = float(np.min(dists))
            r_trust = min(float(trust_radius_bohr), 0.35 * d_min)
        else:
            r_trust = float(trust_radius_bohr)

        if r_trust <= 1e-4:
            continue

        # 1. Coarse grid contribution inside r < r_trust
        d_vox = np.linalg.norm(
            centers_bohr - atom_coords_bohr[atom_idx].reshape(1, 1, 1, 3), axis=3
        )
        sphere_mask = d_vox < r_trust
        coarse_pop = float(np.sum(rho_grid[sphere_mask]) * dv_bohr3)

        # 2. Accurate spherical quadrature inside [0, r_trust]
        r_pts = r_trust * u_rad
        # Volume element r^2 dr dOmega
        r_weights = (r_pts**2) * (r_trust * w_rad) * ang_w
        pts = (
            atom_coords_bohr[atom_idx].reshape(1, 1, 3)
            + r_pts[:, None, None] * ang_dirs[None, :, :]
        ).reshape(-1, 3)
        wts = np.repeat(r_weights, n_ang)
        rho_exact = _eval_molden_density_on_coords(res, mol, pts)
        exact_pop = float(np.sum(rho_exact * wts))

        delta = exact_pop - coarse_pop
        b_info.trust_sphere_correction = delta
        b_info.population += delta
        if b_info.atomic_number is not None:
            b_info.net_charge = float(b_info.atomic_number) - b_info.population


def partition_basins_yu_trinkle(
    vol: VolumetricData,
    integrand: Optional[VolumetricData] = None,
    rho_cutoff: float = 1e-6,
    merge_distance_ang: float = 0.25,
    atom_assign_cutoff_ang: float = 0.6,
    molden_path: Optional[str] = None,
    trust_radius_bohr: float = 0.0,
) -> BasinPartitionResult:
    """
    Partition a 3D scalar field into QTAIM/ELF basins using the Yu–Trinkle (2011)
    near-grid weight algorithm (J. Chem. Phys. 134, 064111).

    Conserves total active integral to machine precision and eliminates Cartesian
    lattice bias via flux-weighted fractional boundary assignment.
    """
    if integrand is not None:
        _check_matching_grid(vol, integrand)

    rho = np.asarray(vol.grid_data, dtype=np.float64)
    nx, ny, nz = rho.shape
    n_total = nx * ny * nz
    dv_bohr3, dv_ang3 = voxel_volumes(vol)

    # Neighbor offsets and Voronoi face-flux weights
    sx_len = max(1e-9, float(np.linalg.norm(vol.step_x)))
    sy_len = max(1e-9, float(np.linalg.norm(vol.step_y)))
    sz_len = max(1e-9, float(np.linalg.norm(vol.step_z)))

    neighbors: List[Tuple[int, int, int, float]] = []
    if _is_grid_orthogonal(vol):
        ax = (sy_len * sz_len) / sx_len
        ay = (sx_len * sz_len) / sy_len
        az = (sx_len * sy_len) / sz_len
        neighbors = [
            (-1, 0, 0, ax),
            (1, 0, 0, ax),
            (0, -1, 0, ay),
            (0, 1, 0, ay),
            (0, 0, -1, az),
            (0, 0, 1, az),
        ]
    else:
        sx_v = np.asarray(vol.step_x, dtype=np.float64)
        sy_v = np.asarray(vol.step_y, dtype=np.float64)
        sz_v = np.asarray(vol.step_z, dtype=np.float64)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    d_vec = dx * sx_v + dy * sy_v + dz * sz_v
                    d2 = float(np.dot(d_vec, d_vec))
                    if d2 > 1e-12:
                        neighbors.append((dx, dy, dz, 1.0 / d2))

    rho_flat = rho.ravel()
    active_mask = rho_flat >= float(rho_cutoff)
    active_indices = np.flatnonzero(active_mask)

    # Sort active voxels strictly descending by density
    order = np.argsort(-rho_flat[active_indices], kind="mergesort")
    sorted_active = active_indices[order]

    basin_id_flat = np.full(n_total, -1, dtype=np.int32)
    boundary_weights: Dict[int, Dict[int, float]] = {}
    attractors_flat: List[int] = []

    stride_y = nz
    stride_x = ny * nz

    for v in sorted_active:
        v_int = int(v)
        iz = v_int % nz
        iy = (v_int // nz) % ny
        ix = v_int // stride_x
        rho_v = rho_flat[v_int]

        higher_u: List[int] = []
        higher_flux: List[float] = []
        flux_sum = 0.0

        for dx, dy, dz, alpha in neighbors:
            nx_i = ix + dx
            ny_i = iy + dy
            nz_i = iz + dz
            if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz:
                u = nx_i * stride_x + ny_i * stride_y + nz_i
                diff = rho_flat[u] - rho_v
                if diff > 0.0:
                    f = alpha * diff
                    higher_u.append(u)
                    higher_flux.append(f)
                    flux_sum += f

        if not higher_u:
            # Local maximum (attractor)
            b_id = len(attractors_flat)
            attractors_flat.append(v_int)
            basin_id_flat[v_int] = b_id
            continue

        # Fast path: check if all higher neighbors are pure interior voxels of one basin
        first_u = higher_u[0]
        first_b = int(basin_id_flat[first_u])
        if first_u not in boundary_weights and first_b >= 0:
            all_same_pure = True
            for u in higher_u[1:]:
                if u in boundary_weights or int(basin_id_flat[u]) != first_b:
                    all_same_pure = False
                    break
            if all_same_pure:
                basin_id_flat[v_int] = first_b
                continue

        # Boundary voxel: propagate fractional basin weights
        w_map: Dict[int, float] = {}
        inv_flux = 1.0 / flux_sum
        for u, f in zip(higher_u, higher_flux):
            p = f * inv_flux
            u_w = boundary_weights.get(u)
            if u_w is None:
                b_u = int(basin_id_flat[u])
                if b_u >= 0:
                    w_map[b_u] = w_map.get(b_u, 0.0) + p
            else:
                for b_u, wb in u_w.items():
                    w_map[b_u] = w_map.get(b_u, 0.0) + p * wb

        if len(w_map) == 1:
            only_b = next(iter(w_map))
            basin_id_flat[v_int] = only_b
        elif w_map:
            dom_b = max(w_map.items(), key=lambda kv: kv[1])[0]
            basin_id_flat[v_int] = dom_b
            boundary_weights[v_int] = w_map

    # Merge spurious secondary maxima within merge_distance_ang of a higher maximum
    centers = compute_voxel_centers(vol)
    n_raw = len(attractors_flat)
    remap = list(range(n_raw))
    if merge_distance_ang > 0.0 and n_raw > 1:
        attr_coords = []
        for v_a in attractors_flat:
            iz_a = v_a % nz
            iy_a = (v_a // nz) % ny
            ix_a = v_a // stride_x
            attr_coords.append(centers[ix_a, iy_a, iz_a])
        attr_coords_arr = np.asarray(attr_coords, dtype=np.float64)
        # attractors_flat is already ordered descending by rho_flat
        for i in range(n_raw):
            if remap[i] != i:
                continue
            for j in range(i + 1, n_raw):
                if remap[j] != j:
                    continue
                if (
                    float(np.linalg.norm(attr_coords_arr[j] - attr_coords_arr[i]))
                    <= merge_distance_ang
                ):
                    remap[j] = i

    # Compact surviving basin IDs 0..K-1
    surviving = sorted(set(remap))
    compact_map = {old: new for new, old in enumerate(surviving)}
    full_map = [compact_map[remap[i]] for i in range(n_raw)]
    k_basins = len(surviving)

    if k_basins != n_raw:
        map_arr = np.asarray(full_map, dtype=np.int32)
        pos_mask = basin_id_flat >= 0
        basin_id_flat[pos_mask] = map_arr[basin_id_flat[pos_mask]]
        new_bw: Dict[int, Dict[int, float]] = {}
        for v_int, w_map in boundary_weights.items():
            merged_w: Dict[int, float] = {}
            for old_b, w_val in w_map.items():
                nb = full_map[old_b]
                merged_w[nb] = merged_w.get(nb, 0.0) + w_val
            if len(merged_w) == 1:
                basin_id_flat[v_int] = next(iter(merged_w))
            else:
                new_bw[v_int] = merged_w
                basin_id_flat[v_int] = max(merged_w.items(), key=lambda kv: kv[1])[0]
        boundary_weights = new_bw

    # Accumulate populations, volumes, and optional secondary integrand
    pop = np.zeros(k_basins, dtype=np.float64)
    vol_ang = np.zeros(k_basins, dtype=np.float64)
    vox_count = np.zeros(k_basins, dtype=np.int64)
    sec_pop = np.zeros(k_basins, dtype=np.float64) if integrand is not None else None
    sec_flat = (
        np.asarray(integrand.grid_data, dtype=np.float64).ravel() if integrand is not None else None
    )

    # Interior voxels (exclude boundary voxels first, then add fractional weights)
    is_boundary = np.zeros(n_total, dtype=bool)
    if boundary_weights:
        is_boundary[list(boundary_weights.keys())] = True

    interior_mask = (basin_id_flat >= 0) & (~is_boundary)
    int_ids = basin_id_flat[interior_mask]
    int_idx = np.flatnonzero(interior_mask)

    if len(int_idx) > 0:
        np.add.at(pop, int_ids, rho_flat[int_idx] * dv_bohr3)
        np.add.at(vol_ang, int_ids, dv_ang3)
        np.add.at(vox_count, int_ids, 1)
        if sec_pop is not None and sec_flat is not None:
            np.add.at(sec_pop, int_ids, sec_flat[int_idx] * dv_bohr3)

    for v_int, w_map in boundary_weights.items():
        r_val = rho_flat[v_int] * dv_bohr3
        s_val = (sec_flat[v_int] * dv_bohr3) if sec_flat is not None else 0.0
        dom_b = int(basin_id_flat[v_int])
        if dom_b >= 0:
            vox_count[dom_b] += 1
        for b_id, wb in w_map.items():
            pop[b_id] += wb * r_val
            vol_ang[b_id] += wb * dv_ang3
            if sec_pop is not None:
                sec_pop[b_id] += wb * s_val

    # Build BasinInfo list and assign nearest atoms
    atom_coords = (
        np.asarray(vol.atom_coords, dtype=np.float64)
        if len(vol.atom_coords) > 0
        else np.empty((0, 3))
    )
    symbols = list(vol.symbols or [])

    surviving_attractors = [attractors_flat[s_old] for s_old in surviving]
    basins: List[BasinInfo] = []
    basins_by_atom: Dict[int, BasinInfo] = {}

    for b_id, v_a in enumerate(surviving_attractors):
        iz_a = v_a % nz
        iy_a = (v_a // nz) % ny
        ix_a = v_a // stride_x
        coord_a = centers[ix_a, iy_a, iz_a].copy()

        atom_idx: Optional[int] = None
        atom_sym: Optional[str] = None
        atom_z: Optional[int] = None
        net_q: Optional[float] = None

        if len(atom_coords) > 0:
            dists = np.linalg.norm(atom_coords - coord_a.reshape(1, 3), axis=1)
            nearest = int(np.argmin(dists))
            if float(dists[nearest]) <= atom_assign_cutoff_ang:
                atom_idx = nearest
                raw_sym = symbols[nearest] if nearest < len(symbols) else ""
                atom_sym = "".join(ch for ch in raw_sym if ch.isalpha()).capitalize() or None
                if atom_sym:
                    atom_z = _atomic_number_for_symbol(atom_sym)
                if atom_z is not None:
                    net_q = float(atom_z) - float(pop[b_id])

        b_info = BasinInfo(
            basin_id=b_id,
            attractor_voxel=(ix_a, iy_a, iz_a),
            attractor_coord_ang=coord_a,
            max_value=float(rho_flat[v_a]),
            population=float(pop[b_id]),
            secondary_integral=float(sec_pop[b_id]) if sec_pop is not None else None,
            volume_ang3=float(vol_ang[b_id]),
            voxel_count=int(vox_count[b_id]),
            atom_index=atom_idx,
            atom_symbol=atom_sym,
            atomic_number=atom_z,
            net_charge=net_q,
        )
        basins.append(b_info)
        if atom_idx is not None and atom_idx not in basins_by_atom:
            basins_by_atom[atom_idx] = b_info

    method_name = "Yu-Trinkle (2011) Near-Grid Weight"
    if molden_path and trust_radius_bohr > 0.0 and integrand is None and basins_by_atom:
        _hybrid_trust_sphere_correction(
            molden_path=molden_path,
            vol=vol,
            centers=centers,
            basins_by_atom=basins_by_atom,
            trust_radius_bohr=trust_radius_bohr,
        )
        method_name = "Hybrid Yu-Trinkle + Nuclear Trust-Sphere"

    vac_mask = basin_id_flat < 0
    vacuum_int = float(np.sum(rho_flat[vac_mask]) * dv_bohr3) if np.any(vac_mask) else 0.0
    total_int = float(sum(b.population for b in basins))
    total_sec = (
        float(sum(b.secondary_integral for b in basins if b.secondary_integral is not None))
        if sec_pop is not None
        else None
    )

    return BasinPartitionResult(
        basins=basins,
        basin_id_grid=basin_id_flat.reshape(nx, ny, nz),
        boundary_weights=boundary_weights,
        total_integral=total_int,
        vacuum_integral=vacuum_int,
        total_secondary_integral=total_sec,
        method=method_name,
        grid_shape=(nx, ny, nz),
    )


def integrate_field_over_basins(
    partition: BasinPartitionResult,
    vol: VolumetricData,
    integrand: VolumetricData,
) -> List[float]:
    """Reuse an existing BasinPartitionResult to integrate a secondary scalar field."""
    _check_matching_grid(vol, integrand)
    if integrand.grid_data.shape != partition.grid_shape:
        raise ValueError(
            f"Integrand shape {integrand.grid_data.shape} does not match partition {partition.grid_shape}"
        )

    dv_bohr3, _ = voxel_volumes(vol)
    k_basins = len(partition.basins)
    totals = np.zeros(k_basins, dtype=np.float64)
    data_flat = np.asarray(integrand.grid_data, dtype=np.float64).ravel()
    bid_flat = partition.basin_id_grid.ravel()

    is_boundary = np.zeros(bid_flat.size, dtype=bool)
    if partition.boundary_weights:
        is_boundary[list(partition.boundary_weights.keys())] = True

    interior_mask = (bid_flat >= 0) & (~is_boundary)
    int_idx = np.flatnonzero(interior_mask)
    if len(int_idx) > 0:
        np.add.at(totals, bid_flat[int_idx], data_flat[int_idx] * dv_bohr3)

    for v_int, w_map in partition.boundary_weights.items():
        val = data_flat[v_int] * dv_bohr3
        for b_id, wb in w_map.items():
            totals[b_id] += wb * val

    return [float(x) for x in totals]


# ---------------------------------------------------------------------------
# Track B: Analytical Becke / Voronoi / Plane Quadrature via PySCF
# ---------------------------------------------------------------------------


def integrate_molden_becke_quadrature(
    molden_path: str,
    partition_mode: str = "becke",
    plane: Optional[CuttingPlane] = None,
    grid_level: int = 2,
    spin_density: bool = False,
) -> Dict[str, Any]:
    """
    High-precision real-space integration directly from a Molden wavefunction
    using PySCF atom-centered Becke quadrature grids.

    Args:
        molden_path: Path to .molden / .molden.input file.
        partition_mode: "becke", "voronoi", or "plane".
        plane: Required when partition_mode == "plane".
        grid_level: PySCF Grids.level (1=coarse, 2=medium, 3=fine).
        spin_density: If True, integrate rho_alpha - rho_beta instead of total rho.
    """
    try:
        from pyscf import dft
    except ImportError as exc:
        raise RuntimeError(
            "PySCF is required for analytical Becke/Voronoi quadrature. "
            "Install pyscf or use the 3D Grid Yu-Trinkle / Plane integration modes."
        ) from exc

    from .volumetric import (
        _eval_molden_density_on_coords,
        _load_fallback_molden,
        _load_pyscf_molden,
    )

    res = _load_pyscf_molden(molden_path)
    if res is None:
        res = _load_fallback_molden(molden_path)
    if res is None:
        raise RuntimeError(f"Could not parse Molden file '{molden_path}'.")

    mol = res[0]
    mo_coeff = np.asarray(res[2])
    mo_occ = np.asarray(res[3]) if len(res) > 3 and res[3] is not None else None

    def _eval_field(coords_bohr: np.ndarray) -> np.ndarray:
        if not spin_density:
            return _eval_molden_density_on_coords(res, mol, coords_bohr)
        if mo_coeff.ndim != 3 or mo_coeff.shape[0] != 2:
            return np.zeros(len(coords_bohr), dtype=np.float64)
        out = np.zeros(len(coords_bohr), dtype=np.float64)
        chunk = 8000
        for start in range(0, len(coords_bohr), chunk):
            ao = mol.eval_gto("GTOval", coords_bohr[start : start + chunk])
            for s_idx, sign in ((0, 1.0), (1, -1.0)):
                occ_s = (
                    mo_occ[s_idx]
                    if mo_occ is not None and mo_occ.ndim == 2
                    else np.zeros(mo_coeff.shape[2])
                )
                mask = occ_s > 1e-8
                if np.any(mask):
                    psi = ao @ mo_coeff[s_idx, :, mask].T
                    out[start : start + chunk] += sign * np.sum(
                        (psi * psi) * occ_s[mask][None, :], axis=1
                    )
        return out

    grids = dft.gen_grid.Grids(mol)
    grids.level = int(grid_level)
    mode_l = (partition_mode or "becke").lower()

    if mode_l == "becke":
        atom_grids_tab = grids.gen_atomic_grids(mol)
        radii_adj = getattr(getattr(dft, "radi", None), "becke_atomic_radii_adjust", None)
        coords_list, weights_list = dft.gen_grid.get_partition(
            mol, atom_grids_tab, radii_adjust=radii_adj, concat=False
        )
        atoms_out: List[Dict[str, Any]] = []
        total_int = 0.0
        for i in range(mol.natm):
            c_i = coords_list[i]
            w_i = weights_list[i]
            rho_i = _eval_field(c_i)
            pop_i = float(np.sum(rho_i * w_i))
            sym = mol.atom_symbol(i)
            z_i = (
                int(mol.atom_charge(i))
                if hasattr(mol, "atom_charge")
                else (_atomic_number_for_symbol(sym) or 0)
            )
            atoms_out.append(
                {
                    "atom_index": i,
                    "symbol": sym,
                    "atomic_number": z_i,
                    "population": pop_i,
                    "charge": (float(z_i) - pop_i) if not spin_density else None,
                }
            )
            total_int += pop_i
        return {
            "mode": "becke",
            "total_integral": total_int,
            "atoms": atoms_out,
            "spin_density": spin_density,
        }

    grids.build()
    coords_bohr = np.asarray(grids.coords, dtype=np.float64)
    weights = np.asarray(grids.weights, dtype=np.float64)
    rho = _eval_field(coords_bohr)
    total_int = float(np.sum(rho * weights))

    if mode_l == "voronoi":
        atom_coords_bohr = np.asarray(mol.atom_coords(), dtype=np.float64)
        # Chunk distance matrix for memory safety on large grids
        nearest = np.empty(len(coords_bohr), dtype=np.int64)
        chunk = 16000
        for start in range(0, len(coords_bohr), chunk):
            d2 = np.sum(
                (coords_bohr[start : start + chunk, None, :] - atom_coords_bohr[None, :, :]) ** 2,
                axis=2,
            )
            nearest[start : start + chunk] = np.argmin(d2, axis=1)

        atoms_out = []
        for i in range(mol.natm):
            m = nearest == i
            pop_i = float(np.sum(rho[m] * weights[m]))
            sym = mol.atom_symbol(i)
            z_i = (
                int(mol.atom_charge(i))
                if hasattr(mol, "atom_charge")
                else (_atomic_number_for_symbol(sym) or 0)
            )
            atoms_out.append(
                {
                    "atom_index": i,
                    "symbol": sym,
                    "atomic_number": z_i,
                    "population": pop_i,
                    "charge": (float(z_i) - pop_i) if not spin_density else None,
                }
            )
        return {
            "mode": "voronoi",
            "total_integral": total_int,
            "atoms": atoms_out,
            "spin_density": spin_density,
        }

    if mode_l == "plane":
        if plane is None:
            raise ValueError("partition_mode='plane' requires a CuttingPlane.")
        coords_ang = coords_bohr * BOHR_TO_ANGSTROM
        s = (coords_ang - plane.origin_ang.reshape(1, 3)) @ plane.normal
        # Split points lying exactly on the plane 50/50 so symmetry planes through nuclei are exact
        w_pos = np.where(s > 1e-12, 1.0, np.where(s < -1e-12, 0.0, 0.5))
        pos_int = float(np.sum(rho * weights * w_pos))
        neg_int = float(np.sum(rho * weights * (1.0 - w_pos)))
        return {
            "mode": "plane",
            "total_integral": total_int,
            "positive_integral": pos_int,
            "negative_integral": neg_int,
            "positive_fraction": (pos_int / total_int) if abs(total_int) > 1e-12 else 0.0,
            "plane": plane,
            "spin_density": spin_density,
        }

    raise ValueError(
        f"Unknown partition_mode '{partition_mode}'. Expected 'becke', 'voronoi', or 'plane'."
    )


# ---------------------------------------------------------------------------
# 3D Visualization Mesh Builders & Cube Export
# ---------------------------------------------------------------------------


def build_cutting_plane_mesh(
    vol: VolumetricData,
    plane: CuttingPlane,
    color: Tuple[float, float, float] = (0.15, 0.75, 0.95),
) -> IsosurfaceMesh:
    """Build a translucent 3D quad mesh representing the CuttingPlane within vol's bounding box."""
    origin = np.asarray(vol.origin, dtype=np.float64)
    diag = (
        max(1, vol.voxels_x - 1) * np.asarray(vol.step_x, dtype=np.float64)
        + max(1, vol.voxels_y - 1) * np.asarray(vol.step_y, dtype=np.float64)
        + max(1, vol.voxels_z - 1) * np.asarray(vol.step_z, dtype=np.float64)
    )
    half_extent = 0.55 * max(2.0, float(np.linalg.norm(diag)))

    # Construct orthonormal basis (u, v, n)
    n = plane.normal
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)

    # Project box center onto the plane so the quad stays centered over the molecule
    box_center = origin + 0.5 * diag
    proj_center = box_center - float(np.dot(box_center - plane.origin_ang, n)) * n

    corners = np.array(
        [
            proj_center - half_extent * u - half_extent * v,
            proj_center + half_extent * u - half_extent * v,
            proj_center + half_extent * u + half_extent * v,
            proj_center - half_extent * u + half_extent * v,
        ],
        dtype=np.float32,
    )
    normals = np.tile(n.astype(np.float32), (4, 1))
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)

    return IsosurfaceMesh(
        isovalue=0.0,
        vertices=corners,
        normals=normals,
        faces=faces,
        color=color,
    )


def build_basin_boundary_mesh(
    vol: VolumetricData,
    partition: BasinPartitionResult,
    basin_id: int,
    color: Tuple[float, float, float] = (0.95, 0.55, 0.15),
) -> Optional[IsosurfaceMesh]:
    """
    Build a smooth 3D zero-flux boundary surface for a given basin_id by extracting
    the 0.5 isosurface of the fractional basin membership field W_b(r) in [0, 1].
    """
    bid_flat = partition.basin_id_grid.ravel()
    w_field = (bid_flat == int(basin_id)).astype(np.float32)

    for v_int, w_map in partition.boundary_weights.items():
        w_field[v_int] = float(w_map.get(int(basin_id), 0.0))

    if float(np.max(w_field)) < 0.5:
        return None

    w_vol = VolumetricData(
        title=f"Basin {basin_id} Boundary",
        comment="Fractional zero-flux basin membership field",
        symbols=vol.symbols,
        atom_coords=vol.atom_coords,
        origin=vol.origin,
        voxels_x=vol.voxels_x,
        voxels_y=vol.voxels_y,
        voxels_z=vol.voxels_z,
        step_x=vol.step_x,
        step_y=vol.step_y,
        step_z=vol.step_z,
        grid_data=w_field.reshape(partition.grid_shape),
        is_orbital=False,
    )
    return extract_isosurface(w_vol, isovalue=0.5, color=color)


def export_basin_grid_cube(
    vol: VolumetricData,
    partition: BasinPartitionResult,
    output_path: str,
) -> None:
    """Export the integer basin ID map (-1 = vacuum, 0..K-1 = basin ID) as a .cube file."""
    basin_vol = VolumetricData(
        title="QTAIM / Real-Space Basin ID Map",
        comment=f"Generated by AgyMol ({partition.method})",
        symbols=vol.symbols,
        atom_coords=vol.atom_coords,
        origin=vol.origin,
        voxels_x=vol.voxels_x,
        voxels_y=vol.voxels_y,
        voxels_z=vol.voxels_z,
        step_x=vol.step_x,
        step_y=vol.step_y,
        step_z=vol.step_z,
        grid_data=partition.basin_id_grid.astype(np.float32),
        is_orbital=False,
    )
    write_cube_file(output_path, basin_vol)
