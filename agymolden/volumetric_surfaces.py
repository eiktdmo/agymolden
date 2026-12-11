"""
Isosurface extraction (Marching Cubes & Pure-NumPy Marching Tetrahedra) and density-mapped meshes.
"""

import logging
import math
import warnings
from typing import List, Optional, Tuple

import numpy as np

from .volumetric_io import IsosurfaceMesh, VolumetricData

log = logging.getLogger(__name__)

try:
    from skimage.measure import marching_cubes

    _HAS_MARCHING_CUBES = True
except ImportError:
    marching_cubes = None
    _HAS_MARCHING_CUBES = True  # Pure-NumPy marching tetrahedra fallback is always available


def _pure_numpy_marching_tetrahedra(
    grid: np.ndarray, level: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy vectorized Marching Tetrahedra isosurface extractor.
    Provides a zero-compiler fallback when scikit-image is not installed.
    Decomposes each 3D voxel cube into 6 tetrahedra and interpolates edge crossings.
    """
    nx, ny, nz = grid.shape
    if nx < 2 or ny < 2 or nz < 2:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint32), np.empty((0, 3))

    # 8 cube corner offsets: (dx, dy, dz)
    # 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0), 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    c_offsets = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )

    # 6 tetrahedra sharing the main diagonal (0 -> 6)
    tets = [
        (0, 5, 1, 6),
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
    ]

    # Precompute voxel values at the 8 corners for active cells
    v0 = grid[:-1, :-1, :-1]
    v1 = grid[1:, :-1, :-1]
    v2 = grid[1:, 1:, :-1]
    v3 = grid[:-1, 1:, :-1]
    v4 = grid[:-1, :-1, 1:]
    v5 = grid[1:, :-1, 1:]
    v6 = grid[1:, 1:, 1:]
    v7 = grid[:-1, 1:, 1:]

    c_min = np.minimum.reduce([v0, v1, v2, v3, v4, v5, v6, v7])
    c_max = np.maximum.reduce([v0, v1, v2, v3, v4, v5, v6, v7])
    active_mask = (c_min <= level) & (c_max >= level)
    ix, iy, iz = np.nonzero(active_mask)
    if len(ix) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint32), np.empty((0, 3))

    base_coords = np.column_stack([ix, iy, iz]).astype(np.float32)
    c_vals = np.column_stack(
        [
            v0[ix, iy, iz],
            v1[ix, iy, iz],
            v2[ix, iy, iz],
            v3[ix, iy, iz],
            v4[ix, iy, iz],
            v5[ix, iy, iz],
            v6[ix, iy, iz],
            v7[ix, iy, iz],
        ]
    ).astype(np.float32) - float(level)

    all_tris = []

    def _interp(p_a, p_b, val_a, val_b):
        denom = val_a - val_b
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        t = np.clip(val_a / denom, 0.0, 1.0)[:, None]
        return p_a + t * (p_b - p_a)

    for t0, t1, t2, t3 in tets:
        p = [base_coords + c_offsets[tk] for tk in (t0, t1, t2, t3)]
        val = [c_vals[:, tk] for tk in (t0, t1, t2, t3)]
        # Classify vertices > 0
        b0 = val[0] > 0.0
        b1 = val[1] > 0.0
        b2 = val[2] > 0.0
        b3 = val[3] > 0.0
        code = (
            (b0.astype(np.int32) << 3)
            | (b1.astype(np.int32) << 2)
            | (b2.astype(np.int32) << 1)
            | b3.astype(np.int32)
        )

        for case_id in range(1, 15):
            sel = np.nonzero(code == case_id)[0]
            if len(sel) == 0:
                continue
            ins = [i for i in range(4) if (case_id >> (3 - i)) & 1]
            outs = [i for i in range(4) if not ((case_id >> (3 - i)) & 1)]

            if len(ins) == 1:
                i0 = ins[0]
                o0, o1, o2 = outs
                va = _interp(p[i0][sel], p[o0][sel], val[i0][sel], val[o0][sel])
                vb = _interp(p[i0][sel], p[o1][sel], val[i0][sel], val[o1][sel])
                vc = _interp(p[i0][sel], p[o2][sel], val[i0][sel], val[o2][sel])
                all_tris.append(np.stack([va, vb, vc], axis=1))
            elif len(ins) == 3:
                o0 = outs[0]
                i0, i1, i2 = ins
                va = _interp(p[o0][sel], p[i0][sel], val[o0][sel], val[i0][sel])
                vb = _interp(p[o0][sel], p[i2][sel], val[o0][sel], val[i2][sel])
                vc = _interp(p[o0][sel], p[i1][sel], val[o0][sel], val[i1][sel])
                all_tris.append(np.stack([va, vb, vc], axis=1))
            elif len(ins) == 2:
                i0, i1 = ins
                o0, o1 = outs
                v00 = _interp(p[i0][sel], p[o0][sel], val[i0][sel], val[o0][sel])
                v01 = _interp(p[i0][sel], p[o1][sel], val[i0][sel], val[o1][sel])
                v10 = _interp(p[i1][sel], p[o0][sel], val[i1][sel], val[o0][sel])
                v11 = _interp(p[i1][sel], p[o1][sel], val[i1][sel], val[o1][sel])
                all_tris.append(np.stack([v00, v01, v11], axis=1))
                all_tris.append(np.stack([v00, v11, v10], axis=1))

    if not all_tris:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint32), np.empty((0, 3))

    tris = np.concatenate(all_tris, axis=0)  # shape (N_tri, 3, 3)
    verts_vox = tris.reshape(-1, 3)
    faces = np.arange(len(verts_vox), dtype=np.uint32).reshape(-1, 3)

    # Compute outward normals from gradient of scalar field (-grad(field))
    gx, gy, gz = np.gradient(grid)
    vi = np.clip(np.round(verts_vox[:, 0]).astype(int), 0, nx - 1)
    vj = np.clip(np.round(verts_vox[:, 1]).astype(int), 0, ny - 1)
    vk = np.clip(np.round(verts_vox[:, 2]).astype(int), 0, nz - 1)
    normals = -np.column_stack([gx[vi, vj, vk], gy[vi, vj, vk], gz[vi, vj, vk]]).astype(np.float32)
    n_norm = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    normals /= n_norm
    return verts_vox, faces, normals


def extract_isosurface(
    vol_data: VolumetricData,
    isovalue: float = 0.03,
    color: Tuple[float, float, float] = (0.2, 0.6, 1.0),
) -> Optional[IsosurfaceMesh]:
    """
    Extract a 3D polygonal triangle mesh at the given isovalue using Marching Cubes.
    Transforms voxel coordinates back into Angstrom 3D Cartesian space.
    """
    if not _HAS_MARCHING_CUBES:
        raise RuntimeError(
            "scikit-image is required for Marching Cubes surface extraction.\n"
            "Install it with:  pip install scikit-image  (or: pip install .[all])"
        )

    grid = vol_data.grid_data
    val_min, val_max = float(np.min(grid)), float(np.max(grid))

    if isovalue < val_min or isovalue > val_max:
        return None

    try:
        if marching_cubes is not None:
            # marching_cubes returns vertices in fractional voxel coordinates (0 to nx-1, etc.)
            # Suppress NumPy 2.5+ in-place shape mutation warnings originating inside skimage Lewiner implementation
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DeprecationWarning,
                    message=".*Setting the shape on a NumPy array.*",
                )
                verts_vox, faces, normals, _ = marching_cubes(grid, level=isovalue)
        else:
            verts_vox, faces, normals = _pure_numpy_marching_tetrahedra(grid, level=isovalue)
    except (RuntimeError, ValueError):
        return None

    if len(verts_vox) == 0:
        return None

    # Transform voxel coords (i, j, k) to 3D Cartesian world space:
    # r = origin + i * step_x + j * step_y + k * step_z
    v_i = verts_vox[:, 0:1]
    v_j = verts_vox[:, 1:2]
    v_k = verts_vox[:, 2:3]

    world_verts = (
        vol_data.origin + v_i * vol_data.step_x + v_j * vol_data.step_y + v_k * vol_data.step_z
    ).astype(np.float32)

    # Normals transformation: inverse transpose of affine matrix
    aff_matrix = np.column_stack([vol_data.step_x, vol_data.step_y, vol_data.step_z])
    inv_t = np.linalg.inv(aff_matrix).T
    world_normals = (normals @ inv_t).astype(np.float32)
    norms = np.linalg.norm(world_normals, axis=1, keepdims=True) + 1e-12
    world_normals /= norms

    return IsosurfaceMesh(
        isovalue=isovalue,
        vertices=world_verts,
        normals=world_normals,
        faces=faces.astype(np.uint32),
        color=color,
    )


def generate_orbital_surfaces(
    vol_data: VolumetricData,
    isovalue: float = 0.03,
    pos_color: Tuple[float, float, float] = (0.22, 0.58, 0.94),  # Vibrant Cyan-Blue (+)
    neg_color: Tuple[float, float, float] = (0.95, 0.30, 0.25),  # Vibrant Coral-Red (-)
) -> List[IsosurfaceMesh]:
    """Generate both positive and negative lobe isosurfaces for molecular orbitals."""
    meshes = []
    # Positive lobe
    mesh_pos = extract_isosurface(vol_data, isovalue=+abs(isovalue), color=pos_color)
    if mesh_pos is not None:
        meshes.append(mesh_pos)

    # Negative lobe (if grid has negative values)
    if np.min(vol_data.grid_data) < -1e-5:
        mesh_neg = extract_isosurface(vol_data, isovalue=-abs(isovalue), color=neg_color)
        if mesh_neg is not None:
            meshes.append(mesh_neg)

    return meshes


def build_density_colormap_slice_mesh(
    vol_data: VolumetricData,
    plane: str = "AUTO",
    offset_angstrom: float = 0.0,
    colormap_name: str = "viridis",
    log_scale: bool = True,
    resolution: int = 88,
    alpha: float = 0.88,
) -> IsosurfaceMesh:
    """Build a 3D color-mapped slice plane mesh from any VolumetricData density grid."""
    from scipy.ndimage import map_coordinates

    res = max(16, int(resolution))
    origin = np.asarray(vol_data.origin, dtype=np.float64)
    step_mat = np.column_stack(
        [
            np.asarray(vol_data.step_x, dtype=np.float64),
            np.asarray(vol_data.step_y, dtype=np.float64),
            np.asarray(vol_data.step_z, dtype=np.float64),
        ]
    )
    inv_step_mat = np.linalg.inv(step_mat)
    box_diag = (
        (vol_data.voxels_x - 1) * step_mat[:, 0]
        + (vol_data.voxels_y - 1) * step_mat[:, 1]
        + (vol_data.voxels_z - 1) * step_mat[:, 2]
    )
    p_min = np.minimum(origin, origin + box_diag)
    p_max = np.maximum(origin, origin + box_diag)
    box_center = 0.5 * (p_min + p_max)

    plane_key = (plane or "AUTO").upper()
    if plane_key == "AUTO":
        coords = (
            np.asarray(vol_data.atom_coords, dtype=np.float64)
            if len(vol_data.atom_coords) > 0
            else np.empty((0, 3))
        )
        if len(coords) >= 2:
            stds = np.std(coords, axis=0)
            min_ax = int(np.argmin(stds))
            plane_key = ("YZ", "XZ", "XY")[min_ax]
        else:
            plane_key = "XY"

    if plane_key == "XZ":
        ax1, ax2, ax_n = 0, 2, 1
        n_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    elif plane_key == "YZ":
        ax1, ax2, ax_n = 1, 2, 0
        n_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:  # XY
        ax1, ax2, ax_n = 0, 1, 2
        n_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    u_vals = np.linspace(p_min[ax1], p_max[ax1], res, dtype=np.float64)
    v_vals = np.linspace(p_min[ax2], p_max[ax2], res, dtype=np.float64)
    uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")

    pts = np.empty((res * res, 3), dtype=np.float64)
    pts[:, ax1] = uu.ravel()
    pts[:, ax2] = vv.ravel()
    pts[:, ax_n] = box_center[ax_n] + float(offset_angstrom)

    vox_coords = ((pts - origin[None, :]) @ inv_step_mat.T).T
    rho_slice = map_coordinates(
        np.asarray(vol_data.grid_data, dtype=np.float64),
        vox_coords,
        order=1,
        mode="constant",
        cval=0.0,
    )

    if log_scale:
        vals = np.log10(np.maximum(np.abs(rho_slice), 1e-6))
        pos_vals = vals[vals > -5.9]
        vmin = max(-6.0, float(np.percentile(pos_vals, 5)) if len(pos_vals) > 0 else -5.0)
        vmax = max(vmin + 0.5, float(np.max(vals)))
        cbar_title = "log10 Density (e/a0^3)"
    else:
        vals = rho_slice
        vmin = float(np.min(vals))
        vmax = max(vmin + 1e-6, float(np.max(vals)))
        cbar_title = "Density rho (e/a0^3)"

    norm_val = np.clip((vals - vmin) / max(1e-9, vmax - vmin), 0.0, 1.0)
    try:
        import matplotlib as mpl

        cmap = mpl.colormaps.get(colormap_name, mpl.colormaps["viridis"])
        rgb = cmap(norm_val)[:, :3].astype(np.float32)
    except Exception:
        rgb = np.column_stack(
            [norm_val, 0.5 * (1.0 - np.abs(2.0 * norm_val - 1.0)), 1.0 - norm_val]
        ).astype(np.float32)

    idx_grid = np.arange(res * res, dtype=np.uint32).reshape(res, res)
    i00 = idx_grid[:-1, :-1].ravel()
    i10 = idx_grid[1:, :-1].ravel()
    i01 = idx_grid[:-1, 1:].ravel()
    i11 = idx_grid[1:, 1:].ravel()
    faces = np.vstack(
        [
            np.column_stack([i00, i10, i11]),
            np.column_stack([i00, i11, i01]),
        ]
    ).astype(np.uint32)

    normals = np.tile(n_vec, (res * res, 1))
    return IsosurfaceMesh(
        isovalue=0.0,
        vertices=pts.astype(np.float32),
        normals=normals,
        faces=faces,
        color=(0.2, 0.7, 0.6),
        vertex_colors=rgb,
        surface_values=vals.astype(np.float32),
        esp_range=(vmin, vmax),
        colormap_name=colormap_name,
        colorbar_title=cbar_title,
    )


def build_density_mapped_vdw_mesh(
    vol_data: VolumetricData,
    vdw_scale: float = 0.85,
    colormap_name: str = "viridis",
    log_scale: bool = False,
    grid_n: int = 48,
) -> Optional[IsosurfaceMesh]:
    """Map 3D density onto a smooth Gaussian vdW molecular envelope (like 3D ESP-mapped density)."""
    from scipy.ndimage import map_coordinates

    coords = np.asarray(vol_data.atom_coords, dtype=np.float64)
    if len(coords) == 0:
        return build_density_colormap_slice_mesh(
            vol_data, colormap_name=colormap_name, log_scale=log_scale
        )

    try:
        from .elements import get_vdw_radius

        radii = np.array(
            [max(0.8, float(get_vdw_radius(s))) for s in vol_data.symbols], dtype=np.float64
        )
    except Exception:
        radii = np.full(len(coords), 1.7, dtype=np.float64)

    eff_radii = radii * max(0.4, float(vdw_scale))
    pad = float(np.max(eff_radii)) + 1.5
    p_min = np.min(coords, axis=0) - pad
    p_max = np.max(coords, axis=0) + pad
    n = max(24, int(grid_n))
    xs = np.linspace(p_min[0], p_max[0], n, dtype=np.float64)
    ys = np.linspace(p_min[1], p_max[1], n, dtype=np.float64)
    zs = np.linspace(p_min[2], p_max[2], n, dtype=np.float64)
    dx, dy, dz = (
        (p_max[0] - p_min[0]) / (n - 1),
        (p_max[1] - p_min[1]) / (n - 1),
        (p_max[2] - p_min[2]) / (n - 1),
    )
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    field = np.zeros((n, n, n), dtype=np.float64)
    for (ax, ay, az), rad in zip(coords, eff_radii):
        r2 = (X - ax) ** 2 + (Y - ay) ** 2 + (Z - az) ** 2
        field += np.exp(-r2 / (rad * rad))

    env_vol = VolumetricData(
        title="vdW Envelope",
        comment="metaball",
        symbols=list(vol_data.symbols),
        atom_coords=coords,
        origin=p_min,
        voxels_x=n,
        voxels_y=n,
        voxels_z=n,
        step_x=np.array([dx, 0.0, 0.0]),
        step_y=np.array([0.0, dy, 0.0]),
        step_z=np.array([0.0, 0.0, dz]),
        grid_data=field,
        is_orbital=False,
    )
    mesh = extract_isosurface(env_vol, isovalue=math.exp(-1.0), color=(0.2, 0.7, 0.6))
    if mesh is None or len(mesh.vertices) == 0:
        return build_density_colormap_slice_mesh(
            vol_data, colormap_name=colormap_name, log_scale=log_scale
        )

    origin = np.asarray(vol_data.origin, dtype=np.float64)
    step_mat = np.column_stack(
        [
            np.asarray(vol_data.step_x, dtype=np.float64),
            np.asarray(vol_data.step_y, dtype=np.float64),
            np.asarray(vol_data.step_z, dtype=np.float64),
        ]
    )
    inv_step_mat = np.linalg.inv(step_mat)
    vox_coords = (
        (np.asarray(mesh.vertices, dtype=np.float64) - origin[None, :]) @ inv_step_mat.T
    ).T
    rho_verts = map_coordinates(
        np.asarray(vol_data.grid_data, dtype=np.float64),
        vox_coords,
        order=1,
        mode="constant",
        cval=0.0,
    )

    if log_scale:
        vals = np.log10(np.maximum(np.abs(rho_verts), 1e-6))
        cbar_title = "log10 Density (e/a0^3)"
    else:
        vals = rho_verts
        cbar_title = "Density rho (e/a0^3)"

    vmin = float(np.percentile(vals, 2))
    vmax = max(vmin + 1e-6, float(np.percentile(vals, 98)))
    norm_val = np.clip((vals - vmin) / (vmax - vmin), 0.0, 1.0)
    try:
        import matplotlib as mpl

        cmap = mpl.colormaps.get(colormap_name, mpl.colormaps["viridis"])
        rgb = cmap(norm_val)[:, :3].astype(np.float32)
    except Exception:
        rgb = np.column_stack(
            [norm_val, 0.5 * (1.0 - np.abs(2.0 * norm_val - 1.0)), 1.0 - norm_val]
        ).astype(np.float32)

    mesh.vertex_colors = rgb
    mesh.surface_values = vals.astype(np.float32)
    mesh.esp_range = (vmin, vmax)
    mesh.colormap_name = colormap_name
    mesh.colorbar_title = cbar_title
    return mesh
