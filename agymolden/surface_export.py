"""Utilities for slicing 3D scalar grids and exporting triangle meshes to ASCII STL."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def slice_grid_plane(grid_3d: np.ndarray, axis: int, index: int) -> np.ndarray:
    """Return a 2D numpy slice from a 3D grid along the specified axis and index.

    Args:
        grid_3d: 3D array-like scalar grid.
        axis: Slice axis, must be 0, 1, or 2.
        index: Non-negative slice index within ``grid_3d.shape[axis]``.

    Returns:
        A 2D ``np.ndarray`` slice.
    """
    grid = np.asarray(grid_3d)
    if grid.ndim != 3:
        raise ValueError(f"Expected a 3D grid, got {grid.ndim}D array.")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or axis not in (0, 1, 2):
        raise ValueError(f"Axis must be 0, 1, or 2, got {axis!r}.")
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(f"Index must be an integer, got {index!r}.")

    axis_int = int(axis)
    index_int = int(index)
    dim_size = grid.shape[axis_int]
    if index_int < 0 or index_int >= dim_size:
        raise IndexError(
            f"Slice index {index_int} out of bounds for axis {axis_int} with size {dim_size}."
        )

    return np.take(grid, index_int, axis=axis_int)


def export_mesh_stl(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_path: str | Path,
    solid_name: str = "agymolden_surface",
) -> Path:
    """Write a triangle mesh to an ASCII STL file.

    Args:
        vertices: ``(N, 3)`` array-like of vertex coordinates.
        faces: ``(M, 3)`` array-like of integer vertex indices.
        output_path: Destination ``.stl`` file path.
        solid_name: Name written in the STL ``solid``/``endsolid`` header.

    Returns:
        The resolved ``Path`` to the written STL file.
    """
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(faces)

    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Expected vertices with shape (N, 3), got {verts.shape}.")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"Expected faces with shape (M, 3), got {tris.shape}.")
    if not np.issubdtype(tris.dtype, np.integer):
        raise ValueError(f"Expected integer face indices, got dtype {tris.dtype}.")

    if tris.size > 0:
        min_idx = int(tris.min())
        max_idx = int(tris.max())
        if min_idx < 0 or max_idx >= verts.shape[0]:
            raise IndexError(
                f"Face index out of bounds: min={min_idx}, max={max_idx}, "
                f"num_vertices={verts.shape[0]}."
            )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [f"solid {solid_name}"]
    for i0, i1, i2 in tris:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        normal = np.cross(v1 - v0, v2 - v0)
        norm = float(np.linalg.norm(normal))
        if norm > 0.0:
            normal = normal / norm
        else:
            normal = np.zeros(3, dtype=float)

        lines.append(
            f"  facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}"
        )
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.6e} {v0[1]:.6e} {v0[2]:.6e}")
        lines.append(f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}")
        lines.append(f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
