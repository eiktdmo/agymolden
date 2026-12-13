"""Unit tests for agymolden.surface_export."""

import numpy as np
import pytest

from agymolden.surface_export import export_mesh_stl, slice_grid_plane


def test_slice_grid_plane_axes():
    grid = np.arange(24).reshape((2, 3, 4))

    s0 = slice_grid_plane(grid, axis=0, index=1)
    assert s0.shape == (3, 4)
    np.testing.assert_array_equal(s0, grid[1, :, :])

    s1 = slice_grid_plane(grid, axis=1, index=2)
    assert s1.shape == (2, 4)
    np.testing.assert_array_equal(s1, grid[:, 2, :])

    s2 = slice_grid_plane(grid, axis=2, index=3)
    assert s2.shape == (2, 3)
    np.testing.assert_array_equal(s2, grid[:, :, 3])


def test_slice_grid_plane_safeguards():
    grid = np.zeros((2, 3, 4))

    with pytest.raises(ValueError, match="3D grid"):
        slice_grid_plane(np.zeros((2, 3)), axis=0, index=0)

    with pytest.raises(ValueError, match="Axis must be 0, 1, or 2"):
        slice_grid_plane(grid, axis=3, index=0)

    with pytest.raises(ValueError, match="Axis must be 0, 1, or 2"):
        slice_grid_plane(grid, axis=True, index=0)

    with pytest.raises(IndexError, match="out of bounds"):
        slice_grid_plane(grid, axis=0, index=-1)

    with pytest.raises(IndexError, match="out of bounds"):
        slice_grid_plane(grid, axis=1, index=3)


def test_export_mesh_stl_writes_ascii(tmp_path):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2]], dtype=int)
    out_file = tmp_path / "tri.stl"

    written = export_mesh_stl(vertices, faces, out_file)
    assert written == out_file
    text = out_file.read_text(encoding="utf-8")
    assert text.startswith("solid agymolden_surface\n")
    assert "facet normal 0.000000e+00 0.000000e+00 1.000000e+00" in text
    assert "vertex 1.000000e+00 0.000000e+00 0.000000e+00" in text
    assert text.strip().endswith("endsolid agymolden_surface")


def test_export_mesh_stl_safeguards(tmp_path):
    out_file = tmp_path / "bad.stl"
    valid_verts = np.zeros((3, 3))
    valid_faces = np.array([[0, 1, 2]], dtype=int)

    with pytest.raises(ValueError, match="vertices with shape"):
        export_mesh_stl(np.zeros((3, 2)), valid_faces, out_file)

    with pytest.raises(ValueError, match="faces with shape"):
        export_mesh_stl(valid_verts, np.zeros((1, 4), dtype=int), out_file)

    with pytest.raises(IndexError, match="out of bounds"):
        export_mesh_stl(valid_verts, np.array([[0, 1, 3]], dtype=int), out_file)

    with pytest.raises(IndexError, match="out of bounds"):
        export_mesh_stl(valid_verts, np.array([[-1, 1, 2]], dtype=int), out_file)
