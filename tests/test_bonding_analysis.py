"""Unit tests for agymolden.bonding_analysis."""

import numpy as np
import pytest

from agymolden.bonding_analysis import (
    compute_mayer_bond_orders,
    evaluate_gaussian_grid,
)


def test_evaluate_gaussian_grid_s_and_p_orbitals() -> None:
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    centers = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    exponents = np.array([0.5, 0.5])
    coefficients = np.array([1.0, 2.0])
    angular_momenta = np.array([[0, 0, 0], [1, 0, 0]])

    ao = evaluate_gaussian_grid(
        coords, centers, exponents, coefficients, angular_momenta
    )
    assert ao.shape == (3, 2)
    # s-orbital at origin = 1.0, at +-1 = exp(-0.5)
    assert np.isclose(ao[0, 0], 1.0)
    assert np.isclose(ao[1, 0], np.exp(-0.5))
    assert np.isclose(ao[2, 0], np.exp(-0.5))
    # p_x orbital: node at x=0, antisymmetric at x=+-1
    assert np.isclose(ao[0, 1], 0.0)
    assert np.isclose(ao[1, 1], 2.0 * np.exp(-0.5))
    assert np.isclose(ao[2, 1], -2.0 * np.exp(-0.5))


def test_evaluate_gaussian_grid_3d_shape_and_mo_coeffs() -> None:
    grid = np.zeros((2, 3, 4, 3), dtype=np.float64)
    grid[..., 0] = 1.0
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    exponents = np.array([1.0, 0.5])
    coefficients = np.array([1.0, 1.0])
    angular_momenta = np.array([[0, 0, 0], [0, 0, 0]])

    mo_1d = evaluate_gaussian_grid(
        grid,
        centers,
        exponents,
        coefficients,
        angular_momenta,
        mo_coeffs=np.array([0.5, 0.5]),
    )
    assert mo_1d.shape == (2, 3, 4)
    expected = 0.5 * np.exp(-1.0) + 0.5 * 1.0
    assert np.allclose(mo_1d, expected)

    mo_2d = evaluate_gaussian_grid(
        grid,
        centers,
        exponents,
        coefficients,
        angular_momenta,
        mo_coeffs=np.array([[1.0, 0.0], [0.0, 1.0]]),
    )
    assert mo_2d.shape == (2, 3, 4, 2)
    assert np.allclose(mo_2d[..., 0], np.exp(-1.0))
    assert np.allclose(mo_2d[..., 1], 1.0)


def test_evaluate_gaussian_grid_safeguards() -> None:
    centers = np.zeros((1, 3))
    exponents = np.array([1.0])
    coefficients = np.array([1.0])
    angular_momenta = np.zeros((1, 3), dtype=int)

    with pytest.raises(ValueError, match="coords must have shape"):
        evaluate_gaussian_grid(
            np.zeros((2, 2)), centers, exponents, coefficients, angular_momenta
        )

    with pytest.raises(ValueError, match="non-negative"):
        evaluate_gaussian_grid(
            np.zeros((2, 3)),
            centers,
            np.array([-0.1]),
            coefficients,
            angular_momenta,
        )

    empty_out = evaluate_gaussian_grid(
        np.zeros((0, 3)), centers, exponents, coefficients, angular_momenta
    )
    assert empty_out.shape == (0, 1)


def test_compute_mayer_bond_orders_covalent_and_nonorthogonal() -> None:
    # Minimal-basis H2-like orthogonal bond: P = [[1, 1], [1, 1]], S = I
    p_mat = np.array([[1.0, 1.0], [1.0, 1.0]])
    s_mat = np.eye(2)
    bo = compute_mayer_bond_orders(p_mat, s_mat, [(0, 1), (1, 2)])
    assert bo.shape == (2, 2)
    assert np.isclose(bo[0, 0], 0.0)
    assert np.isclose(bo[1, 1], 0.0)
    assert np.isclose(bo[0, 1], 1.0)
    assert np.isclose(bo[1, 0], 1.0)

    # Non-orthogonal overlap: S_01 = 0.5, P = 1/(1+0.5) * [[1, 1], [1, 1]]
    s_nonorth = np.array([[1.0, 0.5], [0.5, 1.0]])
    p_nonorth = (1.0 / 1.5) * np.ones((2, 2))
    bo_nonorth = compute_mayer_bond_orders(p_nonorth, s_nonorth, [(0, 1), (1, 2)])
    assert np.isclose(bo_nonorth[0, 1], 1.0)
    assert np.isclose(bo_nonorth[1, 0], 1.0)


def test_compute_mayer_bond_orders_empty_range_and_safeguards() -> None:
    p_mat = np.eye(3)
    s_mat = np.eye(3)
    bo = compute_mayer_bond_orders(p_mat, s_mat, [(0, 2), (2, 2), (2, 3)])
    assert bo.shape == (3, 3)
    assert np.allclose(bo, 0.0)

    assert compute_mayer_bond_orders(p_mat, s_mat, []).shape == (0, 0)

    with pytest.raises(ValueError, match="square 2D array"):
        compute_mayer_bond_orders(np.zeros((2, 3)), np.zeros((2, 3)), [(0, 2)])

    with pytest.raises(ValueError, match="does not match"):
        compute_mayer_bond_orders(np.eye(2), np.eye(3), [(0, 2)])

    bad_p = np.eye(2)
    bad_p[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        compute_mayer_bond_orders(bad_p, np.eye(2), [(0, 2)])

    with pytest.raises(ValueError, match="Invalid basis range"):
        compute_mayer_bond_orders(np.eye(2), np.eye(2), [(0, 3)])
