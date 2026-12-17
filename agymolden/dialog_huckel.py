"""
Interactive Hückel Molecular Orbital (HMO) Theory Teaching Studio.

Pure-NumPy solver & interactive visualizer for conjugated pi-systems with
heteroatoms (alpha_X = alpha + h_X * beta, beta_CX = k_CX * beta):
- Presets: Ethylene, Allyl, Butadiene, Benzene, Naphthalene, Pyridine, Pyrrole, Furan, Acrolein, Formaldehyde
- Editable heteroatom h_X and bond k_ij parameters (Streitwieser defaults)
- Exact eigenvalues E_i = alpha + x_i * beta, electron filling, HOMO-LUMO gap, E_pi, and Delocalization Energy (DE)
- Interactive 2D LCAO pi-orbital lobe diagram (+ / - phases scaled by |c_{i,mu}|)
- Pi-electron densities (q_mu), pi-bond orders (p_mu_nu), free valence (F_mu), and secular matrix H
- Non-modal window with F8 Wacom annotation support.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

# Preset conjugated pi-systems:
#   name -> (atoms: [(label, elem, h_X, n_pi_e, x, y)], bonds: [(i, j, k_ij)], n_double_bonds_ref)
HUCKEL_PRESETS: Dict[
    str, Tuple[List[Tuple[str, str, float, int, float, float]], List[Tuple[int, int, float]], int]
] = {
    "Ethylene (C2H4)": (
        [("C1", "C", 0.0, 1, -0.7, 0.0), ("C2", "C", 0.0, 1, 0.7, 0.0)],
        [(0, 1, 1.0)],
        1,
    ),
    "Allyl (C3H5)": (
        [
            ("C1", "C", 0.0, 1, -1.2, 0.35),
            ("C2", "C", 0.0, 1, 0.0, -0.35),
            ("C3", "C", 0.0, 1, 1.2, 0.35),
        ],
        [(0, 1, 1.0), (1, 2, 1.0)],
        1,
    ),
    "1,3-Butadiene (C4H6)": (
        [
            ("C1", "C", 0.0, 1, -1.8, 0.4),
            ("C2", "C", 0.0, 1, -0.6, -0.4),
            ("C3", "C", 0.0, 1, 0.6, 0.4),
            ("C4", "C", 0.0, 1, 1.8, -0.4),
        ],
        [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)],
        2,
    ),
    "Benzene (C6H6)": (
        [
            (
                f"C{i + 1}",
                "C",
                0.0,
                1,
                1.2 * math.cos(math.pi / 2 + i * math.pi / 3),
                -1.2 * math.sin(math.pi / 2 + i * math.pi / 3),
            )
            for i in range(6)
        ],
        [(i, (i + 1) % 6, 1.0) for i in range(6)],
        3,
    ),
    "Pyridine (C5H5N)": (
        [
            ("N1", "N", 0.5, 1, 0.0, -1.2),
            ("C2", "C", 0.0, 1, 1.04, -0.6),
            ("C3", "C", 0.0, 1, 1.04, 0.6),
            ("C4", "C", 0.0, 1, 0.0, 1.2),
            ("C5", "C", 0.0, 1, -1.04, 0.6),
            ("C6", "C", 0.0, 1, -1.04, -0.6),
        ],
        [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 0, 0.8)],
        3,
    ),
    "Pyrrole (C4H5N)": (
        [
            ("N1 (2e)", "N", 1.5, 2, 0.0, 1.15),
            ("C2", "C", 0.0, 1, 1.09, 0.35),
            ("C3", "C", 0.0, 1, 0.68, -0.93),
            ("C4", "C", 0.0, 1, -0.68, -0.93),
            ("C5", "C", 0.0, 1, -1.09, 0.35),
        ],
        [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 0.8)],
        2,
    ),
    "Furan (C4H4O)": (
        [
            ("O1 (2e)", "O", 2.0, 2, 0.0, 1.15),
            ("C2", "C", 0.0, 1, 1.09, 0.35),
            ("C3", "C", 0.0, 1, 0.68, -0.93),
            ("C4", "C", 0.0, 1, -0.68, -0.93),
            ("C5", "C", 0.0, 1, -1.09, 0.35),
        ],
        [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 0.8)],
        2,
    ),
    "Formaldehyde (H2CO)": (
        [("C1", "C", 0.0, 1, -0.65, 0.0), ("O2", "O", 1.0, 1, 0.65, 0.0)],
        [(0, 1, 1.0)],
        1,
    ),
    "Acrolein (C3H4O)": (
        [
            ("C1", "C", 0.0, 1, -1.8, 0.35),
            ("C2", "C", 0.0, 1, -0.6, -0.35),
            ("C3", "C", 0.0, 1, 0.6, 0.35),
            ("O4", "O", 1.0, 1, 1.8, -0.35),
        ],
        [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)],
        2,
    ),
}


def solve_huckel(
    h_params: List[float],
    bonds: List[Tuple[int, int, float]],
    n_electrons: int,
) -> Dict[str, object]:
    """Solve the Hückel secular equations H c = E c in units of (E - alpha) / beta."""
    n = len(h_params)
    H = np.zeros((n, n), dtype=float)
    for i, h in enumerate(h_params):
        H[i, i] = float(h)
    for i, j, k in bonds:
        if 0 <= i < n and 0 <= j < n and i != j:
            H[i, j] = float(k)
            H[j, i] = float(k)

    # Note: beta < 0, so largest x_i = (E_i - alpha)/beta corresponds to lowest energy!
    evals_desc, evecs = np.linalg.eigh(H)
    order = np.argsort(evals_desc)[::-1]
    x_vals = evals_desc[order]  # bonding (x > 0) first, antibonding (x < 0) last
    coeffs = evecs[:, order]  # coeffs[mu, mo_idx]

    # Aufbau electron filling (2 electrons per MO)
    occs = []
    rem = int(n_electrons)
    for _ in range(n):
        occ = min(2, max(0, rem))
        occs.append(occ)
        rem -= occ

    e_pi_beta = float(sum(occ * x for occ, x in zip(occs, x_vals)))

    homo_idx = max((m for m, occ in enumerate(occs) if occ > 0), default=None)
    lumo_idx = (homo_idx + 1) if (homo_idx is not None and homo_idx + 1 < n) else None
    gap_beta = (
        float(x_vals[homo_idx] - x_vals[lumo_idx])
        if (homo_idx is not None and lumo_idx is not None)
        else 0.0
    )

    # Pi-electron density q_mu and pi-bond order p_mu_nu
    q = np.zeros(n, dtype=float)
    for mu in range(n):
        q[mu] = sum(occs[m] * (coeffs[mu, m] ** 2) for m in range(n))

    bond_orders: Dict[Tuple[int, int], float] = {}
    free_valence = np.zeros(n, dtype=float)
    sqrt3 = math.sqrt(3.0)
    for i, j, _k in bonds:
        p_ij = sum(occs[m] * coeffs[i, m] * coeffs[j, m] for m in range(n))
        bond_orders[(i, j)] = float(p_ij)
        free_valence[i] += p_ij
        free_valence[j] += p_ij
    for mu in range(n):
        free_valence[mu] = max(0.0, sqrt3 - free_valence[mu])

    return {
        "H": H,
        "x": x_vals,
        "coeffs": coeffs,
        "occs": occs,
        "e_pi_beta": e_pi_beta,
        "homo_idx": homo_idx,
        "lumo_idx": lumo_idx,
        "gap_beta": gap_beta,
        "q": q,
        "bond_orders": bond_orders,
        "free_valence": free_valence,
    }


# Standard Streitwieser heteroatom presets:
#   display_name -> (element, h_X, n_pi_e, default_k_CX)
HETEROATOM_PRESETS: List[Tuple[str, str, float, int, float]] = [
    ("C (sp², 1e)", "C", 0.0, 1, 1.0),
    ("N (pyridine, 1e)", "N", 0.5, 1, 0.8),
    ("N (pyrrole, 2e)", "N", 1.5, 2, 0.8),
    ("O (carbonyl, 1e)", "O", 1.0, 1, 1.0),
    ("O (furan/ether, 2e)", "O", 2.0, 2, 0.8),
    ("S (thiophene, 2e)", "S", 1.0, 2, 0.7),
    ("B (empty p, 0e)", "B", -0.5, 0, 0.7),
    ("F (2e)", "F", 3.0, 2, 0.7),
    ("Cl (2e)", "Cl", 2.0, 2, 0.4),
]


def format_huckel_report(
    system_name: str,
    atoms: List[Tuple[str, str, float, int, float, float]],
    bonds: List[Tuple[int, int, float]],
    n_electrons: int,
    n_double_ref: int,
    res: Dict[str, object],
) -> str:
    """Build a complete, readable plain-text report of all Hückel MO quantities."""
    x_vals = res["x"]
    coeffs = res["coeffs"]
    occs = res["occs"]
    q = res["q"]
    free_val = res["free_valence"]
    bond_orders = res["bond_orders"]
    H = res["H"]
    homo_idx = res["homo_idx"]
    lumo_idx = res["lumo_idx"]
    n_alpha_ref = sum(a[2] * a[3] for a in atoms)
    de_beta = float(res["e_pi_beta"]) - (2.0 * n_double_ref + n_alpha_ref)

    lines: List[str] = []
    lines.append("=" * 72)
    lines.append(f"  HÜCKEL MOLECULAR ORBITAL (HMO) REPORT — {system_name}")
    lines.append("=" * 72)
    lines.append(f"  Conjugated Centers (N) : {len(atoms)}")
    lines.append(f"  Total π-Electrons      : {n_electrons}")
    lines.append(f"  Total π-Energy (E_π)   : {n_electrons}α + {res['e_pi_beta']:.4f}β")
    lines.append(f"  Delocalization Energy  : {de_beta:.4f}β  (ref: {n_double_ref} localized C=C)")
    if homo_idx is not None:
        s_h = "+" if x_vals[homo_idx] >= 0 else "-"
        lines.append(f"  HOMO (ψ{homo_idx + 1})             : α {s_h} {abs(x_vals[homo_idx]):.4f}β")
    if lumo_idx is not None:
        s_l = "+" if x_vals[lumo_idx] >= 0 else "-"
        lines.append(f"  LUMO (ψ{lumo_idx + 1})             : α {s_l} {abs(x_vals[lumo_idx]):.4f}β")
    lines.append(f"  HOMO–LUMO Gap (ΔE)     : {res['gap_beta']:.4f}|β|")
    lines.append("")

    lines.append("1. MOLECULAR ORBITAL ENERGIES & OCCUPANCIES")
    lines.append("-" * 72)
    lines.append(f"  {'MO':<6} {'x = (E-α)/β':>12} {'Energy':>18} {'Occ':>6}  {'Character':<20}")
    lines.append("-" * 72)
    for m, (xv, occ) in enumerate(zip(x_vals, occs)):
        sign = "+" if xv >= 0 else "-"
        kind = "Bonding" if xv > 1e-4 else ("Non-bonding" if abs(xv) <= 1e-4 else "Antibonding")
        tag = ""
        if m == homo_idx:
            tag = " [HOMO]"
        elif m == lumo_idx:
            tag = " [LUMO]"
        occ_str = "2 (↑↓)" if occ == 2 else ("1 (↑)" if occ == 1 else "0")
        lines.append(
            f"  ψ{m + 1:<5} {xv:>+12.4f}   α {sign} {abs(xv):>7.4f}β   {occ_str:>6}  {kind + tag:<20}"
        )
    lines.append("")

    lines.append("2. ATOMIC π-DENSITIES, NET π-CHARGES & FREE VALENCES")
    lines.append("-" * 72)
    lines.append(
        f"  {'Atom':<10} {'h_X':>7} {'n_μ':>5} {'q_μ (π-dens)':>14} {'Q_μ (n-q)':>12} {'Free Val F_μ':>14}"
    )
    lines.append("-" * 72)
    for mu, (lbl, _el, h_val, ne, _x, _y) in enumerate(atoms):
        q_mu = float(q[mu])
        net_q = float(ne) - q_mu
        fv = float(free_val[mu])
        lines.append(
            f"  {lbl:<10} {h_val:>+7.2f} {ne:>5d} {q_mu:>14.4f} {net_q:>+12.4f} {fv:>14.4f}"
        )
    lines.append("")

    lines.append("3. π-BOND ORDERS & TOTAL BOND ORDERS")
    lines.append("-" * 72)
    lines.append(f"  {'Bond':<18} {'k_ij':>8} {'p_ij (π-BO)':>14} {'Total (1+p_ij)':>16}")
    lines.append("-" * 72)
    for i, j, k_ij in bonds:
        p_ij = float(bond_orders.get((i, j), 0.0))
        b_lbl = f"{atoms[i][0]} — {atoms[j][0]}"
        lines.append(f"  {b_lbl:<18} {k_ij:>8.2f} {p_ij:>14.4f} {1.0 + p_ij:>16.4f}")
    lines.append("")

    lines.append("4. LCAO EIGENVECTOR MATRIX (c_{μ,i}, columns = ψ1..ψN)")
    lines.append("-" * 72)
    hdr = f"  {'Atom':<10}" + "".join(f"{'ψ' + str(m + 1):>9}" for m in range(len(atoms)))
    lines.append(hdr)
    for mu, (lbl, *_rest) in enumerate(atoms):
        row_s = f"  {lbl:<10}" + "".join(f"{coeffs[mu, m]:>+9.4f}" for m in range(len(atoms)))
        lines.append(row_s)
    lines.append("")

    lines.append("5. SECULAR MATRIX H (in units of β relative to α)")
    lines.append("-" * 72)
    for mu, (lbl, *_rest) in enumerate(atoms):
        row_s = f"  {lbl:<10}" + "".join(f"{H[mu, nu]:>+7.2f}" for nu in range(len(atoms)))
        lines.append(row_s)
    lines.append("=" * 72)
    return "\n".join(lines)


def _compute_plane_frame(
    coords_3d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (centroid, u_axis, v_axis, normal) for a set of 3D atomic coordinates via SVD."""
    pts = np.asarray(coords_3d, dtype=np.float64)
    center = np.mean(pts, axis=0)
    centered = pts - center
    if len(pts) < 3:
        # Linear / 2-atom molecule: pick any perpendicular normal
        v = centered[-1] - centered[0] if len(pts) == 2 else np.array([1.0, 0.0, 0.0])
        nv = float(np.linalg.norm(v))
        u = v / nv if nv > 1e-6 else np.array([1.0, 0.0, 0.0])
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v_ax = np.cross(ref, u)
        v_ax /= max(1e-9, float(np.linalg.norm(v_ax)))
        n_ax = np.cross(u, v_ax)
        n_ax /= max(1e-9, float(np.linalg.norm(n_ax)))
        return center, u, v_ax, n_ax
    _U, _S, Vt = np.linalg.svd(centered, full_matrices=False)
    u = Vt[0]
    v_ax = Vt[1]
    n_ax = np.cross(u, v_ax)
    n_ax /= max(1e-9, float(np.linalg.norm(n_ax)))
    return center, u, v_ax, n_ax


def build_huckel_3d_mo_grid(
    atoms: List[Tuple[str, str, float, int, float, float]],
    coeffs_col: np.ndarray,
    mo_label: str = "Hückel π-MO",
    grid_pts: int = 38,
    zeta: float = 1.625,
    coords_3d: Optional[np.ndarray] = None,
):
    """Evaluate a 3D Slater 2p_pi molecular orbital perpendicular to the true molecular plane."""
    from .volumetric import VolumetricData

    if coords_3d is not None and len(coords_3d) == len(atoms):
        coords_ang = np.asarray(coords_3d, dtype=np.float64)
    else:
        coords_ang = np.array([[float(a[4]), float(a[5]), 0.0] for a in atoms], dtype=np.float64)
    symbols = [str(a[1]) for a in atoms]
    _center, _u, _v, normal = _compute_plane_frame(coords_ang)

    pad = 2.6
    xmin, ymin, zmin = (float(np.min(coords_ang[:, d])) - pad for d in range(3))
    xmax, ymax, zmax = (float(np.max(coords_ang[:, d])) + pad for d in range(3))

    nx = ny = nz = int(grid_pts)
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    zs = np.linspace(zmin, zmax, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    bohr_per_ang = 1.8897259886
    psi = np.zeros_like(X, dtype=np.float64)
    for mu, c_val in enumerate(coeffs_col):
        c = float(c_val)
        if abs(c) < 1e-5:
            continue
        dx = (X - coords_ang[mu, 0]) * bohr_per_ang
        dy = (Y - coords_ang[mu, 1]) * bohr_per_ang
        dz = (Z - coords_ang[mu, 2]) * bohr_per_ang
        r = np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
        # Signed distance perpendicular to the true molecular plane
        d_perp = dx * normal[0] + dy * normal[1] + dz * normal[2]
        psi += c * d_perp * np.exp(-zeta * r)

    # Normalize peak amplitude to ~0.25 so standard isovalue 0.04 looks crisp
    peak = float(np.max(np.abs(psi)))
    if peak > 1e-9:
        psi = psi * (0.25 / peak)

    dx_step = (xmax - xmin) / max(1, nx - 1)
    dy_step = (ymax - ymin) / max(1, ny - 1)
    dz_step = (zmax - zmin) / max(1, nz - 1)

    return VolumetricData(
        title=mo_label,
        comment="3D Hückel 2p_pi MO generated by AgyMol",
        symbols=symbols,
        atom_coords=coords_ang,
        origin=np.array([xmin, ymin, zmin], dtype=np.float64),
        voxels_x=nx,
        voxels_y=ny,
        voxels_z=nz,
        step_x=np.array([dx_step, 0.0, 0.0], dtype=np.float64),
        step_y=np.array([0.0, dy_step, 0.0], dtype=np.float64),
        step_z=np.array([0.0, 0.0, dz_step], dtype=np.float64),
        grid_data=psi.astype(np.float32),
        is_orbital=True,
        orbital_index=None,
    )


class HuckelOrbitalCanvas(QtWidgets.QWidget):
    """2D LCAO pi-orbital lobe & pi-bond-order visualizer with clean non-overlapping outward labels."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        initial_symbols: Optional[List[str]] = None,
        initial_coords: Optional[np.ndarray] = None,
    ):
        super().__init__(parent)
        self._initial_symbols = initial_symbols
        self._initial_coords = initial_coords
        self.setMinimumSize(340, 280)
        self._atoms: List[Tuple[str, str, float, int, float, float]] = []
        self._bonds: List[Tuple[int, int, float]] = []
        self._coeffs: Optional[np.ndarray] = None
        self._q: Optional[np.ndarray] = None
        self._bond_orders: Dict[Tuple[int, int], float] = {}
        self._mo_idx: int = 0
        self._x_val: float = 0.0
        self._label_mode: str = "coeff"  # "coeff" | "density" | "none"
        self._show_bond_orders: bool = True

    def set_display_options(self, label_mode: str = "coeff", show_bond_orders: bool = True):
        self._label_mode = label_mode
        self._show_bond_orders = bool(show_bond_orders)
        self.update()

    def set_state(self, atoms, bonds, result: Dict[str, object], mo_idx: int):
        self._atoms = atoms
        self._bonds = bonds
        self._coeffs = result["coeffs"]
        self._q = result["q"]
        self._bond_orders = result["bond_orders"]
        self._mo_idx = max(0, min(len(atoms) - 1, mo_idx))
        self._x_val = float(result["x"][self._mo_idx]) if len(atoms) else 0.0
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, QtGui.QColor("#0f172a"))

        if not self._atoms or self._coeffs is None:
            painter.setPen(QtGui.QColor("#94a3b8"))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, "Select a Hückel system")
            return

        xs = [a[4] for a in self._atoms]
        ys = [a[5] for a in self._atoms]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(1.6, max(max(xs) - min(xs), max(ys) - min(ys)))
        margin = 180
        scale = max(22.0, min(rect.width() - margin, rect.height() - margin) / span)
        center_px = QtCore.QPointF(rect.center().x(), rect.center().y() + 14)

        def _pt(x: float, y: float) -> QtCore.QPointF:
            return QtCore.QPointF(
                center_px.x() + (x - cx) * scale,
                center_px.y() + (y - cy) * scale,
            )

        pts_px = [_pt(a[4], a[5]) for a in self._atoms]
        adj: List[List[int]] = [[] for _ in self._atoms]
        for i, j, _k in self._bonds:
            adj[i].append(j)
            adj[j].append(i)

        # 1. Draw bonds (+ optional pi-bond orders sized cleanly via QFontMetrics)
        bo_font = QtGui.QFont("Monospace", 10, QtGui.QFont.Weight.Bold)
        bo_fm = QtGui.QFontMetricsF(bo_font)
        for i, j, _k in self._bonds:
            p1, p2 = pts_px[i], pts_px[j]
            painter.setPen(QtGui.QPen(QtGui.QColor("#64748b"), 2.6))
            painter.drawLine(p1, p2)
            if self._show_bond_orders:
                p_bo = self._bond_orders.get((i, j), 0.0)
                txt = f"{p_bo:.2f}"
                tw = bo_fm.horizontalAdvance(txt) + 10
                th = bo_fm.height() + 4
                mid = QtCore.QPointF(0.5 * (p1.x() + p2.x()), 0.5 * (p1.y() + p2.y()))
                bo_rect = QtCore.QRectF(mid.x() - tw / 2, mid.y() - th / 2, tw, th)
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(QtGui.QColor(15, 23, 42, 230))
                painter.drawRoundedRect(bo_rect, 4, 4)
                painter.setFont(bo_font)
                painter.setPen(QtGui.QColor("#e2e8f0"))
                painter.drawText(bo_rect, QtCore.Qt.AlignmentFlag.AlignCenter, txt)

        # 2. Draw LCAO pi-orbital lobes (+ = blue, - = red) + clean centered atom node + outward quantity label
        max_r = max(18.0, min(36.0, scale * 0.30))
        sym_font = QtGui.QFont("Sans", 11, QtGui.QFont.Weight.Bold)
        val_font = QtGui.QFont("Monospace", 11, QtGui.QFont.Weight.Bold)
        val_fm = QtGui.QFontMetricsF(val_font)

        for mu, (label, _el, _h, _ne, _x, _y) in enumerate(self._atoms):
            p = pts_px[mu]
            c_val = float(self._coeffs[mu, self._mo_idx])
            r = max(7.0, abs(c_val) * max_r)
            col = QtGui.QColor(59, 130, 246, 175) if c_val >= 0 else QtGui.QColor(239, 68, 68, 175)
            border = QtGui.QColor("#93c5fd") if c_val >= 0 else QtGui.QColor("#fca5a5")
            painter.setPen(QtGui.QPen(border, 2.2))
            painter.setBrush(col)
            painter.drawEllipse(p, r, r)

            # Small crisp atom circle at the center (never hides the lobe)
            short_lbl = label.split()[0]
            painter.setPen(QtGui.QPen(QtGui.QColor("#cbd5e1"), 1.2))
            painter.setBrush(QtGui.QColor(15, 23, 42, 220))
            painter.drawEllipse(p, 13.0, 13.0)
            painter.setFont(sym_font)
            painter.setPen(QtGui.QColor("#f8fafc"))
            painter.drawText(
                QtCore.QRectF(p.x() - 18, p.y() - 12, 36, 24),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                short_lbl,
            )

            # Outward quantity label pushed away from all bonded neighbors (never on top of atoms/bonds)
            if self._label_mode != "none":
                q_val = float(self._q[mu]) if self._q is not None else 1.0
                val_txt = f"c={c_val:+.2f}" if self._label_mode == "coeff" else f"q={q_val:.2f}"
                bx, by = 0.0, 0.0
                for nb in adj[mu]:
                    dx = pts_px[nb].x() - p.x()
                    dy = pts_px[nb].y() - p.y()
                    dl = math.hypot(dx, dy)
                    if dl > 1e-3:
                        bx += dx / dl
                        by += dy / dl
                ux, uy = -bx, -by
                ulen = math.hypot(ux, uy)
                if ulen < 0.25:
                    # Collinear or isolated atom: push away from molecular center (or straight up)
                    vx, vy = p.x() - center_px.x(), p.y() - center_px.y()
                    vlen = math.hypot(vx, vy)
                    ux, uy = (vx / vlen, vy / vlen) if vlen > 1e-3 else (0.0, -1.0)
                else:
                    ux, uy = ux / ulen, uy / ulen

                tw = val_fm.horizontalAdvance(val_txt) + 12
                th = val_fm.height() + 6
                dist = max(r, 15.0) + 30.0
                # Ensure label box never overlaps any atom circle (push further outward if needed)
                lx = max(tw / 2 + 6, min(rect.width() - tw / 2 - 6, p.x() + ux * dist))
                ly = max(th / 2 + 34, min(rect.height() - th / 2 - 6, p.y() + uy * dist))
                for _attempt in range(4):
                    l_rect = QtCore.QRectF(lx - tw / 2, ly - th / 2, tw, th)
                    hit = any(l_rect.adjusted(-4, -4, 4, 4).contains(ap) for ap in pts_px)
                    if not hit:
                        break
                    dist += 18.0
                    lx = max(tw / 2 + 6, min(rect.width() - tw / 2 - 6, p.x() + ux * dist))
                    ly = max(th / 2 + 34, min(rect.height() - th / 2 - 6, p.y() + uy * dist))
                l_rect = QtCore.QRectF(lx - tw / 2, ly - th / 2, tw, th)
                painter.setPen(QtGui.QPen(QtGui.QColor("#475569"), 1.2))
                painter.setBrush(QtGui.QColor(15, 23, 42, 240))
                painter.drawRoundedRect(l_rect, 5, 5)
                painter.setFont(val_font)
                painter.setPen(
                    QtGui.QColor("#38bdf8")
                    if self._label_mode == "coeff"
                    else QtGui.QColor("#34d399")
                )
                painter.drawText(l_rect, QtCore.Qt.AlignmentFlag.AlignCenter, val_txt)

        # Header summary + legend
        painter.setPen(QtGui.QColor("#38bdf8"))
        painter.setFont(QtGui.QFont("Sans", 12, QtGui.QFont.Weight.Bold))
        sign = "+" if self._x_val >= 0 else "−"
        painter.drawText(
            QtCore.QRectF(12, 8, rect.width() - 24, 24),
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            f"MO ψ{self._mo_idx + 1}:  E = α {sign} {abs(self._x_val):.4f} β   (Blue: + · Red: −)",
        )


class HuckelTeachingDialog(QtWidgets.QDialog):
    """Non-modal Hückel MO Theory (HMO) Teaching Studio with Heteroatoms."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        initial_symbols: Optional[List[str]] = None,
        initial_coords: Optional[np.ndarray] = None,
    ):
        super().__init__(parent)
        self._initial_symbols = initial_symbols
        self._initial_coords = initial_coords
        self.setWindowTitle("Hückel Molecular Orbital (HMO) Teaching Studio")
        self.setModal(False)
        self.resize(1040, 680)

        self._atoms: List[Tuple[str, str, float, int, float, float]] = []
        self._bonds: List[Tuple[int, int, float]] = []
        self._coords_3d: Optional[np.ndarray] = None
        self._n_double_ref: int = 1
        self._last_result: Optional[Dict[str, object]] = None
        self._system_name: str = "Benzene (C6H6)"

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Top Bar: Preset + From Molecule + Electron count
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("<b>Conjugated System:</b>"))
        self.combo_preset = QtWidgets.QComboBox()
        for name in HUCKEL_PRESETS:
            self.combo_preset.addItem(name, name)
        self.combo_preset.currentTextChanged.connect(self._load_preset)
        top.addWidget(self.combo_preset)

        self.btn_load_mol = QtWidgets.QPushButton("📥 From 2D/3D Molecule")
        self.btn_load_mol.setToolTip(
            "Import the conjugated pi-system from the current molecule in agymol (2D Sketcher or 3D Viewport)"
        )
        self.btn_load_mol.clicked.connect(self.load_from_main_window)
        top.addWidget(self.btn_load_mol)

        top.addWidget(QtWidgets.QLabel("<b>π Electrons:</b>"))
        self.spin_nelec = QtWidgets.QSpinBox()
        self.spin_nelec.setRange(0, 40)
        self.spin_nelec.valueChanged.connect(self._solve_and_refresh)
        top.addWidget(self.spin_nelec)
        top.addStretch()

        lbl_tip = QtWidgets.QLabel("F8 Annotate · Esc Close")
        lbl_tip.setStyleSheet("color: #94a3b8; font-size: 11px;")
        top.addWidget(lbl_tip)
        layout.addLayout(top)

        # High-readability Summary Banner
        self.lbl_summary = QtWidgets.QLabel("")
        self.lbl_summary.setStyleSheet(
            "background-color: rgba(14, 116, 144, 35); border: 1px solid #0284c7; "
            "border-radius: 6px; padding: 6px 10px; font-size: 13px; font-weight: bold;"
        )
        self.lbl_summary.setWordWrap(True)
        layout.addWidget(self.lbl_summary)

        # Main Splitter: Left (MO Levels + Easy Heteroatom Table), Right (Tabs: 2D LCAO Diagram | Full Report)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)

        left_w = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)

        left_lay.addWidget(
            QtWidgets.QLabel(
                "<b>1. Hückel MO Levels</b> (Click a row to visualize its LCAO lobes):"
            )
        )
        self.table_mos = QtWidgets.QTableWidget()
        self.table_mos.setColumnCount(5)
        self.table_mos.setHorizontalHeaderLabels(["MO", "E = α + x·β", "Occ.", "Sym", "Character"])
        self.table_mos.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.table_mos.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.table_mos.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.table_mos.horizontalHeader().setSectionResizeMode(
            3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.table_mos.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table_mos.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table_mos.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_mos.verticalHeader().setVisible(False)
        self.table_mos.setAlternatingRowColors(True)
        self.table_mos.itemSelectionChanged.connect(self._on_mo_selected)
        left_lay.addWidget(self.table_mos, stretch=1)

        left_lay.addWidget(
            QtWidgets.QLabel(
                "<b>2. Atoms & Heteroatoms</b> (Pick a heteroatom preset or edit h_X directly):"
            )
        )
        self.table_atoms = QtWidgets.QTableWidget()
        self.table_atoms.setColumnCount(6)
        self.table_atoms.setHorizontalHeaderLabels(
            ["Atom", "Heteroatom Type", "h_X", "q_μ", "Q_μ (n−q)", "F_μ"]
        )
        ahdr = self.table_atoms.horizontalHeader()
        ahdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        ahdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        ahdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        ahdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        ahdr.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        ahdr.setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table_atoms.verticalHeader().setVisible(False)
        self.table_atoms.setAlternatingRowColors(True)
        self.table_atoms.itemChanged.connect(self._on_h_param_edited)
        left_lay.addWidget(self.table_atoms, stretch=1)

        splitter.addWidget(left_w)

        # Right side: Tabbed Diagram (with display controls + View in 3D) + Full Quantities Report
        self.right_tabs = QtWidgets.QTabWidget()
        diag_w = QtWidgets.QWidget()
        diag_lay = QtWidgets.QVBoxLayout(diag_w)
        diag_lay.setContentsMargins(4, 4, 4, 4)
        diag_lay.setSpacing(4)

        diag_bar = QtWidgets.QHBoxLayout()
        diag_bar.addWidget(QtWidgets.QLabel("Labels:"))
        self.combo_canvas_labels = QtWidgets.QComboBox()
        self.combo_canvas_labels.addItem("LCAO Coeff (c)", "coeff")
        self.combo_canvas_labels.addItem("π-Density (q)", "density")
        self.combo_canvas_labels.addItem("Clean Lobes Only", "none")
        self.combo_canvas_labels.currentIndexChanged.connect(self._update_canvas_options)
        diag_bar.addWidget(self.combo_canvas_labels)

        self.chk_show_bo = QtWidgets.QCheckBox("Bond Orders (p)")
        self.chk_show_bo.setChecked(True)
        self.chk_show_bo.toggled.connect(self._update_canvas_options)
        diag_bar.addWidget(self.chk_show_bo)
        diag_bar.addStretch()

        self.btn_view_3d = QtWidgets.QPushButton("🌐 Live 3D MO")
        self.btn_view_3d.setCheckable(True)
        self.btn_view_3d.setStyleSheet(
            "background-color: #0284c7; color: #ffffff; font-weight: bold; padding: 4px 10px;"
        )
        self.btn_view_3d.setToolTip(
            "Toggle live 3D π-MO rendering in the main 3D viewport whenever you click an MO level"
        )
        self.btn_view_3d.toggled.connect(lambda on: self._view_mo_in_3d() if on else None)
        diag_bar.addWidget(self.btn_view_3d)
        diag_lay.addLayout(diag_bar)

        self.canvas = HuckelOrbitalCanvas(self)
        diag_lay.addWidget(self.canvas, stretch=1)
        self.right_tabs.addTab(diag_w, "🎨 LCAO Orbital Diagram")

        report_w = QtWidgets.QWidget()
        rep_lay = QtWidgets.QVBoxLayout(report_w)
        rep_lay.setContentsMargins(4, 4, 4, 4)
        rep_btn_row = QtWidgets.QHBoxLayout()
        btn_copy_rep = QtWidgets.QPushButton("📋 Copy Full Report")
        btn_copy_rep.clicked.connect(self._copy_report)
        btn_save_rep = QtWidgets.QPushButton("💾 Save Report (.txt)")
        btn_save_rep.clicked.connect(self._save_report)
        rep_btn_row.addWidget(btn_copy_rep)
        rep_btn_row.addWidget(btn_save_rep)
        rep_btn_row.addStretch()
        rep_lay.addLayout(rep_btn_row)

        self.txt_report = QtWidgets.QPlainTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setFont(QtGui.QFont("Monospace", 9))
        self.txt_report.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        rep_lay.addWidget(self.txt_report, stretch=1)
        self.right_tabs.addTab(report_w, "📊 Full Quantities Report")

        splitter.addWidget(self.right_tabs)
        splitter.setSizes([500, 520])
        layout.addWidget(splitter, stretch=1)

        if not self.load_from_main_window(silent=True):
            self._load_preset("Benzene (C6H6)")

    def _populate_atoms_table(self):
        self.table_atoms.blockSignals(True)
        self.table_atoms.setRowCount(len(self._atoms))
        for r, (lbl, el, h_val, ne, _x, _y) in enumerate(self._atoms):
            it_lbl = QtWidgets.QTableWidgetItem(lbl)
            it_lbl.setFlags(it_lbl.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table_atoms.setItem(r, 0, it_lbl)

            combo = QtWidgets.QComboBox()
            matched_idx = -1
            for idx, (disp, p_el, p_h, p_ne, _pk) in enumerate(HETEROATOM_PRESETS):
                combo.addItem(disp, idx)
                if p_el == el and abs(p_h - h_val) < 0.05 and p_ne == ne:
                    matched_idx = idx
            if matched_idx < 0:
                combo.addItem(f"Custom ({el}, h={h_val:.2f})", -1)
                combo.setCurrentIndex(combo.count() - 1)
            else:
                combo.setCurrentIndex(matched_idx)
            combo.currentIndexChanged.connect(
                lambda _ci, row=r, cb=combo: self._on_heteroatom_preset_changed(row, cb)
            )
            self.table_atoms.setCellWidget(r, 1, combo)

            it_h = QtWidgets.QTableWidgetItem(f"{h_val:.2f}")
            it_q = QtWidgets.QTableWidgetItem("1.000")
            it_q.setFlags(it_q.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            it_net = QtWidgets.QTableWidgetItem("0.000")
            it_net.setFlags(it_net.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            it_f = QtWidgets.QTableWidgetItem("0.000")
            it_f.setFlags(it_f.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table_atoms.setItem(r, 2, it_h)
            self.table_atoms.setItem(r, 3, it_q)
            self.table_atoms.setItem(r, 4, it_net)
            self.table_atoms.setItem(r, 5, it_f)
        self.table_atoms.blockSignals(False)

    def _on_heteroatom_preset_changed(self, row: int, combo: QtWidgets.QComboBox):
        preset_idx = combo.currentData()
        if preset_idx is None or preset_idx < 0 or row < 0 or row >= len(self._atoms):
            return
        _disp, new_el, new_h, new_ne, new_k = HETEROATOM_PRESETS[preset_idx]
        _old_lbl, _old_el, _old_h, old_ne, x, y = self._atoms[row]
        new_lbl = f"{new_el}{row + 1}" + (" (2e)" if new_ne == 2 else "")
        self._atoms[row] = (new_lbl, new_el, new_h, new_ne, x, y)
        # Update adjacent bond k_ij values automatically
        self._bonds = [(i, j, new_k if (i == row or j == row) else k) for (i, j, k) in self._bonds]
        # Adjust total π-electron count by Δn_pi_e
        delta_e = new_ne - old_ne
        if delta_e != 0:
            self.spin_nelec.blockSignals(True)
            self.spin_nelec.setValue(max(0, self.spin_nelec.value() + delta_e))
            self.spin_nelec.blockSignals(False)
        self.table_atoms.blockSignals(True)
        self.table_atoms.item(row, 0).setText(new_lbl)
        self.table_atoms.item(row, 2).setText(f"{new_h:.2f}")
        self.table_atoms.blockSignals(False)
        self._solve_and_refresh()

    def _load_preset(self, name: str):
        if name not in HUCKEL_PRESETS:
            return
        self._system_name = name
        atoms, bonds, n_ref = HUCKEL_PRESETS[name]
        self._atoms = list(atoms)
        self._bonds = list(bonds)
        self._coords_3d = None
        self._n_double_ref = n_ref
        n_elec = sum(a[3] for a in self._atoms)
        self.spin_nelec.blockSignals(True)
        self.spin_nelec.setValue(n_elec)
        self.spin_nelec.blockSignals(False)
        self._populate_atoms_table()
        self._solve_and_refresh()
        return True

    def load_from_main_window(self, silent: bool = False) -> bool:
        """Extract conjugated heavy-atom pi-system from the parent MainWindow's current molecule."""
        mw = self.parent()
        zatoms = getattr(mw, "zatoms", None)
        coords = getattr(mw, "coords", None)
        if not zatoms or coords is None or len(coords) == 0:
            if not silent:
                QtWidgets.QMessageBox.information(
                    self, "Hückel MO", "No molecule is currently loaded in agymol."
                )
            return False

        # Keep non-hydrogen heavy atoms (C, N, O, S, B, P, etc.)
        heavy_indices = [i for i, a in enumerate(zatoms) if getattr(a, "symbol", "H") != "H"]
        if len(heavy_indices) < 2:
            if not silent:
                QtWidgets.QMessageBox.information(
                    self, "Hückel MO", "At least 2 heavy (non-H) atoms are required."
                )
            return False

        idx_map = {orig_i: new_i for new_i, orig_i in enumerate(heavy_indices)}
        # Build bonds by covalent distance (< 1.90 Å)
        bonds: List[Tuple[int, int, float]] = []
        deg = [0] * len(heavy_indices)
        for a_i in range(len(heavy_indices)):
            for b_i in range(a_i + 1, len(heavy_indices)):
                d = float(np.linalg.norm(coords[heavy_indices[a_i]] - coords[heavy_indices[b_i]]))
                if 0.8 < d < 1.90:
                    el_a = getattr(zatoms[heavy_indices[a_i]], "symbol", "C")
                    el_b = getattr(zatoms[heavy_indices[b_i]], "symbol", "C")
                    k_ij = 0.8 if (el_a != "C" or el_b != "C") else 1.0
                    bonds.append((a_i, b_i, k_ij))
                    deg[a_i] += 1
                    deg[b_i] += 1

        # Project 3D coordinates onto the molecule's true best-fit plane (u, v) for clean 2D display
        heavy_coords_3d = np.array([coords[orig_i] for orig_i in heavy_indices], dtype=np.float64)
        c_mid, u_ax, v_ax, _n_ax = _compute_plane_frame(heavy_coords_3d)
        self._coords_3d = heavy_coords_3d

        # Streitwieser heteroatom defaults (h_X, default_n_pi_e)
        het_defaults = {
            "C": (0.0, 1),
            "N": (0.5, 1),
            "O": (1.0, 1),
            "S": (1.0, 2),
            "B": (-0.5, 0),
            "F": (3.0, 2),
            "Cl": (2.0, 2),
        }
        atoms: List[Tuple[str, str, float, int, float, float]] = []
        for new_i, orig_i in enumerate(heavy_indices):
            el = getattr(zatoms[orig_i], "symbol", "C")
            h_val, ne = het_defaults.get(el, (0.0, 1))
            if el == "N" and deg[new_i] >= 3:
                h_val, ne = 1.5, 2  # pyrrole-like N
            rel = heavy_coords_3d[new_i] - c_mid
            x, y = float(np.dot(rel, u_ax)), float(np.dot(rel, v_ax))
            atoms.append((f"{el}{new_i + 1}", el, h_val, ne, x, y))

        self._system_name = "Imported 2D/3D Molecule"
        self._atoms = atoms
        self._bonds = bonds
        self._n_double_ref = max(1, len(atoms) // 2)
        n_elec = sum(a[3] for a in self._atoms)
        self.spin_nelec.blockSignals(True)
        self.spin_nelec.setValue(n_elec)
        self.spin_nelec.blockSignals(False)
        self._populate_atoms_table()
        self._solve_and_refresh()
        return True

    def _on_h_param_edited(self, item: QtWidgets.QTableWidgetItem):
        if item.column() != 2:
            return
        r = item.row()
        try:
            new_h = float(item.text())
        except ValueError:
            return
        lbl, el, _old_h, ne, x, y = self._atoms[r]
        self._atoms[r] = (lbl, el, new_h, ne, x, y)
        self._solve_and_refresh()

    def _copy_report(self):
        QtWidgets.QApplication.clipboard().setText(self.txt_report.toPlainText())

    def _save_report(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Hückel MO Report",
            "huckel_report.txt",
            "Text Files (*.txt);;Markdown (*.md);;All Files (*)",
        )
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.txt_report.toPlainText())

    def _solve_and_refresh(self):
        if not self._atoms:
            return
        h_params = [a[2] for a in self._atoms]
        res = solve_huckel(h_params, self._bonds, self.spin_nelec.value())
        self._last_result = res

        x_vals = res["x"]
        occs = res["occs"]
        homo_idx = res["homo_idx"]
        lumo_idx = res["lumo_idx"]
        n_alpha_ref = sum(a[2] * a[3] for a in self._atoms)
        de_beta = res["e_pi_beta"] - (2.0 * self._n_double_ref + n_alpha_ref)
        gap_beta = res["gap_beta"]
        self.lbl_summary.setText(
            f"E_π = {self.spin_nelec.value()}α + {res['e_pi_beta']:.4f}β   |   "
            f"Delocalization Energy (DE) = {de_beta:.4f}β   |   "
            f"HOMO–LUMO Gap = {gap_beta:.4f}|β|"
        )

        self.table_mos.blockSignals(True)
        self.table_mos.setRowCount(len(x_vals))
        homo_row = homo_idx if homo_idx is not None else 0

        # Classify each Hückel pi-MO against the parent window's active symmetry (or auto-detected)
        mw = self.parent()
        sym_res = getattr(mw, "_current_sym_res", None) if mw is not None else None
        h_syms = [a[1] for a in self._atoms]
        h_coords = (
            np.asarray(self._coords_3d, dtype=np.float64)
            if (self._coords_3d is not None and len(self._coords_3d) == len(self._atoms))
            else np.array([[a[4], a[5], 0.0] for a in self._atoms], dtype=np.float64)
        )
        from .symmetry import classify_scalar_field_irrep

        _c_mid, _u_ax, _v_ax, normal = _compute_plane_frame(h_coords)

        for m, (xv, occ) in enumerate(zip(x_vals, occs)):
            sign = "+" if xv >= 0 else "−"
            kind = "Bonding" if xv > 1e-4 else ("Non-bonding" if abs(xv) <= 1e-4 else "Antibonding")
            if m == homo_idx:
                kind += " ★ HOMO"
            elif m == lumo_idx:
                kind += " ☆ LUMO"

            coeffs_col = res["coeffs"][:, m]

            def _eval_huckel(pts, cc=coeffs_col):
                bohr_per_ang = 1.8897259886
                out = np.zeros(len(pts), dtype=np.float64)
                for mu, cv in enumerate(cc):
                    if abs(cv) < 1e-6:
                        continue
                    d = (pts - h_coords[mu]) * bohr_per_ang
                    r = np.sqrt(np.sum(d * d, axis=1) + 1e-12)
                    d_perp = d @ normal
                    out += float(cv) * d_perp * np.exp(-1.625 * r)
                return out

            irrep = classify_scalar_field_irrep(h_syms, h_coords, _eval_huckel, sym_res=sym_res)
            it_sym = QtWidgets.QTableWidgetItem(irrep)
            it_sym.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            it_sym.setForeground(
                QtGui.QBrush(QtGui.QColor("#f59e0b" if irrep != "-" else "#64748b"))
            )

            row_items = [
                QtWidgets.QTableWidgetItem(f"ψ{m + 1}"),
                QtWidgets.QTableWidgetItem(f"α {sign} {abs(xv):.4f}β"),
                QtWidgets.QTableWidgetItem("↑↓" if occ == 2 else ("↑" if occ == 1 else "—")),
                it_sym,
                QtWidgets.QTableWidgetItem(kind),
            ]
            for c_idx, it in enumerate(row_items):
                if m == homo_idx:
                    it.setBackground(QtGui.QColor(16, 185, 129, 45))
                elif m == lumo_idx:
                    it.setBackground(QtGui.QColor(245, 158, 11, 45))
                self.table_mos.setItem(m, c_idx, it)
        self.table_mos.blockSignals(False)

        self.table_atoms.blockSignals(True)
        for mu in range(len(self._atoms)):
            q_mu = float(res["q"][mu])
            net_q = float(self._atoms[mu][3]) - q_mu
            self.table_atoms.item(mu, 3).setText(f"{q_mu:.3f}")
            self.table_atoms.item(mu, 4).setText(f"{net_q:+.3f}")
            self.table_atoms.item(mu, 5).setText(f"{res['free_valence'][mu]:.3f}")
        self.table_atoms.blockSignals(False)

        self.txt_report.setPlainText(
            format_huckel_report(
                self._system_name,
                self._atoms,
                self._bonds,
                self.spin_nelec.value(),
                self._n_double_ref,
                res,
            )
        )

        self.table_mos.selectRow(homo_row)
        self.canvas.set_state(self._atoms, self._bonds, res, homo_row)

    def _update_canvas_options(self):
        mode = self.combo_canvas_labels.currentData() or "coeff"
        self.canvas.set_display_options(
            label_mode=mode, show_bond_orders=self.chk_show_bo.isChecked()
        )

    def _view_mo_in_3d(self):
        """Render the selected Hückel 2p_z π-MO as a 3D isosurface in the main AgyMol 3D viewport."""
        if not self._atoms or self._last_result is None:
            return
        row = max(0, self.table_mos.currentRow())
        coeffs_col = self._last_result["coeffs"][:, row]
        x_val = float(self._last_result["x"][row])
        sign = "+" if x_val >= 0 else "-"
        mo_lbl = f"Hückel ψ{row + 1} (E = α {sign} {abs(x_val):.3f}β)"

        try:
            from .volumetric import generate_orbital_surfaces

            vol = build_huckel_3d_mo_grid(
                self._atoms, coeffs_col, mo_label=mo_lbl, coords_3d=self._coords_3d
            )
            meshes = generate_orbital_surfaces(
                vol, isovalue=0.04, pos_color=(0.22, 0.58, 0.94), neg_color=(0.95, 0.30, 0.25)
            )
            mw = self.parent()
            viewer = getattr(mw, "viewer", None) if mw is not None else None
            if viewer is None:
                QtWidgets.QMessageBox.information(
                    self, "3D Hückel MO", "3D viewport is not attached to this window."
                )
                return
            viewer.active_isosurfaces = meshes
            viewer.surface_opacity = 0.78
            viewer.update()
            if hasattr(mw, "statusBar"):
                mw.statusBar().showMessage(f"Rendered 3D Hückel {mo_lbl} in 3D viewport.", 4500)
        except Exception as err:
            QtWidgets.QMessageBox.warning(
                self, "3D Hückel MO Error", f"Could not render 3D Hückel MO:\n{err}"
            )

    def _on_mo_selected(self):
        row = self.table_mos.currentRow()
        if row >= 0 and self._last_result is not None:
            self.canvas.set_state(self._atoms, self._bonds, self._last_result, row)
            if self.btn_view_3d.isChecked():
                self._view_mo_in_3d()
