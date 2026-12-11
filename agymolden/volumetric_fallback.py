"""
Pure-NumPy GTO / Molden fallback evaluator (used when PySCF is unavailable, e.g. on Windows).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .volumetric_io import ANGSTROM_TO_BOHR

log = logging.getLogger(__name__)


def _eval_ao_chunk_size(nao: int, target_bytes: int = 16 * 1024 * 1024) -> int:
    """Return a grid-point chunk size that keeps each AO block within ~target_bytes."""
    return max(256, min(4096, target_bytes // max(1, int(nao) * 8)))


_CART2SPH_L2 = np.array(
    [
        [0.0, 0.0, -0.31539156525252005, 0.0, 0.5462742152960395],
        [1.092548430592079, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.092548430592079, 0.0],
        [0.0, 0.0, -0.31539156525252005, 0.0, -0.5462742152960395],
        [0.0, 1.092548430592079, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.6307831305050401, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_CART2SPH_L3 = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, -0.4570457994644658, 0.0, 0.5900435899266435],
        [1.7701307697799304, 0.0, -0.4570457994644658, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.1195289977703462, 0.0, 1.445305721320277, 0.0],
        [0.0, 0.0, 0.0, 0.0, -0.4570457994644658, 0.0, -1.7701307697799304],
        [0.0, 2.890611442640554, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.8281831978578632, 0.0, 0.0],
        [-0.5900435899266435, 0.0, -0.4570457994644658, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.1195289977703462, 0.0, -1.445305721320277, 0.0],
        [0.0, 0.0, 1.8281831978578632, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.7463526651802308, 0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_CART2SPH_L4 = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.317356640745, 0.0, -0.473087347879, 0.0, 0.625835735449],
        [2.503342941796, 0.0, -0.946174695758, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -2.007139630672, 0.0, 1.77013076978, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.63471328149, 0.0, 0.0, 0.0, -3.755014412695],
        [0.0, 5.31039230934, 0.0, -2.007139630672, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -2.53885312596, 0.0, 2.838524087273, 0.0, 0.0],
        [-2.503342941796, 0.0, -0.946174695758, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -2.007139630672, 0.0, -5.31039230934, 0.0],
        [0.0, 0.0, 5.677048174545, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.676186174229, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.317356640745, 0.0, 0.473087347879, 0.0, 0.625835735449],
        [0.0, -1.77013076978, 0.0, -2.007139630672, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -2.53885312596, 0.0, -2.838524087273, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.676186174229, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.84628437532, 0.0, 0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def _gto_gaussian_int_np(n: int, alpha: np.ndarray) -> np.ndarray:
    from scipy.special import gamma

    n1 = (n + 1) * 0.5
    return float(gamma(n1)) / (2.0 * (alpha**n1))


def _gto_norm_np(l_ang: int, expnt: np.ndarray) -> np.ndarray:
    return 1.0 / np.sqrt(_gto_gaussian_int_np(l_ang * 2 + 2, 2.0 * expnt))


def _cart_powers_for_l(l_ang: int) -> List[Tuple[int, int, int]]:
    powers = []
    for lx in range(l_ang, -1, -1):
        for ly in range(l_ang - lx, -1, -1):
            lz = l_ang - lx - ly
            powers.append((lx, ly, lz))
    return powers


def _double_factorial(n: int) -> int:
    """Return n!! (with (-1)!! = 1 and 0!! = 1)."""
    res = 1
    while n > 1:
        res *= n
        n -= 2
    return res


def _cart_ang_norm(lx: int, ly: int, lz: int) -> float:
    """Angular normalization factor for a Cartesian GTO x^lx y^ly z^lz."""
    l_ang = lx + ly + lz
    denom = (
        4.0
        * np.pi
        * _double_factorial(2 * lx - 1)
        * _double_factorial(2 * ly - 1)
        * _double_factorial(2 * lz - 1)
    )
    return float(np.sqrt(_double_factorial(2 * l_ang + 1) / denom))


class _FallbackCube:
    """Pure-NumPy drop-in replacement for pyscf.tools.cubegen.Cube."""

    def __init__(
        self,
        mol: Any,
        nx: int = 48,
        ny: int = 48,
        nz: int = 48,
        margin: float = 5.5,
        extent: Optional[Tuple[float, float, float]] = None,
    ):
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)
        atom_coords = mol.atom_coords()
        if extent is not None and all(e > 0 for e in extent):
            center = 0.5 * (np.max(atom_coords, axis=0) + np.min(atom_coords, axis=0))
            box_diag = np.asarray(extent, dtype=np.float64)
            self.boxorig = center - 0.5 * box_diag
        else:
            box_diag = (
                np.max(atom_coords, axis=0) - np.min(atom_coords, axis=0) + 2.0 * float(margin)
            )
            self.boxorig = np.min(atom_coords, axis=0) - float(margin)
        self.box = np.diag(box_diag)

    def get_coords(self) -> np.ndarray:
        xs = np.arange(self.nx, dtype=np.float64) * (self.box[0, 0] / max(1, self.nx - 1))
        ys = np.arange(self.ny, dtype=np.float64) * (self.box[1, 1] / max(1, self.ny - 1))
        zs = np.arange(self.nz, dtype=np.float64) * (self.box[2, 2] / max(1, self.nz - 1))
        return np.vstack(np.meshgrid(xs, ys, zs, indexing="ij")).reshape(3, -1).T + self.boxorig


class _FallbackMol:
    """Pure-NumPy molecular GTO representation and evaluator when PySCF is unavailable."""

    def __init__(
        self,
        symbols: List[str],
        coords_bohr: np.ndarray,
        shells: List[Dict[str, Any]],
        cart: bool = False,
        cart_l: Optional[Dict[int, bool]] = None,
    ):
        self._symbols = list(symbols)
        self._coords_bohr = np.asarray(coords_bohr, dtype=np.float64)
        self._shells = shells
        self._cart_l: Dict[int, bool] = (
            dict(cart_l) if cart_l is not None else {2: bool(cart), 3: bool(cart), 4: bool(cart)}
        )
        self.cart = bool(cart)
        self.natm = len(self._symbols)
        self._basis = True  # truthy sentinel for callers checking getattr(mol, "_basis", None)
        from .elements import ELEMENT_DATA

        self._charges = np.array(
            [ELEMENT_DATA.get(s, {}).get("atomic_number", 6) for s in self._symbols], dtype=np.int32
        )
        self.nelectron = int(np.sum(self._charges))

    def atom_coords(self) -> np.ndarray:
        return self._coords_bohr

    def atom_symbol(self, idx: int) -> str:
        return self._symbols[idx]

    def atom_charges(self) -> np.ndarray:
        return self._charges

    def ao_labels(self, fmt: bool = True) -> List[Any]:
        labels = []
        shell_counts: Dict[Tuple[int, int], int] = {}
        l_names = {0: "s", 1: "p", 2: "d", 3: "f", 4: "g"}
        for sh in self._shells:
            at_idx = int(sh["atom_idx"])
            l_ang = int(sh["l"])
            sym = self._symbols[at_idx]
            base_n = l_ang + 1 + shell_counts.get((at_idx, l_ang), 0)
            shell_counts[(at_idx, l_ang)] = shell_counts.get((at_idx, l_ang), 0) + 1
            nl_str = f"{base_n}{l_names.get(l_ang, 's')}"
            is_cart = self._cart_l.get(l_ang, self.cart) if l_ang >= 2 else True
            n_comp = ((l_ang + 1) * (l_ang + 2)) // 2 if is_cart else (2 * l_ang + 1)
            for c_i in range(n_comp):
                if fmt:
                    labels.append(f"{at_idx} {sym}{at_idx + 1} {nl_str}")
                else:
                    labels.append((at_idx, sym, nl_str, str(c_i)))
        return labels

    def eval_gto(self, eval_name: str, coords: np.ndarray) -> np.ndarray:
        pts = np.asarray(coords, dtype=np.float64)
        n_pts = pts.shape[0]
        cols = []
        for sh in self._shells:
            at_idx = int(sh["atom_idx"])
            l_ang = int(sh["l"])
            exps = sh["exps"]
            weights = sh["weights"]
            r = pts - self._coords_bohr[at_idx]
            x, y, z = r[:, 0], r[:, 1], r[:, 2]
            r2 = x * x + y * y + z * z
            rad = np.exp(-r2[:, None] * exps[None, :]) @ weights  # (n_pts,)

            if l_ang == 0:
                cols.append((rad * 0.28209479177387814)[:, None])
            elif l_ang == 1:
                cols.append(np.column_stack([x, y, z]) * (rad * 0.4886025119029199)[:, None])
            else:
                powers = _cart_powers_for_l(l_ang)
                cart_ang = np.empty((n_pts, len(powers)), dtype=np.float64)
                for p_idx, (lx, ly, lz) in enumerate(powers):
                    val = np.ones(n_pts, dtype=np.float64)
                    if lx:
                        val = val * (x**lx if lx > 1 else x)
                    if ly:
                        val = val * (y**ly if ly > 1 else y)
                    if lz:
                        val = val * (z**lz if lz > 1 else z)
                    cart_ang[:, p_idx] = val
                cart_block = cart_ang * rad[:, None]
                is_cart = self._cart_l.get(l_ang, self.cart)
                if is_cart:
                    ang_norms = np.array(
                        [_cart_ang_norm(lx, ly, lz) for lx, ly, lz in powers], dtype=np.float64
                    )
                    cols.append(cart_block * ang_norms[None, :])
                elif l_ang == 2:
                    cols.append(cart_block @ _CART2SPH_L2)
                elif l_ang == 3:
                    cols.append(cart_block @ _CART2SPH_L3)
                elif l_ang == 4:
                    cols.append(cart_block @ _CART2SPH_L4)
                else:
                    cols.append(cart_block[:, : (2 * l_ang + 1)])

        if not cols:
            return np.zeros((n_pts, 0), dtype=np.float64)
        return np.hstack(cols)


def _load_fallback_molden(molden_path: str):
    """Pure-NumPy Molden [Atoms] + [GTO] + [MO] loader when PySCF is not installed."""
    with open(molden_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    symbols: List[str] = []
    coords_bohr_list: List[List[float]] = []
    atom_units = "AU"
    cart_l: Dict[int, bool] = {2: True, 3: True, 4: True}

    raw_shells: List[Dict[str, Any]] = []
    mo_energies: List[float] = []
    mo_occs: List[float] = []
    mo_syms: List[str] = []
    mo_spins: List[str] = []
    mo_coeffs_dicts: List[Dict[int, float]] = []

    l_map = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
    sec = None
    cur_atom_idx = 0
    i = 0
    n_lines = len(lines)

    while i < n_lines:
        raw = lines[i].strip()
        if not raw:
            i += 1
            continue
        if raw.startswith("[") and "]" in raw:
            sec_header = raw[1 : raw.index("]")].strip().upper()
            sec = sec_header.split()[0]
            if "ATOMS" in sec_header:
                sec = "ATOMS"
                if "ANG" in raw.upper():
                    atom_units = "ANGS"
                else:
                    atom_units = "AU"
            else:
                if "5D" in sec_header:
                    cart_l[2] = False
                    if "10F" not in sec_header:
                        cart_l[3] = False
                    if "15G" not in sec_header:
                        cart_l[4] = False
                if "6D" in sec_header:
                    cart_l[2] = True
                if "7F" in sec_header:
                    cart_l[3] = False
                if "10F" in sec_header:
                    cart_l[3] = True
                if "9G" in sec_header:
                    cart_l[4] = False
                if "15G" in sec_header:
                    cart_l[4] = True
            i += 1
            continue

        if sec == "ATOMS":
            toks = raw.split()
            if len(toks) >= 6:
                sym = "".join(c for c in toks[0] if c.isalpha()).capitalize() or toks[0]
                x, y, z = float(toks[3]), float(toks[4]), float(toks[5])
                scale = ANGSTROM_TO_BOHR if atom_units == "ANGS" else 1.0
                symbols.append(sym)
                coords_bohr_list.append([x * scale, y * scale, z * scale])
        elif sec == "GTO":
            toks = raw.split()
            if len(toks) >= 1 and toks[0].isdigit():
                cur_atom_idx = int(toks[0]) - 1
            elif len(toks) >= 2 and toks[0].lower() == "sp":
                n_prim = int(toks[1])
                fac = float(toks[2].replace("D", "E").replace("d", "e")) if len(toks) >= 3 else 1.0
                if fac == 0.0:
                    fac = 1.0
                exps, cs_s, cs_p = [], [], []
                for _ in range(n_prim):
                    i += 1
                    if i >= n_lines:
                        break
                    ptoks = lines[i].replace("D", "E").replace("d", "e").split()
                    if len(ptoks) >= 3:
                        exps.append(float(ptoks[0]))
                        cs_s.append(float(ptoks[1]) * fac)
                        cs_p.append(float(ptoks[2]) * fac)
                if exps:
                    exps_arr = np.array(exps, dtype=np.float64)
                    raw_shells.append(
                        {
                            "atom_idx": cur_atom_idx,
                            "l": 0,
                            "exps": exps_arr,
                            "cs": np.array(cs_s, dtype=np.float64),
                        }
                    )
                    raw_shells.append(
                        {
                            "atom_idx": cur_atom_idx,
                            "l": 1,
                            "exps": exps_arr,
                            "cs": np.array(cs_p, dtype=np.float64),
                        }
                    )
            elif len(toks) >= 2 and toks[0].lower() in l_map:
                lsym = toks[0].lower()
                n_prim = int(toks[1])
                fac = float(toks[2].replace("D", "E").replace("d", "e")) if len(toks) >= 3 else 1.0
                if fac == 0.0:
                    fac = 1.0
                exps = []
                cs = []
                for _ in range(n_prim):
                    i += 1
                    if i >= n_lines:
                        break
                    ptoks = lines[i].replace("D", "E").replace("d", "e").split()
                    if len(ptoks) >= 2:
                        exps.append(float(ptoks[0]))
                        cs.append(float(ptoks[1]) * fac)
                if exps:
                    raw_shells.append(
                        {
                            "atom_idx": cur_atom_idx,
                            "l": l_map[lsym],
                            "exps": np.array(exps, dtype=np.float64),
                            "cs": np.array(cs, dtype=np.float64),
                        }
                    )
        elif sec == "MO":
            if "=" in raw:
                k_part, v_part = raw.split("=", 1)
                k_up = k_part.strip().upper()
                v_str = v_part.strip()
            else:
                k_up, v_str = "", ""
            if k_up in ("SYM", "ENE"):
                sym_val = v_str if k_up == "SYM" else "1a"
                try:
                    ene_val = (
                        float(v_str.replace("D", "E").replace("d", "e")) if k_up == "ENE" else 0.0
                    )
                except ValueError:
                    ene_val = 0.0
                spin_val = "Alpha"
                occ_val = 0.0
                c_dict: Dict[int, float] = {}
                seen_sym = k_up == "SYM"
                seen_ene = k_up == "ENE"
                seen_coeff = False
                i += 1
                while i < n_lines:
                    sub = lines[i].strip()
                    if not sub:
                        i += 1
                        continue
                    if sub.startswith("["):
                        i -= 1
                        break
                    if "=" in sub:
                        sk_part, sv_part = sub.split("=", 1)
                        sk_up = sk_part.strip().upper()
                        sv_str = sv_part.strip()
                    else:
                        sk_up, sv_str = "", ""
                    if sk_up == "SYM":
                        if seen_sym or seen_coeff:
                            i -= 1
                            break
                        sym_val = sv_str or sym_val
                        seen_sym = True
                    elif sk_up == "ENE":
                        if seen_ene or seen_coeff:
                            i -= 1
                            break
                        try:
                            ene_val = float(sv_str.replace("D", "E").replace("d", "e"))
                        except ValueError:
                            pass
                        seen_ene = True
                    elif sk_up == "SPIN":
                        spin_val = sv_str
                    elif sk_up.startswith("OCC"):
                        try:
                            occ_val = float(sv_str.replace("D", "E").replace("d", "e"))
                        except ValueError:
                            pass
                    else:
                        ctoks = sub.replace("D", "E").replace("d", "e").split()
                        if len(ctoks) >= 2:
                            try:
                                c_dict[int(ctoks[0]) - 1] = float(ctoks[1])
                                seen_coeff = True
                            except ValueError:
                                pass
                    i += 1
                mo_syms.append(sym_val)
                mo_energies.append(ene_val)
                mo_spins.append(spin_val)
                mo_occs.append(occ_val)
                mo_coeffs_dicts.append(c_dict)
        i += 1

    if not symbols or not raw_shells or not mo_coeffs_dicts:
        return None

    # Build AO permutation from Molden order to internal PySCF AO order
    order_idx: List[int] = []
    off = 0
    for sh in raw_shells:
        l_ang = int(sh["l"])
        is_cart = cart_l.get(l_ang, True) if l_ang >= 2 else True
        if is_cart:
            if l_ang == 2:
                order_idx.extend([off + 0, off + 3, off + 5, off + 1, off + 2, off + 4])
            elif l_ang == 3:
                order_idx.extend(
                    [
                        off + 0,
                        off + 6,
                        off + 9,
                        off + 3,
                        off + 1,
                        off + 2,
                        off + 5,
                        off + 8,
                        off + 7,
                        off + 4,
                    ]
                )
            elif l_ang == 4:
                order_idx.extend(
                    [
                        off + 0,
                        off + 10,
                        off + 14,
                        off + 1,
                        off + 2,
                        off + 6,
                        off + 11,
                        off + 9,
                        off + 13,
                        off + 3,
                        off + 5,
                        off + 12,
                        off + 4,
                        off + 7,
                        off + 8,
                    ]
                )
            else:
                order_idx.extend(range(off, off + ((l_ang + 1) * (l_ang + 2)) // 2))
            off += ((l_ang + 1) * (l_ang + 2)) // 2
        else:
            if l_ang == 2:
                order_idx.extend([off + 2, off + 3, off + 1, off + 4, off + 0])
            elif l_ang == 3:
                order_idx.extend([off + 3, off + 4, off + 2, off + 5, off + 1, off + 6, off + 0])
            elif l_ang == 4:
                order_idx.extend(
                    [
                        off + 4,
                        off + 5,
                        off + 3,
                        off + 6,
                        off + 2,
                        off + 7,
                        off + 1,
                        off + 8,
                        off + 0,
                    ]
                )
            else:
                order_idx.extend(range(off, off + 2 * l_ang + 1))
            off += 2 * l_ang + 1

    n_ao = off
    n_mo = len(mo_coeffs_dicts)
    mo_raw = np.zeros((n_ao, n_mo), dtype=np.float64)
    for m_i, c_dict in enumerate(mo_coeffs_dicts):
        for ao_i, val in c_dict.items():
            if 0 <= ao_i < n_ao:
                mo_raw[ao_i, m_i] = val

    aoidx = np.argsort(order_idx)
    mo_coeff = mo_raw[aoidx]

    # Decide pre-normalized (orca_2mkl) vs unnormalized GTO convention globally across the file
    err_direct_multi, err_unnorm_multi = 0.0, 0.0
    err_direct_all, err_unnorm_all = 0.0, 0.0
    has_multi = False
    shell_precomp = []
    for sh in raw_shells:
        l_ang = int(sh["l"])
        exps = sh["exps"]
        cs = sh["cs"]
        ee = _gto_gaussian_int_np(l_ang * 2 + 2, exps[:, None] + exps[None, :])
        ovlp_direct = float(cs @ ee @ cs)
        cs_times_gn = cs * _gto_norm_np(l_ang, exps)
        ovlp_unnorm = float(cs_times_gn @ ee @ cs_times_gn)
        d_err = abs(ovlp_direct - 1.0)
        u_err = abs(ovlp_unnorm - 1.0)
        err_direct_all += d_err
        err_unnorm_all += u_err
        if len(exps) > 1:
            has_multi = True
            err_direct_multi += d_err
            err_unnorm_multi += u_err
        shell_precomp.append((sh, ovlp_direct, cs_times_gn, ovlp_unnorm))

    use_direct = (
        (err_direct_multi < err_unnorm_multi) if has_multi else (err_direct_all < err_unnorm_all)
    )

    shells_built: List[Dict[str, Any]] = []
    for sh, ovlp_direct, cs_times_gn, ovlp_unnorm in shell_precomp:
        l_ang = int(sh["l"])
        exps = sh["exps"]
        cs = sh["cs"]
        if use_direct:
            w_raw = cs.copy()
            s1 = 1.0 / np.sqrt(max(1e-30, ovlp_direct))
        else:
            w_raw = cs_times_gn
            s1 = 1.0 / np.sqrt(max(1e-30, ovlp_unnorm))
        shells_built.append(
            {
                "atom_idx": sh["atom_idx"],
                "l": l_ang,
                "exps": exps,
                "weights": w_raw * s1,
            }
        )

    mol = _FallbackMol(
        symbols,
        np.array(coords_bohr_list, dtype=np.float64),
        shells_built,
        cart=all(cart_l.values()),
        cart_l=cart_l,
    )
    mo_en_arr = np.array(mo_energies, dtype=np.float64)
    mo_occ_arr = np.array(mo_occs, dtype=np.float64)
    spins_up = [s.upper() for s in mo_spins]
    if any(s.startswith("B") for s in spins_up) and any(s.startswith("A") for s in spins_up):
        beta_mask = np.array([s.startswith("B") for s in spins_up])
        alpha_mask = ~beta_mask
        if np.sum(alpha_mask) == np.sum(beta_mask):
            mo_en_arr = np.stack([mo_en_arr[alpha_mask], mo_en_arr[beta_mask]], axis=0)
            mo_coeff = np.stack([mo_coeff[:, alpha_mask], mo_coeff[:, beta_mask]], axis=0)
            mo_occ_arr = np.stack([mo_occ_arr[alpha_mask], mo_occ_arr[beta_mask]], axis=0)
            irrep_arr = (
                [mo_syms[idx] for idx in np.where(alpha_mask)[0]],
                [mo_syms[idx] for idx in np.where(beta_mask)[0]],
            )
            return (mol, mo_en_arr, mo_coeff, mo_occ_arr, irrep_arr, mo_spins)

    return (mol, mo_en_arr, mo_coeff, mo_occ_arr, mo_syms, mo_spins)
