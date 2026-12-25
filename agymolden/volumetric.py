"""
Gaussian Cube (.cube) and Molden Format File Parsers, and Marching Cubes Isosurface Generator.

Core I/O, pure-NumPy fallback GTO evaluation, and surface mesh extraction are modularized into:
- `agymolden.volumetric_io`
- `agymolden.volumetric_fallback`
- `agymolden.volumetric_surfaces`

All public and helper symbols remain re-exported here for backwards compatibility.
"""

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .elements import ELEMENT_DATA  # noqa: F401
from .volumetric_fallback import (
    _CART2SPH_L2,  # noqa: F401
    _CART2SPH_L3,  # noqa: F401
    _CART2SPH_L4,  # noqa: F401
    _cart_ang_norm,  # noqa: F401
    _cart_powers_for_l,  # noqa: F401
    _double_factorial,  # noqa: F401
    _eval_ao_chunk_size,
    _FallbackCube,
    _FallbackMol,
    _gto_gaussian_int_np,  # noqa: F401
    _gto_norm_np,  # noqa: F401
    _load_fallback_molden,
)
from .volumetric_io import (
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    IsosurfaceMesh,
    MoldenFileData,  # noqa: F401
    MoldenMO,  # noqa: F401
    VolumetricData,
    compute_grid_difference,  # noqa: F401
    compute_grid_linear_combination,  # noqa: F401
    convert_gbw_to_molden_if_possible,  # noqa: F401
    parse_cube_file,  # noqa: F401
    parse_molden_file,  # noqa: F401
    write_cube_file,  # noqa: F401
)
from .volumetric_surfaces import (
    _HAS_MARCHING_CUBES,  # noqa: F401
    _pure_numpy_marching_tetrahedra,  # noqa: F401
    build_density_colormap_slice_mesh,  # noqa: F401
    build_density_mapped_vdw_mesh,  # noqa: F401
    extract_isosurface,
    generate_orbital_surfaces,  # noqa: F401
    marching_cubes,  # noqa: F401
)

log = logging.getLogger(__name__)

_MO_CTX_LOCK = threading.Lock()
_MO_CTX_CACHE: Dict[tuple, dict] = {}
_MO_CTX_MAX_BYTES = 128 * 1024 * 1024


def _split_uhf_molden_mo_sections(text: str) -> Optional[str]:
    """Split a single mixed-spin ``[MO]`` section into separate Alpha/Beta ``[MO]`` sections.

    PySCF's ``molden.load`` raises ``NotImplementedError`` when a single ``[MO]``
    section contains both Alpha and Beta orbitals and the total MO count equals ``nao``.
    """
    lines = text.splitlines(keepends=True)
    mo_indices = [i for i, ln in enumerate(lines) if ln.strip().lower() == "[mo]"]
    if len(mo_indices) != 1:
        return None

    mo_start = mo_indices[0]
    mo_end = len(lines)
    for i in range(mo_start + 1, len(lines)):
        s = lines[i].strip()
        if s.startswith("[") and s.endswith("]"):
            mo_end = i
            break

    blocks: List[List[str]] = []
    cur_block: List[str] = []
    seen_keys: set[str] = set()
    in_coeffs = False
    header_keys = ("sym", "ene", "spin", "occup")

    for ln in lines[mo_start + 1 : mo_end]:
        stripped = ln.strip()
        if not stripped:
            if cur_block:
                cur_block.append(ln)
            continue
        low = stripped.lower()
        matched_key = next(
            (
                k
                for k in header_keys
                if low.startswith(k)
                and ("=" in low[len(k) : len(k) + 3] or low[len(k) : len(k) + 1].isspace())
            ),
            None,
        )
        if matched_key is not None:
            if cur_block and (in_coeffs or matched_key in seen_keys):
                blocks.append(cur_block)
                cur_block = []
                seen_keys = set()
                in_coeffs = False
            seen_keys.add(matched_key)
        else:
            in_coeffs = True
        cur_block.append(ln)

    if cur_block:
        blocks.append(cur_block)

    alpha_blocks: List[List[str]] = []
    beta_blocks: List[List[str]] = []
    for blk in blocks:
        is_beta = False
        for ln in blk:
            s = ln.strip().lower()
            if s.startswith("spin") and "=" in s:
                val = s.split("=", 1)[1].strip()
                if val.startswith("b"):
                    is_beta = True
                break
        (beta_blocks if is_beta else alpha_blocks).append(blk)

    if not alpha_blocks or not beta_blocks:
        return None

    out = list(lines[:mo_start])
    out.append("[MO]\n")
    for blk in alpha_blocks:
        out.extend(blk)
    out.append("[MO]\n")
    for blk in beta_blocks:
        out.extend(blk)
    out.extend(lines[mo_end:])
    return "".join(out)


def _load_pyscf_molden(molden_path: str):
    """Load a Molden file with PySCF (or pure-NumPy fallback) and automatically normalize ORCA/orca_2mkl pre-normalized GTOs.

    ORCA's `orca_2mkl` writes primitive contraction coefficients already multiplied by the
    primitive Gaussian normalization factor `gto_norm(l, alpha)`. PySCF's `molden.load`
    assumes unnormalized contraction coefficients, which otherwise causes multi-primitive
    contracted shells (1s, 2s, 2p) to lose ~3.4 electrons on ethanol (`Tr(P*S) = 22.6`
    instead of `26.0`), shifting the entire ESP positive!
    """
    import contextlib
    import copy
    import io
    import tempfile

    try:
        from pyscf import gto
        from pyscf.tools import molden
    except ImportError:
        return _load_fallback_molden(molden_path)

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            res = list(molden.load(molden_path))
        except NotImplementedError:
            with open(molden_path, "r", encoding="utf-8", errors="replace") as fh:
                split_text = _split_uhf_molden_mo_sections(fh.read())
            if not split_text:
                raise
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".molden")
            os.close(tmp_fd)
            try:
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    fh.write(split_text)
                res = list(molden.load(tmp_path))
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    if not res:
        return None
    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return tuple(res)

    try:
        raw_c = res[2]
        is_split_uhf = isinstance(raw_c, (tuple, list)) and len(raw_c) == 2
        if is_split_uhf:
            c_channels = [np.asarray(raw_c[0]), np.asarray(raw_c[1])]
            c0 = c_channels[0]
        else:
            mo_coeff = np.asarray(raw_c)
            c0 = mo_coeff[0] if mo_coeff.ndim == 3 else mo_coeff
        s = mol.intor("int1e_ovlp")
        norms = np.einsum("pi,pq,qi->i", c0, s, c0)
        err_orig = float(np.max(np.abs(norms - 1.0)))
        mol_cur, s_cur, c0_cur, err_cur = mol, s, c0, err_orig
        if err_orig > 1e-3:
            mol_alt = copy.deepcopy(mol)
            for _sym, bas_list in mol_alt._basis.items():
                for b in bas_list:
                    l_ang = b[0]
                    for p in b[1:]:
                        p[1] = p[1] / float(gto.gto_norm(l_ang, p[0]))
            mol_alt.build(0, 0)
            s_alt = mol_alt.intor("int1e_ovlp")
            if is_split_uhf:
                if mol_alt.cart:
                    scale = np.sqrt(np.diag(s) / np.diag(s_alt))
                    c_alt = tuple(ch * scale[:, None] for ch in c_channels)
                else:
                    c_alt = tuple(c_channels)
                c0_alt = np.asarray(c_alt[0])
            else:
                if mol_alt.cart:
                    scale = np.sqrt(np.diag(s) / np.diag(s_alt))
                    c_alt = (
                        mo_coeff * scale[None, :, None]
                        if mo_coeff.ndim == 3
                        else mo_coeff * scale[:, None]
                    )
                else:
                    c_alt = mo_coeff
                c0_alt = c_alt[0] if c_alt.ndim == 3 else c_alt
            norms_alt = np.einsum("pi,pq,qi->i", c0_alt, s_alt, c0_alt)
            err_alt = float(np.max(np.abs(norms_alt - 1.0)))
            if err_alt < err_orig:
                res[0] = mol_alt
                res[2] = c_alt
                mol_cur, s_cur, c0_cur, err_cur = mol_alt, s_alt, c0_alt, err_alt

        # ORCA's orca_2mkl writes opposite signs on spherical f-3/f+3 and g-4/g-3/g+3/g+4
        if err_cur > 1e-4 and not getattr(mol_cur, "cart", False) and hasattr(mol_cur, "ao_labels"):
            labels = mol_cur.ao_labels()
            sign_vec = np.ones(len(labels), dtype=np.float64)
            for idx, lbl in enumerate(labels):
                parts = lbl.strip().split()
                if parts and parts[-1].endswith(("f-3", "f+3", "g-4", "g-3", "g+3", "g+4")):
                    sign_vec[idx] = -1.0
            if np.any(sign_vec < 0):
                c0_flip = c0_cur * sign_vec[:, None]
                norms_flip = np.einsum("pi,pq,qi->i", c0_flip, s_cur, c0_flip)
                err_flip = float(np.max(np.abs(norms_flip - 1.0)))
                if err_flip < err_cur:
                    cur_c = res[2]
                    if isinstance(cur_c, (tuple, list)) and len(cur_c) == 2:
                        res[2] = tuple(np.asarray(ch) * sign_vec[:, None] for ch in cur_c)
                    else:
                        cur_arr = np.asarray(cur_c)
                        if cur_arr.ndim == 3:
                            res[2] = cur_arr * sign_vec[None, :, None]
                        else:
                            res[2] = cur_arr * sign_vec[:, None]
    except Exception:
        log.debug("Ignored non-fatal exception", exc_info=True)
    return tuple(res)


def _get_mo_grid_context(molden_path, nx, ny, nz, margin_bohr):
    """Load a Molden file with PySCF (or pure-NumPy fallback) and evaluate AO values on the cube grid (cached, 1 entry).

    Returns None when the file has no usable basis.
    """
    try:
        from pyscf.tools import cubegen

        cube_cls = cubegen.Cube
    except ImportError:
        cube_cls = _FallbackCube

    try:
        key = (
            os.path.abspath(molden_path),
            os.path.getmtime(molden_path),
            nx,
            ny,
            nz,
            float(margin_bohr),
        )
    except OSError:
        return None

    with _MO_CTX_LOCK:
        cached = _MO_CTX_CACHE.get(key)
        if cached is not None:
            return cached

    res = None
    try:
        res = _load_pyscf_molden(molden_path)
    except Exception:
        log.debug(
            "PySCF molden.load failed for %s; trying pure-NumPy fallback",
            molden_path,
            exc_info=True,
        )
        res = None
    if not res or not getattr(res[0], "_basis", None) or res[0].natm == 0:
        try:
            res = _load_fallback_molden(molden_path)
        except Exception:
            log.debug("Fallback molden loader failed for %s", molden_path, exc_info=True)
            return None
    if not res:
        return None
    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None
    if len(res) < 3 or res[2] is None:
        return None
    mo_c_arr = np.asarray(res[2])
    if mo_c_arr.ndim < 2 or mo_c_arr.size == 0:
        return None

    if isinstance(mol, _FallbackMol):
        c = _FallbackCube(mol, nx=nx, ny=ny, nz=nz, margin=margin_bohr)
    else:
        c = cube_cls(mol, nx=nx, ny=ny, nz=nz, margin=margin_bohr)
    coords = c.get_coords()
    nao = int(mo_c_arr.shape[-2])
    est_bytes = len(coords) * nao * 8
    ao_val = mol.eval_gto("GTOval", coords) if est_bytes <= _MO_CTX_MAX_BYTES else None
    ctx = {"res": res, "mol": mol, "cube": c, "coords": coords, "ao_val": ao_val}

    with _MO_CTX_LOCK:
        _MO_CTX_CACHE.clear()  # keep only the most recent file in memory
        _MO_CTX_CACHE[key] = ctx
    return ctx


def compute_molden_mo_atom_contributions(
    molden_path: str,
    orbital_index: int,
    top_k: int = 4,
) -> str:
    """
    Compute Mulliken/c^2 atomic and angular-momentum (s/p/d/f) percentage composition
    for a given Molecular Orbital index from a Molden file.
    Returns a concise summary string (e.g. '68.4% O1 (2p), 15.8% H2 (1s), 15.8% H3 (1s)').
    """
    if not molden_path or not os.path.isfile(molden_path):
        return ""
    res = None
    with _MO_CTX_LOCK:
        for k, v in _MO_CTX_CACHE.items():
            if k[0] == os.path.abspath(molden_path):
                res = v.get("res")
                break
    if res is None:
        try:
            res = _load_pyscf_molden(molden_path)
        except Exception:
            return ""
    if not res:
        return ""
    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return ""

    mo_coeff = np.asarray(res[2])
    if mo_coeff.ndim == 3:
        mo_coeff = mo_coeff[0]
    if orbital_index < 0 or orbital_index >= mo_coeff.shape[1]:
        return ""

    c_vec = mo_coeff[:, orbital_index]
    try:
        s_mat = mol.intor("int1e_ovlp")
        ao_weights = c_vec * (s_mat @ c_vec)
        ao_weights = np.maximum(0.0, ao_weights)
        if float(np.sum(ao_weights)) <= 1e-12:
            ao_weights = c_vec**2
    except Exception:
        ao_weights = c_vec**2

    total_w = float(np.sum(ao_weights))
    if total_w <= 1e-12:
        return ""
    ao_pct = (ao_weights / total_w) * 100.0

    try:
        ao_labels = mol.ao_labels(fmt=False)
    except Exception:
        return ""

    atom_totals: Dict[int, float] = {}
    atom_shell_totals: Dict[int, Dict[str, float]] = {}
    for mu, lbl in enumerate(ao_labels):
        if mu >= len(ao_pct):
            break
        at_idx = int(lbl[0])
        nl_str = str(lbl[2])  # e.g. '1s', '2p', '3d'
        w_val = float(ao_pct[mu])
        atom_totals[at_idx] = atom_totals.get(at_idx, 0.0) + w_val
        sh_dict = atom_shell_totals.setdefault(at_idx, {})
        sh_dict[nl_str] = sh_dict.get(nl_str, 0.0) + w_val

    ranked = sorted(atom_totals.items(), key=lambda kv: kv[1], reverse=True)
    parts = []
    for at_idx, pct in ranked[:top_k]:
        if pct < 1.5:
            continue
        sym = mol.atom_symbol(at_idx)
        sh_dict = atom_shell_totals.get(at_idx, {})
        if sh_dict:
            top_sh = max(sh_dict.items(), key=lambda kv: kv[1])[0]
            parts.append(f"{pct:.1f}% {sym}{at_idx + 1} ({top_sh})")
        else:
            parts.append(f"{pct:.1f}% {sym}{at_idx + 1}")
    return ", ".join(parts)


def classify_molden_orbitals_irreps(
    molden_path: str,
    sym_res: Any,
    coords_ang: Optional[np.ndarray] = None,
) -> List[str]:
    """Classify each Molecular Orbital in a Molden file into an irreducible representation of `sym_res`.

    Uses a G-invariant 3D real-space sample cloud and character projection over the point group's
    conjugacy classes (works with both PySCF and the pure-NumPy GTO fallback).
    """
    if not molden_path or not os.path.isfile(molden_path) or sym_res is None:
        return []

    res = None
    with _MO_CTX_LOCK:
        for k, v in _MO_CTX_CACHE.items():
            if k[0] == os.path.abspath(molden_path):
                res = v.get("res")
                break
    if res is None:
        try:
            res = _load_pyscf_molden(molden_path)
        except Exception:
            return []
    if not res:
        return []
    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return []

    mo_coeff = np.asarray(res[2], dtype=np.float64)
    mo_energy = (
        np.asarray(res[1], dtype=np.float64) if len(res) > 1 and res[1] is not None else None
    )

    if mo_coeff.ndim == 3:
        n_mo_total = mo_coeff.shape[0] * mo_coeff.shape[2]
    else:
        n_mo_total = mo_coeff.shape[1]

    group = getattr(sym_res, "symbol", "C1")
    if getattr(sym_res, "order", 1) <= 1 or group == "C1":
        return ["A"] * n_mo_total

    from .symmetry import CHARACTER_TABLES, _center_molecule, calculate_symmetry_representations

    if group not in CHARACTER_TABLES:
        return []

    ctable = CHARACTER_TABLES[group]
    classes = ctable["classes"]
    irreps = ctable["irreps"]

    mol_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    reps_coords = (
        coords_ang
        if (coords_ang is not None and len(coords_ang) == len(symbols))
        else mol_coords_ang
    )
    reps_info = calculate_symmetry_representations(symbols, reps_coords, sym_res)
    class_ops = reps_info.get("class_ops", [])
    if len(class_ops) != len(classes):
        return []

    # Map symmetry operations from reps_coords frame into the Molden file's coordinate frame
    mol_centered_ang, mol_com_ang = _center_molecule(symbols, mol_coords_ang)
    mol_com_bohr = mol_com_ang * ANGSTROM_TO_BOHR
    r_align = np.eye(3, dtype=np.float64)
    if coords_ang is not None and len(coords_ang) == len(symbols):
        mw_centered_ang, _ = _center_molecule(symbols, coords_ang)
        if np.max(np.abs(mw_centered_ang - mol_centered_ang)) > 1e-3:
            cov = mol_centered_ang.T @ mw_centered_ang
            u_m, _, vt_m = np.linalg.svd(cov)
            d_det = np.linalg.det(vt_m.T @ u_m.T)
            r_align = vt_m.T @ np.diag([1.0, 1.0, 1.0 if d_det >= 0 else -1.0]) @ u_m.T

    # Build a G-invariant 3D point cloud around the molecule in Bohr
    rng = np.random.default_rng(42)
    seeds = (mol.atom_coords() - mol_com_bohr) + rng.normal(0.0, 0.75, size=(mol.natm, 3))
    op_mats_mol = [r_align.T @ op.matrix @ r_align for op in sym_res.operations]
    pts_centered = np.vstack([seeds @ m.T for m in op_mats_mol])
    pts_molden = pts_centered + mol_com_bohr

    ao_0 = mol.eval_gto("GTOval", pts_molden)

    def _classify_channel(c_mat: np.ndarray, en_vec: Optional[np.ndarray]) -> List[str]:
        n_mo = c_mat.shape[1]
        psi_0 = ao_0 @ c_mat
        norms = np.maximum(np.sum(psi_0 * psi_0, axis=0), 1e-18)

        diag_chars = np.empty((len(classes), n_mo), dtype=np.float64)
        for c_idx, op in enumerate(class_ops):
            m_mol = r_align.T @ op.matrix @ r_align
            pts_rot = (pts_centered @ m_mol) + mol_com_bohr
            ao_rot = mol.eval_gto("GTOval", pts_rot)
            psi_rot = ao_rot @ c_mat
            diag_chars[c_idx] = np.sum(psi_0 * psi_rot, axis=0) / norms

        out = [""] * n_mo
        i = 0
        while i < n_mo:
            j = i + 1
            if en_vec is not None and j < n_mo:
                while j < n_mo and abs(float(en_vec[j]) - float(en_vec[i])) < 1e-4:
                    j += 1
            shell_chars = np.sum(diag_chars[:, i:j], axis=1)
            best_irr = "-"
            best_err = 1e9
            for irr_name, chi_vec in irreps.items():
                err = sum(
                    g * ((shell_chars[ci] - chi_vec[ci]) ** 2) for ci, (_, g) in enumerate(classes)
                )
                if err < best_err:
                    best_err = err
                    best_irr = irr_name

            if best_err > 0.5 and (j - i) > 1:
                for k in range(i, j):
                    c_vec = diag_chars[:, k]
                    b_irr, b_err = "-", 1e9
                    for irr_name, chi_vec in irreps.items():
                        err = sum(
                            g * ((c_vec[ci] - chi_vec[ci]) ** 2)
                            for ci, (_, g) in enumerate(classes)
                        )
                        if err < b_err:
                            b_err = err
                            b_irr = irr_name
                    out[k] = b_irr
            else:
                for k in range(i, j):
                    out[k] = best_irr
            i = j
        return out

    if mo_coeff.ndim == 3:
        en0 = mo_energy[0] if (mo_energy is not None and mo_energy.ndim == 2) else mo_energy
        en1 = mo_energy[1] if (mo_energy is not None and mo_energy.ndim == 2) else mo_energy
        return _classify_channel(mo_coeff[0], en0) + _classify_channel(mo_coeff[1], en1)
    return _classify_channel(mo_coeff, mo_energy)


def localize_molden_orbitals(
    molden_path: str,
    method: str = "pipek-mezey",
    localize_virtuals: bool = False,
) -> Optional[str]:
    """
    Generate Localized Molecular Orbitals (LMOs) from a Molden file using PySCF's
    unitary orbital localization schemes:
      - 'pipek-mezey' (or 'pm'): Pipek-Mezey Mulliken/IAO population localization (preserves sigma/pi separation)
      - 'boys' (or 'fb'): Foster-Boys minimum spatial variance <r^2> - <r>^2 localization

    Writes a companion `<stem>_localized_<method>.molden` file and returns its path.
    """
    if not molden_path or not os.path.isfile(molden_path):
        return None

    res = _load_pyscf_molden(molden_path)
    if not res:
        return None

    mol = res[0]
    mo_energy = (
        np.asarray(res[1], dtype=np.float64) if len(res) > 1 and res[1] is not None else None
    )
    mo_coeff_raw = np.asarray(res[2], dtype=np.float64)
    mo_occ_raw = (
        np.asarray(res[3], dtype=np.float64) if len(res) > 3 and res[3] is not None else None
    )

    if mo_coeff_raw.ndim == 3:
        mo_coeff = mo_coeff_raw[0].copy()
        mo_occ = (
            mo_occ_raw[0].copy()
            if (mo_occ_raw is not None and mo_occ_raw.ndim == 2)
            else mo_occ_raw
        )
        mo_en = (
            mo_energy[0].copy() if (mo_energy is not None and mo_energy.ndim == 2) else mo_energy
        )
    else:
        mo_coeff = mo_coeff_raw.copy()
        mo_occ = mo_occ_raw.copy() if mo_occ_raw is not None else np.zeros(mo_coeff.shape[1])
        mo_en = mo_energy.copy() if mo_energy is not None else np.zeros(mo_coeff.shape[1])

    if mo_occ is None or len(mo_occ) != mo_coeff.shape[1]:
        n_occ = mol.nelectron // 2
        mo_occ = np.zeros(mo_coeff.shape[1], dtype=np.float64)
        mo_occ[:n_occ] = 2.0

    if mo_en is None or len(mo_en) != mo_coeff.shape[1]:
        mo_en = np.arange(mo_coeff.shape[1], dtype=np.float64) * 0.1 - 0.5

    from pyscf import lo
    from pyscf.tools import molden as pyscf_molden

    occ_idx = np.where(mo_occ > 0.05)[0]
    virt_idx = np.where(mo_occ <= 0.05)[0]

    method_low = method.strip().lower()
    use_boys = "boys" in method_low or method_low == "fb"
    tag = "boys" if use_boys else "pm"

    def _run_loc(sub_coeff: np.ndarray) -> np.ndarray:
        if sub_coeff.shape[1] <= 1:
            return sub_coeff
        if use_boys:
            loc_obj = lo.Boys(mol, sub_coeff)
        else:
            loc_obj = lo.PM(mol, sub_coeff)
            loc_obj.pop_method = "mulliken"
        loc_obj.verbose = 0
        loc_obj.conv_tol = 1e-6
        return loc_obj.kernel()

    new_coeff = mo_coeff.copy()
    if len(occ_idx) > 1:
        new_coeff[:, occ_idx] = _run_loc(mo_coeff[:, occ_idx])
    if localize_virtuals and len(virt_idx) > 1:
        new_coeff[:, virt_idx] = _run_loc(mo_coeff[:, virt_idx])

    # Compute expectation value of Fock-like diagonal energy E_i = <LMO_i | F | LMO_i>
    # where F = S * C_canon * diag(e_canon) * C_canon^T * S so LMOs remain meaningfully ordered by energy!
    try:
        s_mat = mol.intor("int1e_ovlp")
        # Transformation matrix U = C_canon^T S C_loc
        u_mat = mo_coeff.T @ s_mat @ new_coeff
        new_en = np.einsum("ki,k,ki->i", u_mat, mo_en, u_mat)
        # Sort occupied LMOs by expectation energy
        if len(occ_idx) > 1:
            order_occ = np.argsort(new_en[occ_idx])
            new_coeff[:, occ_idx] = new_coeff[:, occ_idx[order_occ]]
            new_en[occ_idx] = new_en[occ_idx[order_occ]]
    except Exception:
        new_en = mo_en.copy()

    stem, _ = os.path.splitext(molden_path)
    if stem.endswith(".molden"):
        stem = stem[:-7]
    out_path = f"{stem}_localized_{tag}.molden"

    with open(out_path, "w", encoding="utf-8") as f_out:
        pyscf_molden.header(mol, f_out)
        pyscf_molden.orbital_coeff(
            mol,
            f_out,
            new_coeff,
            ene=new_en,
            occ=mo_occ,
            symm=["LMO"] * new_coeff.shape[1],
        )

    return out_path


def evaluate_molden_orbital_grid(
    molden_path: str,
    orbital_index: int = 0,
    nx: int = 48,
    ny: int = 48,
    nz: int = 48,
    margin_bohr: float = 5.5,
) -> Optional[VolumetricData]:
    """
    Rigorously evaluate molecular orbital wavefunction values on a 3D Cartesian grid
    from Molden [GTO] basis and [MO] coefficients using PySCF's analytic GTO evaluator.
    Preserves exact molecular symmetry and nuclear coordinates.
    """
    ctx = _get_mo_grid_context(molden_path, nx, ny, nz, margin_bohr)
    if ctx is None:
        return None
    res, mol, c, coords, ao_val = ctx["res"], ctx["mol"], ctx["cube"], ctx["coords"], ctx["ao_val"]

    if len(res) < 3 or res[2] is None:
        return None
    mo_coeff = np.asarray(res[2])
    if mo_coeff.ndim < 2 or mo_coeff.size == 0:
        return None
    mo_energy = np.asarray(res[1]) if len(res) > 1 and res[1] is not None else None
    mo_occ = np.asarray(res[3]) if len(res) > 3 and res[3] is not None else None
    irrep_labels = res[4] if len(res) > 4 else None

    # Handle spin channels if mo_coeff has shape (2, nao, nmo)
    if mo_coeff.ndim == 3:
        n_spin, nao, nmo = mo_coeff.shape
        spin_idx = min(n_spin - 1, max(0, orbital_index // nmo))
        orb_in_spin = orbital_index % nmo
        coeff_col = mo_coeff[spin_idx, :, orb_in_spin]
        spin_label = " [Beta]" if spin_idx == 1 else " [Alpha]"
    else:
        nao, nmo = mo_coeff.shape
        spin_idx = 0
        orb_in_spin = orbital_index % nmo
        coeff_col = mo_coeff[:, orb_in_spin]
        spin_label = ""

    # AO values on the grid are cached for small/medium systems; large basis sets stream in chunks to avoid OOM
    if ao_val is not None:
        grid_1d = ao_val.dot(coeff_col)
    else:
        chunk = _eval_ao_chunk_size(len(coeff_col))
        grid_1d = np.empty(len(coords), dtype=np.float64)
        for start in range(0, len(coords), chunk):
            end = start + chunk
            grid_1d[start:end] = mol.eval_gto("GTOval", coords[start:end]).dot(coeff_col)
    grid_3d = grid_1d.reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    sym_tag = ""
    if irrep_labels is not None:
        if (
            isinstance(irrep_labels, (list, tuple, np.ndarray))
            and len(irrep_labels) == 2
            and mo_coeff.ndim == 3
        ):
            sub_irrep = irrep_labels[spin_idx]
            if sub_irrep is not None and orb_in_spin < len(sub_irrep):
                sym_tag = f" ({sub_irrep[orb_in_spin]})"
        elif orbital_index < len(irrep_labels):
            sym_tag = f" ({irrep_labels[orbital_index]})"

    e_tag = ""
    if mo_energy is not None:
        if (
            mo_energy.ndim == 2
            and spin_idx < mo_energy.shape[0]
            and orb_in_spin < mo_energy.shape[1]
        ):
            e_tag = f" E={float(mo_energy[spin_idx, orb_in_spin]):.4f} a.u."
        elif mo_energy.ndim == 1 and orbital_index < len(mo_energy):
            e_tag = f" E={float(mo_energy[orbital_index]):.4f} a.u."

    return VolumetricData(
        title=f"MO #{orbital_index + 1}{spin_label}{sym_tag}{e_tag}",
        comment=f"Exact GTO Evaluation from Molden ({c.nx}x{c.ny}x{c.nz})",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_3d,
        is_orbital=True,
        orbital_index=orbital_index + 1,
    )


def compute_molden_esp_grid(
    molden_path: str,
    nx: int = 40,
    ny: int = 40,
    nz: int = 40,
    margin_bohr: float = 5.5,
    extent: Optional[Tuple[float, float, float]] = None,
) -> Optional[VolumetricData]:
    """
    Compute rigorous Molecular Electrostatic Potential (ESP) 3D grid directly
    from a Molden file using PySCF's analytic 1-electron grid integrals.
    ESP(r) = V_nuc(r) - V_elec(r) = sum_A (Z_A / |r - R_A|) - int (rho(r') / |r - r'|) dr'.
    """
    import contextlib
    import io

    try:
        from pyscf.tools import cubegen, molden
    except ImportError:
        return None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None

    if not res:
        return None

    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None
    if len(res) < 3 or res[2] is None:
        return None
    mo_c_arr = np.asarray(res[2])
    if mo_c_arr.ndim < 2 or mo_c_arr.size == 0:
        return None

    mo_coeff = np.asarray(res[2])
    mo_occ = (
        np.asarray(res[3]) if len(res) > 3 and res[3] is not None else np.zeros(mo_coeff.shape[-1])
    )

    # Construct total electronic density matrix dm = sum_i occ_i |phi_i><phi_i|
    if mo_coeff.ndim == 3:
        dm = np.sum([c @ np.diag(occ) @ c.T for c, occ in zip(mo_coeff, mo_occ)], axis=0)
    else:
        dm = mo_coeff @ np.diag(mo_occ) @ mo_coeff.T

    cube_kw = {"margin": margin_bohr}
    if extent is not None and all(e > 0 for e in extent):
        cube_kw["extent"] = extent

    c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, **cube_kw)
    coords = c.get_coords()

    # Chunked nuclear + electronic potential: avoids allocating (N_grid, N_atoms, 3) at once
    xyz_bohr = mol.atom_coords()
    znuc = mol.atom_charges().astype(np.float64)
    chunk = 4000
    v_nuc = np.empty(len(coords), dtype=np.float64)
    v_elec = np.empty(len(coords), dtype=np.float64)
    for i in range(0, len(coords), chunk):
        c_blk = coords[i : i + chunk]
        r_nuc = np.linalg.norm(c_blk[:, None, :] - xyz_bohr[None, :, :], axis=2)
        v_nuc[i : i + chunk] = np.sum(znuc[None, :] / np.maximum(r_nuc, 1e-8), axis=1)
        ints = mol.intor("int1e_grids", grids=c_blk)
        v_elec[i : i + chunk] = np.einsum("gij,ij->g", ints, dm)

    v_esp = (v_nuc - v_elec).reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    return VolumetricData(
        title="Molecular Electrostatic Potential (ESP)",
        comment="Exact Analytic ESP from Molden Wavefunction",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=v_esp,
        is_orbital=True,  # allows positive (+) and negative (-) potential lobes
        orbital_index=None,
    )


def compute_molden_electron_density_grid(
    molden_path: str,
    nx: int = 40,
    ny: int = 40,
    nz: int = 40,
    margin_bohr: float = 5.5,
) -> Optional[VolumetricData]:
    """
    Compute total electron density 3D grid: rho(r) = sum_i n_i |psi_i(r)|^2.
    Evaluated from Molden [GTO] basis and [MO] coefficients using PySCF or the pure-NumPy GTO evaluator.
    """
    ctx = _get_mo_grid_context(molden_path, nx, ny, nz, margin_bohr)
    if ctx is None:
        return None

    res = ctx["res"]
    mol = ctx["mol"]
    c = ctx["cube"]
    coords = ctx["coords"]
    ao_val = ctx["ao_val"]

    mo_coeff = np.asarray(res[2])
    mo_occ = np.asarray(res[3]) if len(res) > 3 and res[3] is not None else None
    n_pts = len(coords)

    if mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2:
        rho = np.zeros(n_pts, dtype=np.float64)
        channels = []
        for s_idx in range(2):
            occ_s = (
                mo_occ[s_idx]
                if mo_occ is not None and mo_occ.ndim == 2
                else np.zeros(mo_coeff.shape[2])
            )
            mask = occ_s > 1e-8
            if np.any(mask):
                channels.append((mo_coeff[s_idx, :, mask].T, occ_s[mask]))
        if ao_val is not None:
            for c_occ, occ_v in channels:
                psi = ao_val @ c_occ
                rho += np.sum((psi * psi) * occ_v[None, :], axis=1)
        elif channels:
            chunk = _eval_ao_chunk_size(mo_coeff.shape[1])
            for start in range(0, n_pts, chunk):
                end = start + chunk
                ao_chunk = mol.eval_gto("GTOval", coords[start:end])
                for c_occ, occ_v in channels:
                    psi = ao_chunk @ c_occ
                    rho[start:end] += np.sum((psi * psi) * occ_v[None, :], axis=1)
    else:
        if mo_occ is None:
            mo_occ = np.zeros(mo_coeff.shape[1], dtype=np.float64)
        mask = mo_occ > 1e-8
        if np.any(mask):
            c_occ = mo_coeff[:, mask]
            occ_v = mo_occ[mask]
            if ao_val is not None:
                psi = ao_val @ c_occ
                rho = np.sum((psi * psi) * occ_v[None, :], axis=1)
            else:
                chunk = _eval_ao_chunk_size(mo_coeff.shape[0])
                rho = np.empty(n_pts, dtype=np.float64)
                for start in range(0, n_pts, chunk):
                    end = start + chunk
                    psi = mol.eval_gto("GTOval", coords[start:end]) @ c_occ
                    rho[start:end] = np.sum((psi * psi) * occ_v[None, :], axis=1)
        else:
            rho = np.zeros(n_pts, dtype=np.float64)

    grid_3d = rho.reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    bname = os.path.basename(molden_path).lower()
    if "positron" in bname:
        dens_title = "Positron Density (ρ₊)"
        dens_comment = f"Exact Positron Density from Molden ({c.nx}x{c.ny}x{c.nz})"
    elif "muon" in bname:
        dens_title = "Muon Density (ρ_μ)"
        dens_comment = f"Exact Muon Density from Molden ({c.nx}x{c.ny}x{c.nz})"
    elif "proton" in bname:
        dens_title = "Quantum Proton Density (ρ_p)"
        dens_comment = f"Exact Quantum Proton Density from Molden ({c.nx}x{c.ny}x{c.nz})"
    else:
        dens_title = "Total Electron Density (ρ)"
        dens_comment = f"Exact Electron Density from Molden ({c.nx}x{c.ny}x{c.nz})"

    return VolumetricData(
        title=dens_title,
        comment=dens_comment,
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_3d,
        is_orbital=False,
        orbital_index=None,
    )


compute_molden_density_grid = compute_molden_electron_density_grid


def _eval_molden_density_on_coords(res_tuple, mol: Any, coords: np.ndarray) -> np.ndarray:
    """Evaluate total particle density sum_i n_i |psi_i(r)|^2 at arbitrary Bohr coordinates."""
    mo_coeff = np.asarray(res_tuple[2])
    mo_occ = np.asarray(res_tuple[3]) if len(res_tuple) > 3 and res_tuple[3] is not None else None
    n_pts = len(coords)
    rho = np.zeros(n_pts, dtype=np.float64)
    chunk = 8000
    for start in range(0, n_pts, chunk):
        ao_val = mol.eval_gto("GTOval", coords[start : start + chunk])
        if mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2:
            for s_idx in range(2):
                occ_s = (
                    mo_occ[s_idx]
                    if mo_occ is not None and mo_occ.ndim == 2
                    else np.zeros(mo_coeff.shape[2])
                )
                mask = occ_s > 1e-8
                if np.any(mask):
                    psi = ao_val @ mo_coeff[s_idx, :, mask].T
                    rho[start : start + chunk] += np.sum((psi * psi) * occ_s[mask][None, :], axis=1)
        else:
            occ_r = (
                mo_occ if mo_occ is not None and mo_occ.ndim == 1 else np.zeros(mo_coeff.shape[1])
            )
            mask = occ_r > 1e-8
            if np.any(mask):
                psi = ao_val @ mo_coeff[:, mask]
                rho[start : start + chunk] += np.sum((psi * psi) * occ_r[mask][None, :], axis=1)
    return rho


def compute_molden_annihilation_density_grid(
    elec_molden_path: str,
    pos_molden_path: str,
    nx: int = 44,
    ny: int = 44,
    nz: int = 44,
    margin_bohr: float = 6.5,
) -> Optional[VolumetricData]:
    """
    Compute the Electron-Positron Annihilation Density 3D grid:
        rho_ann(r) = rho_-(r) * rho_+(r)
    Evaluated on a single shared Cartesian grid spanning both wavefunctions.
    """

    def _load_any(path: str):
        res = None
        try:
            res = _load_pyscf_molden(path)
        except Exception:
            res = None
        if not res or not getattr(res[0], "_basis", None) or res[0].natm == 0:
            try:
                res = _load_fallback_molden(path)
            except Exception:
                return None
        if not res or len(res) < 3 or res[2] is None:
            return None
        return res

    res_e = _load_any(elec_molden_path)
    res_p = _load_any(pos_molden_path)
    if res_e is None or res_p is None:
        return None

    mol_e, mol_p = res_e[0], res_p[0]
    all_coords = np.vstack([mol_e.atom_coords(), mol_p.atom_coords()])
    box_diag = np.max(all_coords, axis=0) - np.min(all_coords, axis=0) + 2.0 * float(margin_bohr)
    boxorig = np.min(all_coords, axis=0) - float(margin_bohr)

    xs = np.arange(nx, dtype=np.float64) * (box_diag[0] / max(1, nx - 1))
    ys = np.arange(ny, dtype=np.float64) * (box_diag[1] / max(1, ny - 1))
    zs = np.arange(nz, dtype=np.float64) * (box_diag[2] / max(1, nz - 1))
    coords = np.vstack(np.meshgrid(xs, ys, zs, indexing="ij")).reshape(3, -1).T + boxorig

    rho_e = _eval_molden_density_on_coords(res_e, mol_e, coords)
    rho_p = _eval_molden_density_on_coords(res_p, mol_p, coords)
    rho_ann = (rho_e * rho_p).reshape((nx, ny, nz)).astype(np.float32)

    step_x = np.array([box_diag[0] / max(1, nx - 1), 0.0, 0.0], dtype=np.float64) * BOHR_TO_ANGSTROM
    step_y = np.array([0.0, box_diag[1] / max(1, ny - 1), 0.0], dtype=np.float64) * BOHR_TO_ANGSTROM
    step_z = np.array([0.0, 0.0, box_diag[2] / max(1, nz - 1)], dtype=np.float64) * BOHR_TO_ANGSTROM

    return VolumetricData(
        title="Electron-Positron Annihilation Density (ρ₋·ρ₊)",
        comment=f"Shared-Grid Annihilation Overlap Density ({nx}x{ny}x{nz})",
        symbols=[mol_e.atom_symbol(i) for i in range(mol_e.natm)],
        atom_coords=mol_e.atom_coords() * BOHR_TO_ANGSTROM,
        origin=boxorig * BOHR_TO_ANGSTROM,
        voxels_x=nx,
        voxels_y=ny,
        voxels_z=nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=rho_ann,
        is_orbital=False,
        orbital_index=None,
    )


def compute_molden_spin_density_grid(
    molden_path: str,
    nx: int = 40,
    ny: int = 40,
    nz: int = 40,
    margin_bohr: float = 5.5,
) -> Optional[VolumetricData]:
    """
    Compute open-shell spin density 3D grid: Delta rho(r) = rho_alpha(r) - rho_beta(r).
    Evaluated from unrestricted Molden wavefunction MO coefficients using PySCF GTO evaluation.
    Reuses cached _get_mo_grid_context AO values when available for instantaneous evaluation.
    """
    ctx = _get_mo_grid_context(molden_path, nx, ny, nz, margin_bohr)
    if ctx is not None:
        res = ctx["res"]
        mol = ctx["mol"]
        c = ctx["cube"]
        coords = ctx["coords"]
        ao_val = ctx["ao_val"]
    else:
        import contextlib
        import io

        try:
            from pyscf.tools import cubegen
        except ImportError:
            return None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = _load_pyscf_molden(molden_path)
        except Exception:
            return None
        if not res:
            return None
        mol = res[0]
        if not getattr(mol, "_basis", None) or mol.natm == 0:
            return None
        c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, margin=margin_bohr)
        coords = c.get_coords()
        ao_val = mol.eval_gto("GTOval", coords)  # (n_points, nao)

    mo_coeff = np.asarray(res[2])
    mo_occ = np.asarray(res[3]) if len(res) > 3 and res[3] is not None else None

    if mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2:
        # Unrestricted: Alpha and Beta channels
        occ_a = mo_occ[0] if mo_occ is not None and mo_occ.ndim == 2 else np.ones(mo_coeff.shape[2])
        occ_b = (
            mo_occ[1] if mo_occ is not None and mo_occ.ndim == 2 else np.zeros(mo_coeff.shape[2])
        )
        dm_a = mo_coeff[0] @ np.diag(occ_a) @ mo_coeff[0].T
        dm_b = mo_coeff[1] @ np.diag(occ_b) @ mo_coeff[1].T
        spin_dm = dm_a - dm_b
        if ao_val is not None:
            rho_spin = np.einsum("pi,ij,pj->p", ao_val, spin_dm, ao_val)
        else:
            chunk = _eval_ao_chunk_size(mo_coeff.shape[1])
            rho_spin = np.empty(len(coords), dtype=np.float64)
            for start in range(0, len(coords), chunk):
                end = start + chunk
                ao_chunk = mol.eval_gto("GTOval", coords[start:end])
                rho_spin[start:end] = np.sum((ao_chunk @ spin_dm) * ao_chunk, axis=1)
    else:
        # Restricted open-shell check
        if mo_occ is not None and np.any((mo_occ > 0.0) & (mo_occ < 1.99)):
            # Has fractionally/singly occupied orbitals
            open_shell_mask = (mo_occ > 0.0) & (mo_occ < 1.99)
            coeff_open = mo_coeff[:, open_shell_mask]
            occ_open = mo_occ[open_shell_mask]
            dm_open = coeff_open @ np.diag(occ_open) @ coeff_open.T
            rho_spin = np.einsum("pi,ij,pj->p", ao_val, dm_open, ao_val)
        else:
            # Closed-shell singlet (spin density everywhere 0)
            rho_spin = np.zeros(len(coords), dtype=np.float64)

    grid_3d = rho_spin.reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    return VolumetricData(
        title="Spin Density (ρ_alpha - ρ_beta)",
        comment="Exact Open-Shell Spin Density from Molden Wavefunction",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_3d,
        is_orbital=True,
        orbital_index=None,
    )


def compute_molden_esp_mapped_density(
    molden_path: str,
    density_isovalue: float = 0.001,
    nx: int = 40,
    ny: int = 40,
    nz: int = 40,
    esp_min: Optional[float] = None,
    esp_max: Optional[float] = None,
    colormap_name: str = "bwr_r",
    find_extrema: bool = True,
    margin_bohr: float = 5.5,
    extent: Optional[Tuple[float, float, float]] = None,
) -> Optional[IsosurfaceMesh]:
    """
    Generate an ESP-mapped Electron Density Isosurface mesh.
    Extracts isodensity surface at `density_isovalue` (e.g. 0.001 a.u. for van der Waals contact envelope),
    evaluates exact ESP potential at each mesh vertex, colors vertices using standard colormaps
    (e.g. bwr_r, RdBu, coolwarm_r, Spectral, jet_r), and detects Multiwfn-style surface extrema (V_min, V_max).
    When esp_min and esp_max are omitted, a symmetric range [-V_lim, +V_lim] centered on 0.0 is automatically
    computed from the surface values so that neutral regions are neutral white/gray, nucleophilic (negative)
    regions display full red hues, and electrophilic (positive) regions display full blue hues.
    """
    import contextlib
    import io

    try:
        import matplotlib as mpl
        from pyscf.tools import cubegen, molden
    except ImportError:
        return None

    ctx = None
    if extent is None:
        ctx = _get_mo_grid_context(molden_path, nx, ny, nz, margin_bohr)

    if ctx is not None:
        res = ctx["res"]
        mol = ctx["mol"]
        c = ctx["cube"]
        coords = ctx["coords"]
        ao_val = ctx["ao_val"]
    else:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = _load_pyscf_molden(molden_path)
        except Exception:
            return None

        if not res:
            return None

        mol = res[0]
        if not getattr(mol, "_basis", None) or mol.natm == 0:
            return None

        cube_kw = {"margin": margin_bohr}
        if extent is not None and all(e > 0 for e in extent):
            cube_kw["extent"] = extent

        c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, **cube_kw)
        coords = c.get_coords()
        ao_val = mol.eval_gto("GTOval", coords)

    mo_coeff = np.asarray(res[2])
    mo_occ = (
        np.asarray(res[3]) if len(res) > 3 and res[3] is not None else np.zeros(mo_coeff.shape[-1])
    )

    if mo_coeff.ndim == 3:
        dm = np.sum([c_m @ np.diag(occ) @ c_m.T for c_m, occ in zip(mo_coeff, mo_occ)], axis=0)
    else:
        dm = mo_coeff @ np.diag(mo_occ) @ mo_coeff.T

    if ao_val is not None:
        rho_1d = np.einsum("pi,ij,pj->p", ao_val, dm, ao_val)
    else:
        chunk = _eval_ao_chunk_size(dm.shape[0])
        rho_1d = np.empty(len(coords), dtype=np.float64)
        for start in range(0, len(coords), chunk):
            end = start + chunk
            ao_chunk = mol.eval_gto("GTOval", coords[start:end])
            rho_1d[start:end] = np.sum((ao_chunk @ dm) * ao_chunk, axis=1)
    rho = rho_1d.reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    vol_dens = VolumetricData(
        title="Total Electron Density",
        comment="",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=rho,
        is_orbital=False,
    )

    mesh = extract_isosurface(vol_dens, isovalue=density_isovalue, color=(0.7, 0.7, 0.7))
    if mesh is None or len(mesh.vertices) == 0:
        return None

    # Evaluate exact ESP at the mesh vertices (convert Angstrom vertices to Bohr)
    verts_bohr = mesh.vertices * ANGSTROM_TO_BOHR
    xyz_bohr = mol.atom_coords()
    znuc = mol.atom_charges().astype(np.float64)

    r_nuc = np.linalg.norm(verts_bohr[:, None, :] - xyz_bohr[None, :, :], axis=2)
    v_nuc = np.sum(znuc[None, :] / np.maximum(r_nuc, 1e-8), axis=1)

    chunk = 4000
    v_elec = np.empty(len(verts_bohr), dtype=np.float64)
    for i in range(0, len(verts_bohr), chunk):
        ints = mol.intor("int1e_grids", grids=verts_bohr[i : i + chunk])
        v_elec[i : i + chunk] = np.einsum("gij,ij->g", ints, dm)

    v_esp_verts = v_nuc - v_elec

    # Color map normalization:
    # If range is not specified or at default placeholder, dynamically calculate a symmetric range
    # [-lim, +lim] around 0.0 using the 98th percentile of absolute ESP values on the envelope.
    # This guarantees that 0.0 is strictly at the center (norm_val = 0.5) and both positive (+δ)
    # and negative (-δ) regions use the full dynamic color range without crushing or washing out.
    if (
        esp_min is None
        or esp_max is None
        or (abs(esp_min - (-0.05)) < 1e-6 and abs(esp_max - 0.05) < 1e-6)
    ):
        abs_vals = np.abs(v_esp_verts)
        max_abs = float(np.percentile(abs_vals, 98.0)) if len(abs_vals) > 0 else 0.05
        lim = max(0.008, round(max_abs * 1.05, 3))
        eff_esp_min = -lim
        eff_esp_max = lim
    else:
        eff_esp_min = float(esp_min)
        eff_esp_max = float(esp_max)

    denom = max(1e-6, (eff_esp_max - eff_esp_min))
    norm_val = np.clip((v_esp_verts - eff_esp_min) / denom, 0.0, 1.0)

    try:
        cmap = mpl.colormaps.get(colormap_name, mpl.colormaps["bwr_r"])
        rgba = cmap(norm_val)
        colors = rgba[:, :3].astype(np.float32)
    except Exception:
        # Fallback to standard 3-stop red-white-blue
        colors = np.empty((len(verts_bohr), 3), dtype=np.float32)
        mask_low = norm_val < 0.5
        t_low = (norm_val[mask_low] / 0.5)[:, None]
        c_red = np.array([0.95, 0.15, 0.15], dtype=np.float32)
        c_mid = np.array([0.95, 0.95, 0.95], dtype=np.float32)
        c_blue = np.array([0.15, 0.50, 0.98], dtype=np.float32)
        colors[mask_low] = (1.0 - t_low) * c_red + t_low * c_mid
        t_high = ((norm_val[~mask_low] - 0.5) / 0.5)[:, None]
        colors[~mask_low] = (1.0 - t_high) * c_mid + t_high * c_blue

    mesh.vertex_colors = colors
    mesh.surface_values = v_esp_verts
    mesh.esp_range = (eff_esp_min, eff_esp_max)
    mesh.colormap_name = colormap_name

    # Find Multiwfn-style local surface extrema (V_min and V_max)
    if find_extrema and len(mesh.faces) > 0:
        n_v = len(mesh.vertices)
        neighbors = [set() for _ in range(n_v)]
        for f in mesh.faces:
            neighbors[f[0]].add(f[1])
            neighbors[f[0]].add(f[2])
            neighbors[f[1]].add(f[0])
            neighbors[f[1]].add(f[2])
            neighbors[f[2]].add(f[0])
            neighbors[f[2]].add(f[1])

        extrema = []
        for vi in range(n_v):
            nbrs = neighbors[vi]
            if not nbrs:
                continue
            v_val = v_esp_verts[vi]
            is_min = all(v_val <= v_esp_verts[nb] for nb in nbrs)
            is_max = all(v_val >= v_esp_verts[nb] for nb in nbrs)

            if is_min or is_max:
                kcal = v_val * 627.5095
                ev = v_val * 27.211386
                ext_type = "min" if is_min else "max"
                lbl = f"{'V_min' if is_min else 'V_max'}: {ev:+.3f} eV ({kcal:+.1f} kcal/mol, {v_val:+.4f} a.u.)"
                extrema.append(
                    {
                        "type": ext_type,
                        "pos": mesh.vertices[vi],
                        "val": float(v_val),
                        "ev": float(ev),
                        "kcal": float(kcal),
                        "label": lbl,
                    }
                )

        # Cluster / prune nearby extrema within 0.8 Angstroms
        pruned_extrema = []
        for cand in sorted(extrema, key=lambda x: abs(x["val"]), reverse=True):
            if not any(np.linalg.norm(cand["pos"] - p["pos"]) < 0.8 for p in pruned_extrema):
                pruned_extrema.append(cand)
        mesh.extrema_points = pruned_extrema

    return mesh


def compute_molden_elf_grid(
    molden_path: str,
    nx: int = 40,
    ny: int = 40,
    nz: int = 40,
    margin_bohr: float = 5.5,
) -> Optional[VolumetricData]:
    """
    Compute the Electron Localization Function (ELF) 3D grid directly from Molden wavefunctions.
    Uses Becke-Edgecombe formula (spin-polarized for UHF, closed-shell for RHF) with
    Multiwfn far-field stability constant (1e-5) and fast O(N_pts * N_ao * N_occ) contractions.
    Values range from 0.0 to 1.0; isosurface at 0.80 - 0.85 reveals electron pairs, bonds, and lone pairs.
    """
    import contextlib
    import io

    try:
        from pyscf.tools import cubegen, molden
    except ImportError:
        return None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None

    if not res:
        return None

    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None
    if len(res) < 3 or res[2] is None:
        return None
    raw_mo_coeff = res[2]
    is_split_uhf = isinstance(raw_mo_coeff, (tuple, list)) and len(raw_mo_coeff) == 2
    channels: List[Tuple[np.ndarray, np.ndarray]] = []
    if is_split_uhf:
        is_uhf = True
        raw_occ = res[3] if len(res) > 3 and res[3] is not None else (None, None)
        for s_idx in range(2):
            c_s = np.asarray(raw_mo_coeff[s_idx])
            if c_s.ndim != 2 or c_s.size == 0:
                continue
            occ_item = (
                raw_occ[s_idx]
                if isinstance(raw_occ, (tuple, list)) and len(raw_occ) > s_idx
                else None
            )
            occ_s = np.asarray(occ_item) if occ_item is not None else np.zeros(c_s.shape[1])
            mask = occ_s > 1e-8
            if np.any(mask):
                channels.append((c_s[:, mask], occ_s[mask]))
    else:
        mo_coeff = np.asarray(raw_mo_coeff)
        if mo_coeff.ndim < 2 or mo_coeff.size == 0:
            return None
        mo_occ = (
            np.asarray(res[3])
            if len(res) > 3 and res[3] is not None
            else np.zeros(mo_coeff.shape[-1])
        )
        is_uhf = mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2
        if is_uhf:
            for s_idx in range(2):
                occ_s = mo_occ[s_idx] if mo_occ.ndim == 2 else np.zeros(mo_coeff.shape[2])
                mask = occ_s > 1e-8
                if np.any(mask):
                    channels.append((mo_coeff[s_idx, :, mask].T, occ_s[mask]))
        else:
            occ_r = mo_occ if mo_occ.ndim == 1 else np.zeros(mo_coeff.shape[1])
            mask = occ_r > 1e-8
            if np.any(mask):
                channels.append((mo_coeff[:, mask], occ_r[mask]))

    c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, margin=margin_bohr)
    coords = c.get_coords()

    # Evaluate AO values and gradients in chunks using occupied-MO contractions
    chunk = 4000
    n_pts = len(coords)
    elf_vals = np.zeros(n_pts, dtype=np.float32)
    if not channels:
        grid_3d = elf_vals.reshape((c.nx, c.ny, c.nz))
    else:
        cf_rhf = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0)
        cf_uhf = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)

        for i in range(0, n_pts, chunk):
            sub_coords = coords[i : i + chunk]
            ao_val = mol.eval_gto("GTOval", sub_coords)  # (sub_n, nao)
            ao_grad = mol.eval_gto("GTOval_ip", sub_coords)  # (3, sub_n, nao)

            if is_uhf:
                d_tot = np.full(len(sub_coords), 1e-5, dtype=np.float64)
                rho_53_sum = np.zeros(len(sub_coords), dtype=np.float64)
                for c_occ, occ_v in channels:
                    psi = ao_val @ c_occ
                    gpsi = ao_grad @ c_occ
                    rho_s = np.sum((psi * psi) * occ_v[None, :], axis=1)
                    grad_s = 2.0 * np.sum((gpsi * psi[None, :, :]) * occ_v[None, None, :], axis=2)
                    grad_sq_s = np.sum(grad_s * grad_s, axis=0)
                    tau_s = 0.5 * np.sum(np.sum(gpsi * gpsi, axis=0) * occ_v[None, :], axis=1)
                    d_tot += np.maximum(0.0, tau_s - 0.125 * grad_sq_s / np.maximum(rho_s, 1e-12))
                    rho_53_sum += np.maximum(rho_s, 1e-12) ** (5.0 / 3.0)
                d_0 = cf_uhf * rho_53_sum
            else:
                c_occ, occ_v = channels[0]
                psi = ao_val @ c_occ
                gpsi = ao_grad @ c_occ
                rho = np.sum((psi * psi) * occ_v[None, :], axis=1)
                grad_rho = 2.0 * np.sum((gpsi * psi[None, :, :]) * occ_v[None, None, :], axis=2)
                grad_rho_sq = np.sum(grad_rho * grad_rho, axis=0)
                tau = 0.5 * np.sum(np.sum(gpsi * gpsi, axis=0) * occ_v[None, :], axis=1)
                d_tot = np.maximum(0.0, tau - 0.125 * grad_rho_sq / np.maximum(rho, 1e-12)) + 1e-5
                d_0 = cf_rhf * np.maximum(rho, 1e-12) ** (5.0 / 3.0)

            chi = d_tot / np.maximum(d_0, 1e-12)
            sub_elf = 1.0 / (1.0 + chi * chi)
            elf_vals[i : i + chunk] = sub_elf.astype(np.float32)

        grid_3d = elf_vals.reshape((c.nx, c.ny, c.nz))

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(k) for k in range(mol.natm)]

    return VolumetricData(
        title="Electron Localization Function (ELF)",
        comment="Exact Becke-Edgecombe ELF from Molden Wavefunction",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_3d,
        is_orbital=False,  # ELF is strictly positive [0, 1]
    )


def compute_molden_localized_orbitals(
    molden_path: str,
    method: str = "Boys",
) -> Optional[Dict]:
    """
    Compute Localized Molecular Orbitals (LMOs) for occupied space using Boys or Pipek-Mezey localization.
    Returns:
        {"labels": lmo_labels, "lmo_coeff": lmo_coefficients, "centroids": lmo_centers}
    where lmo_coefficients has shape (nao, n_occ).
    """
    import contextlib
    import io

    try:
        from pyscf import lo
        from pyscf.tools import molden
    except ImportError:
        return None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None

    if not res:
        return None

    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None
    if len(res) < 3 or res[2] is None:
        return None
    mo_c_arr = np.asarray(res[2])
    if mo_c_arr.ndim < 2 or mo_c_arr.size == 0:
        return None

    mo_coeff = np.asarray(res[2])
    mo_occ = (
        np.asarray(res[3]) if len(res) > 3 and res[3] is not None else np.zeros(mo_coeff.shape[-1])
    )

    # Select occupied space
    if mo_coeff.ndim == 3:
        # For UHF/unrestricted, localize alpha occupied
        c_mat = mo_coeff[0]
        occ_vec = mo_occ[0] if mo_occ.ndim == 2 else mo_occ
    else:
        c_mat = mo_coeff
        occ_vec = mo_occ

    occ_indices = np.where(occ_vec > 0.05)[0]
    if len(occ_indices) == 0:
        return None

    occ_c = c_mat[:, occ_indices]

    if method.lower().startswith("pipek") or method.lower() == "pm":
        localizer = lo.PipekMezey(mol, occ_c)
    else:
        localizer = lo.Boys(mol, occ_c)

    lmo_coeff = localizer.kernel()

    # Determine spatial centroid (center of electron density) for each LMO
    # <r>_i = int r |phi_i(r)|^2 dr = sum_A <phi_i | r | phi_i>
    dip_ints = mol.intor("int1e_r")  # shape (3, nao, nao)
    lmo_centers = np.empty((lmo_coeff.shape[1], 3), dtype=np.float64)
    for i in range(lmo_coeff.shape[1]):
        ci = lmo_coeff[:, i]
        r_x = ci @ dip_ints[0] @ ci
        r_y = ci @ dip_ints[1] @ ci
        r_z = ci @ dip_ints[2] @ ci
        lmo_centers[i] = np.array([r_x, r_y, r_z]) * BOHR_TO_ANGSTROM

    lmo_labels = [f"LMO #{k + 1} ({method})" for k in range(lmo_coeff.shape[1])]
    return {
        "labels": lmo_labels,
        "lmo_coeff": lmo_coeff,
        "centroids": lmo_centers,
    }


def evaluate_lmo_orbital_grid(
    molden_path: str,
    lmo_coeff: np.ndarray,
    lmo_index: int = 0,
    lmo_title: str = "Localized Molecular Orbital",
    nx: int = 44,
    ny: int = 44,
    nz: int = 44,
    margin_bohr: float = 5.5,
) -> Optional[VolumetricData]:
    """Evaluate a single localized molecular orbital column onto a 3D Cartesian grid."""
    import contextlib
    import io

    try:
        from pyscf.tools import cubegen, molden
    except ImportError:
        return None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None

    if not res:
        return None

    mol = res[0]
    c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, margin=margin_bohr)
    coords = c.get_coords()
    ao_val = mol.eval_gto("GTOval", coords)
    col = lmo_coeff[:, lmo_index] if lmo_coeff.ndim == 2 else lmo_coeff
    grid_flat = ao_val @ col
    grid_3d = grid_flat.reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(k) for k in range(mol.natm)]

    return VolumetricData(
        title=lmo_title,
        comment="Localized Molecular Orbital (Boys/Pipek-Mezey)",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_3d,
        is_orbital=True,
    )


def compute_molden_nci_rdg(
    molden_path: str,
    nx: int = 36,
    ny: int = 36,
    nz: int = 36,
    margin_bohr: float = 5.5,
    rdg_isovalue: float = 0.5,
    rho_cutoff: float = 0.05,
) -> Optional[IsosurfaceMesh]:
    """
    Compute Non-Covalent Interactions (NCI) using Reduced Density Gradient (RDG).
    Masks covalent core regions (rho > rho_cutoff) before Marching Cubes, extracts the RDG
    isosurface at `rdg_isovalue` (e.g. 0.5), and colors vertices with Multiwfn-style Blue-Green-Red
    mapping over sign(lambda_2) * rho in [-0.035, +0.035]:
        Blue  = Attractive interaction (Hydrogen bonding, halogen bonding)
        Green = Weak dispersion (van der Waals)
        Red   = Steric repulsion (non-bonded clash, ring center strain)
    """
    import contextlib
    import io

    try:
        from matplotlib.colors import LinearSegmentedColormap
        from pyscf.dft import numint
        from pyscf.tools import cubegen, molden
    except ImportError:
        return None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None

    if not res:
        return None

    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None
    if len(res) < 3 or res[2] is None:
        return None
    mo_c_arr = np.asarray(res[2])
    if mo_c_arr.ndim < 2 or mo_c_arr.size == 0:
        return None

    mo_coeff = np.asarray(res[2])
    mo_occ = (
        np.asarray(res[3]) if len(res) > 3 and res[3] is not None else np.zeros(mo_coeff.shape[-1])
    )

    channels: List[Tuple[np.ndarray, np.ndarray]] = []
    if mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2:
        for s_idx in range(2):
            occ_s = mo_occ[s_idx] if mo_occ.ndim == 2 else np.zeros(mo_coeff.shape[2])
            mask = occ_s > 1e-8
            if np.any(mask):
                channels.append((mo_coeff[s_idx, :, mask].T, occ_s[mask]))
    else:
        occ_r = mo_occ if mo_occ.ndim == 1 else np.zeros(mo_coeff.shape[1])
        mask = occ_r > 1e-8
        if np.any(mask):
            channels.append((mo_coeff[:, mask], occ_r[mask]))
    if not channels:
        return None

    c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, margin=margin_bohr)
    coords = c.get_coords()

    ni = numint.NumInt()
    chunk = 2000
    n_pts = len(coords)
    rdg_flat = np.empty(n_pts, dtype=np.float32)

    cf = 2.0 * (3.0 * np.pi**2) ** (1.0 / 3.0)

    for i in range(0, n_pts, chunk):
        sub_coords = coords[i : i + chunk]
        ao_1 = ni.eval_ao(mol, sub_coords, deriv=1)  # (4, sub_n, nao)
        rho_p = np.zeros(len(sub_coords), dtype=np.float64)
        gx = np.zeros(len(sub_coords), dtype=np.float64)
        gy = np.zeros(len(sub_coords), dtype=np.float64)
        gz = np.zeros(len(sub_coords), dtype=np.float64)
        for c_occ, occ_v in channels:
            psi = ao_1[0] @ c_occ
            rho_p += np.sum((psi * psi) * occ_v[None, :], axis=1)
            gx += 2.0 * np.sum(((ao_1[1] @ c_occ) * psi) * occ_v[None, :], axis=1)
            gy += 2.0 * np.sum(((ao_1[2] @ c_occ) * psi) * occ_v[None, :], axis=1)
            gz += 2.0 * np.sum(((ao_1[3] @ c_occ) * psi) * occ_v[None, :], axis=1)

        norm_g = np.sqrt(gx * gx + gy * gy + gz * gz)
        rdg_p = norm_g / (cf * np.maximum(rho_p, 1e-10) ** (4.0 / 3.0))
        if rho_cutoff > 0.0:
            rdg_p = np.where(rho_p > rho_cutoff, 100.0, rdg_p)
        rdg_flat[i : i + chunk] = rdg_p

    # Extract RDG isosurface (typically s = 0.5)
    grid_rdg = rdg_flat.reshape((c.nx, c.ny, c.nz))
    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(k) for k in range(mol.natm)]
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM

    vol_rdg = VolumetricData(
        title="Reduced Density Gradient (RDG)",
        comment="Non-Covalent Interactions (NCI)",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_rdg,
        is_orbital=False,
    )

    mesh = extract_isosurface(vol_rdg, isovalue=rdg_isovalue, color=(0.2, 0.8, 0.3))
    if mesh is None or len(mesh.vertices) == 0:
        return None

    # Evaluate exact sign(lambda_2)*rho at the mesh vertices using deriv=2
    verts_bohr = mesh.vertices * ANGSTROM_TO_BOHR
    nv = len(verts_bohr)
    slr = np.zeros(nv, dtype=np.float32)

    v_chunk = 1500
    for vi in range(0, nv, v_chunk):
        sub_v = verts_bohr[vi : vi + v_chunk]
        ao_2 = ni.eval_ao(mol, sub_v, deriv=2)
        sub_nv = len(sub_v)
        v_rho = np.zeros(sub_nv, dtype=np.float64)
        hess = np.zeros((sub_nv, 3, 3), dtype=np.float64)

        for c_occ, occ_v in channels:
            psi = ao_2[0] @ c_occ
            gx = ao_2[1] @ c_occ
            gy = ao_2[2] @ c_occ
            gz = ao_2[3] @ c_occ
            hxx = ao_2[4] @ c_occ
            hxy = ao_2[5] @ c_occ
            hxz = ao_2[6] @ c_occ
            hyy = ao_2[7] @ c_occ
            hyz = ao_2[8] @ c_occ
            hzz = ao_2[9] @ c_occ

            v_rho += np.sum((psi * psi) * occ_v[None, :], axis=1)
            hess[:, 0, 0] += 2.0 * np.sum((hxx * psi + gx * gx) * occ_v[None, :], axis=1)
            hess[:, 1, 1] += 2.0 * np.sum((hyy * psi + gy * gy) * occ_v[None, :], axis=1)
            hess[:, 2, 2] += 2.0 * np.sum((hzz * psi + gz * gz) * occ_v[None, :], axis=1)
            c_xy = 2.0 * np.sum((hxy * psi + gx * gy) * occ_v[None, :], axis=1)
            c_xz = 2.0 * np.sum((hxz * psi + gx * gz) * occ_v[None, :], axis=1)
            c_yz = 2.0 * np.sum((hyz * psi + gy * gz) * occ_v[None, :], axis=1)
            hess[:, 0, 1] += c_xy
            hess[:, 1, 0] += c_xy
            hess[:, 0, 2] += c_xz
            hess[:, 2, 0] += c_xz
            hess[:, 1, 2] += c_yz
            hess[:, 2, 1] += c_yz

        eig_v = np.linalg.eigvalsh(hess)
        lam2_v = eig_v[:, 1]
        slr[vi : vi + sub_nv] = (np.sign(lam2_v) * v_rho).astype(np.float32)

    # Multiwfn-style Blue (attractive) -> Green (vdW) -> Red (steric clash)
    norm_val = np.clip((slr - (-0.035)) / 0.07, 0.0, 1.0)
    cmap = LinearSegmentedColormap.from_list(
        "nci_bgr", [(0.0, 0.15, 0.95), (0.05, 0.80, 0.25), (0.95, 0.12, 0.12)]
    )
    rgba = cmap(norm_val)
    colors = rgba[:, :3].astype(np.float32)

    mesh.vertex_colors = colors
    mesh.surface_values = slr
    return mesh


def compute_molden_alie_mapped_density(
    molden_path: str,
    density_isovalue: float = 0.001,
    nx: int = 38,
    ny: int = 38,
    nz: int = 38,
    colormap_name: str = "Spectral_r",
) -> Optional[IsosurfaceMesh]:
    """
    Compute Average Local Ionization Energy (ALIE / I_bar(r)) mapped onto electron isodensity envelope.
    ALIE reveals sites of electrophilic and radical reactivity (surface minima indicate highest reactivity).
    """
    import contextlib
    import io

    try:
        import matplotlib as mpl
        from pyscf.tools import cubegen, molden
    except ImportError:
        return None

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None

    if not res:
        return None

    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None
    if len(res) < 3 or res[2] is None:
        return None
    mo_c_arr = np.asarray(res[2])
    if mo_c_arr.ndim < 2 or mo_c_arr.size == 0:
        return None

    mo_coeff = np.asarray(res[2])
    mo_occ = (
        np.asarray(res[3]) if len(res) > 3 and res[3] is not None else np.zeros(mo_coeff.shape[-1])
    )
    mo_energy = (
        np.asarray(res[1]) if len(res) > 1 and res[1] is not None else np.zeros(mo_coeff.shape[-1])
    )

    if mo_coeff.ndim == 3:
        c_mat = mo_coeff[0]
        occ_vec = mo_occ[0] if mo_occ.ndim == 2 else mo_occ
        e_vec = mo_energy[0] if mo_energy.ndim == 2 else mo_energy
    else:
        c_mat = mo_coeff
        occ_vec = mo_occ
        e_vec = mo_energy

    occ_idx = np.where(occ_vec > 0.05)[0]
    if len(occ_idx) == 0:
        return None

    occ_c = c_mat[:, occ_idx]
    occ_e = e_vec[occ_idx]
    occ_o = occ_vec[occ_idx]

    c = cubegen.Cube(mol, nx=nx, ny=ny, nz=nz, margin=3.2)
    coords = c.get_coords()
    ao_val = mol.eval_gto("GTOval", coords)
    dm = occ_c @ np.diag(occ_o) @ occ_c.T
    if ao_val is not None:
        rho_1d = np.einsum("pi,ij,pj->p", ao_val, dm, ao_val)
    else:
        chunk = _eval_ao_chunk_size(dm.shape[0])
        rho_1d = np.empty(len(coords), dtype=np.float64)
        for start in range(0, len(coords), chunk):
            end = start + chunk
            ao_chunk = mol.eval_gto("GTOval", coords[start:end])
            rho_1d[start:end] = np.sum((ao_chunk @ dm) * ao_chunk, axis=1)
    rho = rho_1d.reshape((c.nx, c.ny, c.nz)).astype(np.float32)

    step_x = (c.box[0] / max(1, c.nx - 1)) * BOHR_TO_ANGSTROM
    step_y = (c.box[1] / max(1, c.ny - 1)) * BOHR_TO_ANGSTROM
    step_z = (c.box[2] / max(1, c.nz - 1)) * BOHR_TO_ANGSTROM
    origin_ang = c.boxorig * BOHR_TO_ANGSTROM
    atom_coords_ang = mol.atom_coords() * BOHR_TO_ANGSTROM
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

    vol_dens = VolumetricData(
        title="Total Electron Density",
        comment="ALIE envelope",
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=c.nx,
        voxels_y=c.ny,
        voxels_z=c.nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=rho,
        is_orbital=False,
    )

    mesh = extract_isosurface(vol_dens, isovalue=density_isovalue, color=(0.7, 0.7, 0.7))
    if mesh is None or len(mesh.vertices) == 0:
        return None

    # Evaluate ALIE at the mesh vertices
    verts_bohr = mesh.vertices * ANGSTROM_TO_BOHR
    ao_v = mol.eval_gto("GTOval", verts_bohr)
    rho_v = np.einsum("pi,ij,pj->p", ao_v, dm, ao_v)

    mo_vals = ao_v @ occ_c  # shape (n_verts, n_occ)
    # ALIE = sum_i (occ_i * |phi_i(r)|^2 * (-epsilon_i)) / rho(r)
    num = np.sum((mo_vals**2) * occ_o[None, :] * (-occ_e[None, :]), axis=1)
    alie_verts = (num / np.maximum(rho_v, 1e-8)) * 27.211386  # convert a.u. to eV

    # Normalize across 5th to 95th percentiles for vibrant contrast
    p_min = float(np.percentile(alie_verts, 3))
    p_max = float(np.percentile(alie_verts, 97))
    denom = max(1e-4, p_max - p_min)
    norm_val = np.clip((alie_verts - p_min) / denom, 0.0, 1.0)

    cmap = mpl.colormaps.get(colormap_name, mpl.colormaps["Spectral_r"])
    rgba = cmap(norm_val)
    mesh.vertex_colors = rgba[:, :3].astype(np.float32)
    mesh.surface_values = alie_verts

    # Find ALIE minima (reactive sites)
    if len(mesh.faces) > 0:
        n_v = len(mesh.vertices)
        neighbors = [set() for _ in range(n_v)]
        for f in mesh.faces:
            neighbors[f[0]].add(f[1])
            neighbors[f[0]].add(f[2])
            neighbors[f[1]].add(f[0])
            neighbors[f[1]].add(f[2])
            neighbors[f[2]].add(f[0])
            neighbors[f[2]].add(f[1])

        extrema = []
        for vi in range(n_v):
            nbrs = neighbors[vi]
            if not nbrs:
                continue
            v_val = alie_verts[vi]
            if all(v_val <= alie_verts[nb] for nb in nbrs):
                extrema.append(
                    {
                        "type": "min",
                        "pos": mesh.vertices[vi],
                        "val": float(v_val),
                        "label": f"ALIE min: {v_val:.2f} eV",
                    }
                )
        # Prune
        pruned = []
        for cand in sorted(extrema, key=lambda x: x["val"]):
            if not any(np.linalg.norm(cand["pos"] - p["pos"]) < 1.0 for p in pruned):
                pruned.append(cand)
        mesh.extrema_points = pruned

    return mesh


def compute_molden_orbital_decomposition(
    molden_path: str,
    orbital_index: int,
) -> List[Dict[str, Any]]:
    """
    Compute atomic orbital decomposition (% contribution per atom) for a molecular orbital.
    Uses Mulliken-type AO projection (C_mu,i * (S * C_i)_mu).
    """
    import contextlib
    import io

    try:
        from pyscf.tools import molden
    except ImportError:
        return []

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return []

    if not res:
        return []

    mol = res[0]
    mo_coeff = np.asarray(res[2])
    if mo_coeff.ndim == 3:
        n_spin, _nao, nmo = mo_coeff.shape
        if orbital_index >= n_spin * nmo:
            return []
        spin_idx = orbital_index // nmo
        orb_in_spin = orbital_index % nmo
        c_mat = mo_coeff[spin_idx]
    else:
        c_mat = mo_coeff
        orb_in_spin = orbital_index
        if orb_in_spin >= c_mat.shape[1]:
            return []

    s_mat = mol.intor("int1e_ovlp")
    c_i = c_mat[:, orb_in_spin]
    sc_i = s_mat @ c_i
    ao_pop = c_i * sc_i  # sum(ao_pop) == 1.0 for normalized MO

    # Group populations by atom
    atom_pops = np.zeros(mol.natm, dtype=np.float64)
    ao_labels = mol.ao_labels(fmt=False)
    for mu, (atm_id, sym, bas_name, ang) in enumerate(ao_labels):
        atom_pops[atm_id] += ao_pop[mu]

    results = []
    for atm_id in range(mol.natm):
        pct = float(atom_pops[atm_id] * 100.0)
        sym_raw = mol.atom_symbol(atm_id)
        # Strip any appended index in atom_symbol (e.g. 'C1' -> 'C')
        sym_clean = "".join([ch for ch in sym_raw if ch.isalpha()])
        results.append(
            {
                "atom_idx": atm_id,
                "symbol": sym_clean or sym_raw,
                "percentage": pct,
            }
        )
    return sorted(results, key=lambda x: abs(x["percentage"]), reverse=True)


def _compute_chelpg_v_elec_fallback(
    mol: Any,
    c_channels: List[np.ndarray],
    occ_channels: List[np.ndarray],
    pts: np.ndarray,
    n_elec: float,
) -> np.ndarray:
    """Evaluate electronic electrostatic potential at CHELPG grid points using a pure-NumPy Becke quadrature."""
    xyz_bohr = mol.atom_coords()
    znuc = mol.atom_charges().astype(np.float64)
    natm = len(znuc)

    n_rad, n_ang = 40, 86
    k = np.arange(1, n_rad + 1, dtype=np.float64)
    theta = k * np.pi / (n_rad + 1.0)
    x_rad = np.cos(theta)
    r_scale = np.where(znuc == 1, 0.5, np.where(znuc <= 10, 0.8, 1.2))

    idx = np.arange(n_ang, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_ang)
    ga = np.pi * (1.0 + 5.0**0.5) * idx
    ang_xyz = np.column_stack([np.sin(phi) * np.cos(ga), np.sin(phi) * np.sin(ga), np.cos(phi)])
    ang_w = np.full(n_ang, 4.0 * np.pi / n_ang, dtype=np.float64)

    q_pts_list, q_w_list = [], []
    rij = np.linalg.norm(xyz_bohr[:, None, :] - xyz_bohr[None, :, :], axis=2)
    np.fill_diagonal(rij, 1.0)
    for a in range(natm):
        rm = r_scale[a]
        r_a = rm * (1.0 + x_rad) / (1.0 - x_rad)
        w_rad = (np.pi / (n_rad + 1.0)) * np.sin(theta) * (2.0 * rm / (1.0 - x_rad) ** 2) * (r_a**2)
        pts_a = (xyz_bohr[a][None, None, :] + r_a[:, None, None] * ang_xyz[None, :, :]).reshape(
            -1, 3
        )
        w_a = (w_rad[:, None] * ang_w[None, :]).ravel()
        d = np.linalg.norm(pts_a[:, None, :] - xyz_bohr[None, :, :], axis=2)
        p_mat = np.ones((len(pts_a), natm), dtype=np.float64)
        for i in range(natm):
            for j in range(i + 1, natm):
                mu = (d[:, i] - d[:, j]) / rij[i, j]
                f = mu
                for _ in range(3):
                    f = 1.5 * f - 0.5 * f * f * f
                s_ij = 0.5 * (1.0 - f)
                p_mat[:, i] *= s_ij
                p_mat[:, j] *= 1.0 - s_ij
        becke_w = p_mat[:, a] / np.maximum(p_mat.sum(axis=1), 1e-30)
        mask = becke_w > 1e-10
        q_pts_list.append(pts_a[mask])
        q_w_list.append(w_a[mask] * becke_w[mask])

    q_pts = np.vstack(q_pts_list)
    q_w = np.concatenate(q_w_list)

    eval_mode = "GTOval_cart" if getattr(mol, "cart", False) else "GTOval_sph"
    rho = np.zeros(len(q_pts), dtype=np.float64)
    for i in range(0, len(q_pts), 2048):
        ao = mol.eval_gto(eval_mode, q_pts[i : i + 2048])
        blk_rho = np.zeros(len(ao), dtype=np.float64)
        for c, occ in zip(c_channels, occ_channels):
            occ_mask = occ > 1e-8
            if np.any(occ_mask):
                mo_v = ao @ c[:, occ_mask]
                blk_rho += np.einsum("gi,i->g", mo_v * mo_v, occ[occ_mask])
        rho[i : i + 2048] = blk_rho

    q_chg = q_w * rho
    sig = q_chg > 1e-8
    q_pts_s = q_pts[sig]
    q_chg_s = q_chg[sig]
    q_sum = float(q_chg_s.sum())
    if n_elec > 0.0 and q_sum > 0.0:
        q_chg_s = q_chg_s * (n_elec / q_sum)

    v_elec = np.empty(len(pts), dtype=np.float64)
    q2 = np.sum(q_pts_s**2, axis=1)[None, :]
    for i in range(0, len(pts), 512):
        p_blk = pts[i : i + 512]
        p2 = np.sum(p_blk**2, axis=1)[:, None]
        d2 = np.maximum(p2 + q2 - 2.0 * (p_blk @ q_pts_s.T), 1e-8)
        v_elec[i : i + 512] = (1.0 / np.sqrt(d2)) @ q_chg_s
    return v_elec


def compute_molden_chelpg_charges(
    molden_path: str,
    spacing_angstrom: float = 0.45,
    extension_angstrom: float = 2.8,
) -> Tuple[Optional[np.ndarray], float]:
    """
    Compute rigorous CHELPG atomic partial charges directly from a Molden file.
    Uses standard Breneman-Wiberg vdW exclusion radii and PySCF electrostatic integrals
    (with pure-NumPy Becke-quadrature fallback when PySCF is not installed).
    Returns (charges_array, rmse).
    """
    import contextlib
    import io

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = _load_pyscf_molden(molden_path)
    except Exception:
        return None, 0.0

    if not res:
        return None, 0.0

    mol = res[0]
    if not getattr(mol, "_basis", None) or mol.natm == 0:
        return None, 0.0
    if len(res) < 3 or res[2] is None:
        return None, 0.0
    raw_c = res[2]
    raw_occ = res[3] if len(res) > 3 and res[3] is not None else None
    if isinstance(raw_c, (tuple, list)) and len(raw_c) == 2:
        c_channels = [
            np.asarray(raw_c[0], dtype=np.float64),
            np.asarray(raw_c[1], dtype=np.float64),
        ]
        if isinstance(raw_occ, (tuple, list)) and len(raw_occ) == 2:
            occ_channels = [
                np.asarray(raw_occ[0], dtype=np.float64),
                np.asarray(raw_occ[1], dtype=np.float64),
            ]
        elif raw_occ is not None:
            occ_arr = np.asarray(raw_occ, dtype=np.float64)
            occ_channels = [occ_arr[0], occ_arr[1]] if occ_arr.ndim == 2 else [occ_arr, occ_arr]
        else:
            occ_channels = [np.zeros(c.shape[1], dtype=np.float64) for c in c_channels]
    else:
        mo_coeff = np.asarray(raw_c, dtype=np.float64)
        if mo_coeff.ndim == 3:
            c_channels = [mo_coeff[0], mo_coeff[1]]
            occ_arr = (
                np.asarray(raw_occ, dtype=np.float64)
                if raw_occ is not None
                else np.zeros((2, mo_coeff.shape[-1]), dtype=np.float64)
            )
            occ_channels = [occ_arr[0], occ_arr[1]] if occ_arr.ndim == 2 else [occ_arr, occ_arr]
        elif mo_coeff.ndim == 2:
            c_channels = [mo_coeff]
            occ_arr = (
                np.asarray(raw_occ, dtype=np.float64)
                if raw_occ is not None
                else np.zeros(mo_coeff.shape[1], dtype=np.float64)
            )
            occ_channels = [occ_arr]
        else:
            return None, 0.0

    if any(c.ndim != 2 or c.size == 0 for c in c_channels):
        return None, 0.0

    dm = sum(c @ np.diag(occ) @ c.T for c, occ in zip(c_channels, occ_channels))
    n_elec = float(sum(np.sum(occ) for occ in occ_channels))

    # Breneman & Wiberg (1990) CHELPG vdW radii (Angstrom)
    chelpg_radii = {
        1: 1.45,
        2: 1.45,
        3: 1.50,
        4: 1.50,
        5: 1.50,
        6: 1.50,
        7: 1.70,
        8: 1.70,
        9: 1.50,
        10: 1.70,
        11: 2.00,
        12: 2.00,
        13: 2.00,
        14: 2.10,
        15: 1.85,
        16: 1.80,
        17: 1.80,
        18: 2.00,
    }

    xyz_bohr = mol.atom_coords()
    znuc = mol.atom_charges().astype(np.float64)
    radii_bohr = np.array([chelpg_radii.get(int(z), 1.70) * ANGSTROM_TO_BOHR for z in znuc])

    box_lo = xyz_bohr.min(axis=0) - (radii_bohr.max() + extension_angstrom * ANGSTROM_TO_BOHR)
    box_hi = xyz_bohr.max(axis=0) + (radii_bohr.max() + extension_angstrom * ANGSTROM_TO_BOHR)
    step = spacing_angstrom * ANGSTROM_TO_BOHR

    grid_x = np.arange(box_lo[0], box_hi[0], step)
    grid_y = np.arange(box_lo[1], box_hi[1], step)
    grid_z = np.arange(box_lo[2], box_hi[2], step)

    X, Y, Z = np.meshgrid(grid_x, grid_y, grid_z, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    dists = np.linalg.norm(pts[:, None, :] - xyz_bohr[None, :, :], axis=2)
    outside_vdw = np.all(dists >= radii_bohr[None, :], axis=1)
    inside_ext = np.any(
        dists <= (radii_bohr + extension_angstrom * ANGSTROM_TO_BOHR)[None, :], axis=1
    )
    pts = pts[outside_vdw & inside_ext]

    if len(pts) == 0:
        return None, 0.0

    # Potential of electrons on grid points (PySCF exact integrals or pure-NumPy Becke quadrature fallback)
    if hasattr(mol, "intor"):
        bytes_per_pt = max(1, mol.nao * mol.nao * 8)
        chunk = max(32, min(4000, (64 * 1024 * 1024) // bytes_per_pt))
        v_elec = np.empty(len(pts), dtype=np.float64)
        for i in range(0, len(pts), chunk):
            ints = mol.intor("int1e_grids", grids=pts[i : i + chunk])
            v_elec[i : i + chunk] = np.einsum("gij,ij->g", ints, dm)
    else:
        v_elec = _compute_chelpg_v_elec_fallback(mol, c_channels, occ_channels, pts, n_elec)

    r = np.linalg.norm(pts[:, None, :] - xyz_bohr[None, :, :], axis=2)
    v_total = (znuc[None, :] / np.maximum(r, 1e-8)).sum(axis=1) - v_elec

    # Least squares atomic charge fit with Lagrange multiplier constraint sum(q) = total_charge
    n = len(xyz_bohr)
    a = 1.0 / np.maximum(r, 1e-8)
    m_mat = np.zeros((n + 1, n + 1))
    m_mat[:n, :n] = a.T @ a
    m_mat[:n, n] = 1.0
    m_mat[n, :n] = 1.0

    tot_charge = float(znuc.sum() - n_elec) if n_elec > 0.0 else float(znuc.sum() - mol.nelectron)
    rhs = np.concatenate([a.T @ v_total, [tot_charge]])
    try:
        q = np.linalg.solve(m_mat, rhs)[:n]
    except np.linalg.LinAlgError:
        q = np.linalg.lstsq(m_mat, rhs, rcond=None)[0][:n]
    rmse = float(np.sqrt(np.mean((a @ q - v_total) ** 2)))

    return q, rmse
