"""
Volumetric data structures, Gaussian Cube (.cube) / Molden (.molden) I/O, and grid algebra.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .elements import ELEMENT_DATA

BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM

log = logging.getLogger(__name__)


@dataclass
class VolumetricData:
    title: str
    comment: str
    symbols: List[str]
    atom_coords: np.ndarray  # in Angstroms, shape: (n_atoms, 3)
    origin: np.ndarray  # in Angstroms, shape: (3,)
    voxels_x: int
    voxels_y: int
    voxels_z: int
    step_x: np.ndarray  # in Angstroms, shape: (3,)
    step_y: np.ndarray  # in Angstroms, shape: (3,)
    step_z: np.ndarray  # in Angstroms, shape: (3,)
    grid_data: np.ndarray  # 3D array of shape (voxels_x, voxels_y, voxels_z)
    is_orbital: bool = True
    orbital_index: Optional[int] = None


@dataclass
class MoldenMO:
    sym: str
    energy: float
    spin: str
    occupancy: float
    coefficients: Dict[int, float]  # 1-based index to coeff


@dataclass
class MoldenFileData:
    title: str
    symbols: List[str]
    coords: np.ndarray  # in Angstroms
    orbitals: List[MoldenMO]
    frequencies: Optional[List[float]] = None
    vibrations: Optional[Any] = None


@dataclass
class IsosurfaceMesh:
    isovalue: float
    vertices: np.ndarray  # shape: (n_verts, 3) in Angstroms
    normals: np.ndarray  # shape: (n_verts, 3) normalized
    faces: np.ndarray  # shape: (n_faces, 3) uint32
    color: Tuple[float, float, float]  # (R, G, B) in [0, 1]
    vertex_colors: Optional[np.ndarray] = None  # shape: (n_verts, 3) or (n_verts, 4) in [0, 1]
    surface_values: Optional[np.ndarray] = (
        None  # Raw scalar property values at vertices (e.g. ESP a.u., ALIE eV)
    )
    extrema_points: Optional[List[Dict[str, Any]]] = (
        None  # Local surface extrema [{"type": "min"|"max", "pos": [x,y,z], "val": float, "label": str}]
    )
    esp_range: Optional[Tuple[float, float]] = (
        None  # (min_v, max_v) potential mapping range in a.u.
    )
    colormap_name: str = "bwr_r"
    colorbar_title: str = "ESP Heatmap (a.u.)"


def parse_cube_file(path: str) -> VolumetricData:
    """Parse standard Gaussian volumetric .cube file into 3D grid and molecular coordinates."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = [f.readline() for _ in range(6)]
        if any(ln == "" for ln in header):
            raise ValueError(f"File {path} is too short to be a valid Gaussian .cube file.")

        title = header[0].strip()
        comment = header[1].strip()

        toks3 = header[2].split()
        n_atoms_raw = int(toks3[0])
        n_atoms = abs(n_atoms_raw)
        has_mo_header = n_atoms_raw < 0

        origin_bohr = np.array([float(toks3[1]), float(toks3[2]), float(toks3[3])], dtype=np.float64)
        origin_ang = origin_bohr * BOHR_TO_ANGSTROM

        toks4 = header[3].split()
        nx_raw = int(toks4[0])
        nx = abs(nx_raw)
        scale_x = 1.0 if nx_raw < 0 else BOHR_TO_ANGSTROM
        step_x = (
            np.array([float(toks4[1]), float(toks4[2]), float(toks4[3])], dtype=np.float64)
            * scale_x
        )

        toks5 = header[4].split()
        ny_raw = int(toks5[0])
        ny = abs(ny_raw)
        scale_y = 1.0 if ny_raw < 0 else BOHR_TO_ANGSTROM
        step_y = (
            np.array([float(toks5[1]), float(toks5[2]), float(toks5[3])], dtype=np.float64)
            * scale_y
        )

        toks6 = header[5].split()
        nz_raw = int(toks6[0])
        nz = abs(nz_raw)
        scale_z = 1.0 if nz_raw < 0 else BOHR_TO_ANGSTROM
        step_z = (
            np.array([float(toks6[1]), float(toks6[2]), float(toks6[3])], dtype=np.float64)
            * scale_z
        )

        atomic_num_to_sym = {
            d["atomic_number"]: s for s, d in ELEMENT_DATA.items() if "atomic_number" in d
        }
        symbols = []
        atom_coords_ang = np.empty((n_atoms, 3), dtype=np.float64)

        for i in range(n_atoms):
            parts = f.readline().split()
            at_num = int(parts[0])
            sym = atomic_num_to_sym.get(at_num, f"X{at_num}")
            symbols.append(sym)
            atom_coords_ang[i, 0] = float(parts[2]) * BOHR_TO_ANGSTROM
            atom_coords_ang[i, 1] = float(parts[3]) * BOHR_TO_ANGSTROM
            atom_coords_ang[i, 2] = float(parts[4]) * BOHR_TO_ANGSTROM

        mo_index = None
        if has_mo_header:
            mo_line = f.readline()
            mo_parts = mo_line.split()
            if mo_parts:
                try:
                    mo_index = int(mo_parts[1]) if len(mo_parts) > 1 else int(mo_parts[0])
                except ValueError:
                    pass

        body = f.read()

    total_voxels = nx * ny * nz
    try:
        arr = np.fromstring(body, dtype=np.float32, sep=" ")
    except ValueError:
        arr = np.empty(0, dtype=np.float32)
    if arr.size < total_voxels and ("D" in body or "d" in body):
        arr = np.fromstring(body.replace("D", "E").replace("d", "e"), dtype=np.float32, sep=" ")

    if arr.size < total_voxels:
        raise ValueError(
            f"Expected {total_voxels} grid data points in cube file, but found only {arr.size}."
        )

    grid_arr = arr[:total_voxels].reshape((nx, ny, nz))

    return VolumetricData(
        title=title,
        comment=comment,
        symbols=symbols,
        atom_coords=atom_coords_ang,
        origin=origin_ang,
        voxels_x=nx,
        voxels_y=ny,
        voxels_z=nz,
        step_x=step_x,
        step_y=step_y,
        step_z=step_z,
        grid_data=grid_arr,
        is_orbital=(
            mo_index is not None
            or "MO" in comment.upper()
            or "ORBITAL" in comment.upper()
            or np.min(grid_arr) < -1e-4
        ),
        orbital_index=mo_index,
    )


def write_cube_file(path: str, vol_data: VolumetricData):
    """Write VolumetricData back to a standard Gaussian .cube file format."""
    n_atoms = len(vol_data.symbols)
    origin_bohr = vol_data.origin * ANGSTROM_TO_BOHR
    step_x_bohr = vol_data.step_x * ANGSTROM_TO_BOHR
    step_y_bohr = vol_data.step_y * ANGSTROM_TO_BOHR
    step_z_bohr = vol_data.step_z * ANGSTROM_TO_BOHR

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{vol_data.title or 'Generated by AgyMol'}\n")
        f.write(f"{vol_data.comment or 'Cube Grid Output'}\n")
        f.write(f"{n_atoms:5d}{origin_bohr[0]:12.6f}{origin_bohr[1]:12.6f}{origin_bohr[2]:12.6f}\n")
        f.write(
            f"{vol_data.voxels_x:5d}{step_x_bohr[0]:12.6f}{step_x_bohr[1]:12.6f}{step_x_bohr[2]:12.6f}\n"
        )
        f.write(
            f"{vol_data.voxels_y:5d}{step_y_bohr[0]:12.6f}{step_y_bohr[1]:12.6f}{step_y_bohr[2]:12.6f}\n"
        )
        f.write(
            f"{vol_data.voxels_z:5d}{step_z_bohr[0]:12.6f}{step_z_bohr[1]:12.6f}{step_z_bohr[2]:12.6f}\n"
        )

        for s, c_ang in zip(vol_data.symbols, vol_data.atom_coords):
            at_num = ELEMENT_DATA.get(s, {}).get("atomic_number", 1)
            c_bohr = c_ang * ANGSTROM_TO_BOHR
            f.write(
                f"{at_num:5d}{float(at_num):12.6f}{c_bohr[0]:12.6f}{c_bohr[1]:12.6f}{c_bohr[2]:12.6f}\n"
            )

        # Flat array written with 6 numbers per line via vectorized np.savetxt
        flat = np.asarray(vol_data.grid_data, dtype=np.float64).ravel()
        full_rows = (flat.size // 6) * 6
        if full_rows:
            np.savetxt(f, flat[:full_rows].reshape(-1, 6), fmt="%13.5e", delimiter=" ")
        if full_rows < flat.size:
            f.write(" ".join(f"{v:13.5e}" for v in flat[full_rows:]) + "\n")


def compute_grid_difference(
    grid_a: VolumetricData, grid_b: VolumetricData, operation: str = "A - B"
) -> VolumetricData:
    """
    Perform volumetric grid arithmetic (Multiwfn style).
    Supports operations: 'A - B', 'A + B', 'A * B'.
    Validates dimensional compatibility.
    """
    if (
        grid_a.voxels_x != grid_b.voxels_x
        or grid_a.voxels_y != grid_b.voxels_y
        or grid_a.voxels_z != grid_b.voxels_z
    ):
        raise ValueError(
            f"Grid dimension mismatch: Grid A is ({grid_a.voxels_x}, {grid_a.voxels_y}, {grid_a.voxels_z}) "
            f"while Grid B is ({grid_b.voxels_x}, {grid_b.voxels_y}, {grid_b.voxels_z}). Grids must match exactly."
        )

    if operation == "A - B":
        res_data = grid_a.grid_data - grid_b.grid_data
        title = f"Difference Grid: ({grid_a.title}) - ({grid_b.title})"
    elif operation == "A + B":
        res_data = grid_a.grid_data + grid_b.grid_data
        title = f"Sum Grid: ({grid_a.title}) + ({grid_b.title})"
    elif operation == "A * B":
        res_data = grid_a.grid_data * grid_b.grid_data
        title = f"Product Grid: ({grid_a.title}) * ({grid_b.title})"
    else:
        raise ValueError(f"Unknown operation {operation}")

    return VolumetricData(
        title=title,
        comment=f"Operation {operation} computed with AgyMol",
        symbols=list(grid_a.symbols),
        atom_coords=np.array(grid_a.atom_coords, copy=True),
        origin=np.array(grid_a.origin, copy=True),
        voxels_x=grid_a.voxels_x,
        voxels_y=grid_a.voxels_y,
        voxels_z=grid_a.voxels_z,
        step_x=np.array(grid_a.step_x, copy=True),
        step_y=np.array(grid_a.step_y, copy=True),
        step_z=np.array(grid_a.step_z, copy=True),
        grid_data=res_data.astype(np.float32),
        is_orbital=(np.min(res_data) < -1e-5 and np.max(res_data) > 1e-5),
        orbital_index=None,
    )


def compute_grid_linear_combination(
    grids_and_coeffs: List[Tuple[VolumetricData, float]],
    mode: str = "linear",
) -> VolumetricData:
    """
    Combine N >= 2 volumetric grids with arbitrary scalar weights:
      - mode == 'linear': sum_i (c_i * grid_i)  (e.g. Δρ = ρ_AB - ρ_A - ρ_B)
      - mode == 'product': prod_i (c_i * grid_i)
    Validates exact dimensional compatibility across all grids.
    """
    if len(grids_and_coeffs) < 2:
        raise ValueError("At least 2 volumetric grids are required for grid arithmetic.")

    ref = grids_and_coeffs[0][0]
    ref_shape = (ref.voxels_x, ref.voxels_y, ref.voxels_z)
    for idx, (g, _c) in enumerate(grids_and_coeffs[1:], start=2):
        g_shape = (g.voxels_x, g.voxels_y, g.voxels_z)
        if g_shape != ref_shape:
            raise ValueError(
                f"Grid dimension mismatch: Grid 1 is {ref_shape} while Grid {idx} is {g_shape}. "
                "All grids must have identical voxel dimensions."
            )

    if mode == "product":
        res_data = np.ones_like(ref.grid_data, dtype=np.float64)
        terms = []
        for g, c in grids_and_coeffs:
            res_data *= float(c) * g.grid_data.astype(np.float64)
            terms.append(f"{c:g}*({g.title})")
        title = "Product: " + " * ".join(terms)
    elif mode == "linear":
        res_data = np.zeros_like(ref.grid_data, dtype=np.float64)
        terms = []
        for idx, (g, c) in enumerate(grids_and_coeffs):
            cf = float(c)
            res_data += cf * g.grid_data.astype(np.float64)
            if idx == 0:
                terms.append(f"{cf:g}*({g.title})")
            else:
                sign = "+" if cf >= 0 else "-"
                terms.append(f"{sign} {abs(cf):g}*({g.title})")
        title = "Linear Combination: " + " ".join(terms)
    else:
        raise ValueError(f"Unknown multi-grid mode: {mode}")

    return VolumetricData(
        title=title,
        comment=f"Multi-grid {mode} ({len(grids_and_coeffs)} cubes) computed with AgyMol",
        symbols=list(ref.symbols),
        atom_coords=np.array(ref.atom_coords, copy=True),
        origin=np.array(ref.origin, copy=True),
        voxels_x=ref.voxels_x,
        voxels_y=ref.voxels_y,
        voxels_z=ref.voxels_z,
        step_x=np.array(ref.step_x, copy=True),
        step_y=np.array(ref.step_y, copy=True),
        step_z=np.array(ref.step_z, copy=True),
        grid_data=res_data.astype(np.float32),
        is_orbital=(float(np.min(res_data)) < -1e-5 and float(np.max(res_data)) > 1e-5),
        orbital_index=None,
    )


def convert_gbw_to_molden_if_possible(gbw_path: str) -> Optional[str]:
    """Convert an ORCA binary wavefunction (.gbw) file to .molden.input / .molden using orca_2mkl if available."""
    import shutil
    import subprocess

    if not gbw_path or not os.path.isfile(gbw_path):
        return None
    stem = os.path.splitext(os.path.abspath(gbw_path))[0]
    molden_inp = f"{stem}.molden.input"
    molden_std = f"{stem}.molden"
    gbw_mtime = os.path.getmtime(gbw_path)
    for cand in (molden_inp, molden_std):
        if os.path.isfile(cand) and os.path.getmtime(cand) >= gbw_mtime - 2.0:
            return cand

    orca_2mkl = shutil.which("orca_2mkl")
    if not orca_2mkl:
        try:
            from .qm_detect import detect_qm_executable

            info = detect_qm_executable("orca")
            if info.found and info.resolved_path:
                cand_2mkl = os.path.join(os.path.dirname(info.resolved_path), "orca_2mkl")
                if os.path.isfile(cand_2mkl):
                    orca_2mkl = cand_2mkl
        except Exception:
            logging.getLogger(__name__).debug("Ignored exception", exc_info=True)
    if not orca_2mkl:
        return None

    try:
        subprocess.run(
            [orca_2mkl, os.path.basename(stem), "-molden"],
            cwd=os.path.dirname(stem),
            capture_output=True,
            timeout=30,
        )
        if os.path.isfile(molden_inp):
            if not os.path.isfile(molden_std):
                try:
                    shutil.copy2(molden_inp, molden_std)
                except OSError:
                    pass
            return molden_inp
        if os.path.isfile(molden_std):
            return molden_std
    except Exception as e:
        log.debug("orca_2mkl conversion failed for %s: %s", gbw_path, e)
    return None


def parse_molden_file(path: str) -> MoldenFileData:
    """Parse standard .molden / .molf format file containing geometry, orbitals and frequencies."""
    # Automatic conversion if ORCA binary wavefunction (.gbw) is passed
    if path.lower().endswith(".gbw"):
        conv_gbw = convert_gbw_to_molden_if_possible(path)
        if conv_gbw and os.path.isfile(conv_gbw):
            path = conv_gbw
    # Automatic conversion if Gaussian FCHK file is passed
    if path.lower().endswith((".fchk", ".fch")):
        stem = os.path.splitext(os.path.abspath(path))[0]
        cand_m = f"{stem}.fchk.molden"
        if not (
            os.path.isfile(cand_m) and os.path.getmtime(cand_m) >= os.path.getmtime(path) - 2.0
        ):
            try:
                import cclib

                p_cclib = cclib.io.ccopen(path)
                data_cclib = p_cclib.parse()
                if data_cclib is not None:
                    m_str = cclib.io.moldenwriter.MOLDEN(data_cclib).generate_repr()
                    if m_str and len(m_str) > 50:
                        with open(cand_m, "w", encoding="utf-8") as f_fchk:
                            f_fchk.write(m_str)
            except Exception as e_fchk:
                log.debug(
                    "Auto-generation of Molden from FCHK in parse_molden_file skipped: %s", e_fchk
                )
        if os.path.isfile(cand_m):
            path = cand_m

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    lines = content.splitlines()
    title = "Molden File"
    symbols = []
    coords_list = []
    orbitals = []
    freqs = []
    fr_coords_list = []
    norm_coords_list = []
    ir_ints = []

    current_section = None
    atom_units = "AU"  # default atomic units (Bohr)
    fr_units = "AU"

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        if line.startswith("[") and "]" in line:
            sec_name = line.split("]")[0].strip("[").strip().upper()
            current_section = sec_name
            if "ATOMS" in sec_name:
                if "(AU)" in line.upper() or "AU" in line.upper():
                    atom_units = "AU"
                elif "(ANGS)" in line.upper() or "ANG" in line.upper():
                    atom_units = "ANGS"
            elif "FR-COORD" in sec_name:
                fr_units = "ANGS" if "ANG" in line.upper() else "AU"
            i += 1
            continue

        if current_section == "TITLE":
            title = line
        elif current_section and "ATOMS" in current_section:
            toks = line.split()
            if len(toks) >= 6:
                # Format: AtomName AtomIndex AtomicNumber X Y Z
                sym = toks[0]
                # Normalize symbol if it contains numbers like C1 -> C
                clean_sym = "".join([c for c in sym if c.isalpha()]).capitalize() or sym
                x, y, z = float(toks[3]), float(toks[4]), float(toks[5])
                scale = BOHR_TO_ANGSTROM if atom_units == "AU" else 1.0
                symbols.append(clean_sym)
                coords_list.append([x * scale, y * scale, z * scale])
        elif current_section and "FREQ" in current_section:
            try:
                freqs.append(float(line.split()[0]))
            except ValueError:
                pass
        elif current_section and "FR-COORD" in current_section:
            toks = line.split()
            if len(toks) >= 4:
                try:
                    sym = "".join([c for c in toks[0] if c.isalpha()]).capitalize() or toks[0]
                    scale = BOHR_TO_ANGSTROM if fr_units == "AU" else 1.0
                    x, y, z = float(toks[1]) * scale, float(toks[2]) * scale, float(toks[3]) * scale
                    fr_coords_list.append((sym, [x, y, z]))
                except ValueError:
                    pass
        elif current_section and "FR-NORM-COORD" in current_section:
            if line.lower().startswith("vibration"):
                norm_coords_list.append([])
            else:
                toks = line.split()
                if len(toks) >= 3 and norm_coords_list:
                    try:
                        norm_coords_list[-1].append(
                            [float(toks[0]), float(toks[1]), float(toks[2])]
                        )
                    except ValueError:
                        pass
        elif current_section and "INT" in current_section:
            try:
                ir_ints.append(float(line.split()[0]))
            except ValueError:
                pass
        elif current_section == "MO":
            if "=" in line:
                key_part, val_part = line.split("=", 1)
                key_up = key_part.strip().upper()
                val_str = val_part.strip()
            else:
                key_up, val_str = "", ""

            if key_up in ("SYM", "ENE"):
                # Start a new orbital block
                sym_val = val_str if key_up == "SYM" else "1a"
                try:
                    init_ene = (
                        float(val_str.replace("D", "E").replace("d", "e"))
                        if key_up == "ENE"
                        else 0.0
                    )
                except ValueError:
                    init_ene = 0.0
                seen_ene = key_up == "ENE"
                seen_sym = key_up == "SYM"
                seen_coeff = False
                mo = MoldenMO(
                    sym=sym_val, energy=init_ene, spin="Alpha", occupancy=0.0, coefficients={}
                )
                i += 1
                while i < len(lines):
                    sub = lines[i].strip()
                    if not sub:
                        i += 1
                        continue
                    if sub.startswith("["):
                        i -= 1
                        break
                    if "=" in sub:
                        s_key, s_val = sub.split("=", 1)
                        s_key_up = s_key.strip().upper()
                        s_val_str = s_val.strip()
                    else:
                        s_key_up, s_val_str = "", ""

                    if s_key_up == "SYM":
                        if seen_sym or seen_coeff:
                            i -= 1
                            break
                        mo.sym = s_val_str or mo.sym
                        seen_sym = True
                    elif s_key_up == "ENE":
                        if seen_ene or seen_coeff:
                            i -= 1
                            break
                        try:
                            mo.energy = float(s_val_str.replace("D", "E").replace("d", "e"))
                        except ValueError:
                            pass
                        seen_ene = True
                    elif s_key_up == "SPIN":
                        mo.spin = s_val_str
                    elif s_key_up.startswith("OCC"):
                        try:
                            mo.occupancy = float(s_val_str.replace("D", "E").replace("d", "e"))
                        except ValueError:
                            pass
                    else:
                        # Coefficient line: AO_Index Value
                        ctoks = sub.replace("D", "E").replace("d", "e").split()
                        if len(ctoks) >= 2:
                            try:
                                mo.coefficients[int(ctoks[0])] = float(ctoks[1])
                                seen_coeff = True
                            except ValueError:
                                pass
                    i += 1
                orbitals.append(mo)
        i += 1

    if not symbols and fr_coords_list:
        symbols = [s for s, _ in fr_coords_list]
        coords_list = [c for _, c in fr_coords_list]

    coords = np.array(coords_list, dtype=np.float64) if coords_list else np.empty((0, 3))
    vib_obj = None
    if freqs and norm_coords_list and len(symbols) > 0:
        try:
            from .vibrations import VibrationalAnalysis

            n_atoms = len(symbols)
            valid_freqs = []
            valid_disps = []
            valid_irs = []
            for idx_f, (f_val, disp_rows) in enumerate(zip(freqs, norm_coords_list)):
                if len(disp_rows) == n_atoms and abs(f_val) > 5.0:
                    valid_freqs.append(f_val)
                    valid_disps.append(np.array(disp_rows, dtype=np.float64))
                    if idx_f < len(ir_ints):
                        valid_irs.append(ir_ints[idx_f])
            if valid_freqs and valid_disps:
                vib_obj = VibrationalAnalysis(
                    frequencies=valid_freqs,
                    displacements=np.array(valid_disps, dtype=np.float64),
                    symbols=symbols,
                    base_coords=coords,
                    source="Molden Frequency File",
                    ir_intensities=valid_irs if len(valid_irs) == len(valid_freqs) else None,
                )
        except Exception:
            log.debug("Ignored non-fatal exception", exc_info=True)

    return MoldenFileData(
        title=title,
        symbols=symbols,
        coords=coords,
        orbitals=orbitals,
        frequencies=freqs if freqs else None,
        vibrations=vib_obj,
    )
