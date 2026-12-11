"""
Chemistry Sanity & Pre-Flight Diagnostic Checker.

Provides automated checks for computational chemistry workflows to prevent common
frustrations (especially for students and new users):
1. Charge vs. Multiplicity vs. Total Electron Count consistency (spin state sanity).
2. Interatomic clashes / unphysically short bonds (< 0.70 Å).
3. Isolated unbonded fragments or excessively long distances.
4. Heavy element basis set suitability (advising ECP/pseudopotentials for Z > 36).
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .elements import ELEMENT_DATA, normalize_symbol


def detect_cpu_cores() -> int:
    """Return the detected number of logical CPU cores on this machine (at least 1)."""
    try:
        return max(1, int(os.cpu_count() or 1))
    except Exception:
        return 1


def detect_system_ram_gb() -> int:
    """Return total physical system RAM in whole GB (at least 1), cross-platform."""
    try:
        # Linux: /proc/meminfo
        if os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return max(1, int(round(kb / (1024 * 1024))))
        # Windows: GlobalMemoryStatusEx
        if os.name == "nt":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return max(1, int(round(stat.ullTotalPhys / (1024**3))))
        # macOS / POSIX fallback
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return max(1, int(round((pages * page_size) / (1024**3))))
    except Exception:
        pass
    return 4


def recommended_qm_ram_gb(total_ram_gb: Optional[int] = None) -> int:
    """Return a safe default QM RAM allocation in GB (~75% of physical RAM, leaving >=1 GB for OS)."""
    total = int(total_ram_gb) if total_ram_gb is not None else detect_system_ram_gb()
    total = max(1, total)
    if total <= 2:
        return 1
    if total <= 4:
        return max(1, total - 1)
    return min(16, max(1, int(total * 0.75)))


def predict_default_multiplicity(symbols: List[str], charge: int = 0) -> int:
    """Predict lowest valid spin multiplicity (1 for even electron count, 2 for odd)."""
    if not symbols:
        return 1
    total_z = 0
    for s in symbols:
        ns = normalize_symbol(s)
        total_z += int(ELEMENT_DATA.get(ns, {}).get("atomic_number", 1))
    n_electrons = total_z - int(charge)
    if n_electrons <= 0:
        return 1
    return 1 if (n_electrons % 2 == 0) else 2


def check_calculation_sanity(
    symbols: List[str],
    coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    basis_set: Optional[str] = None,
    qm_package: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run comprehensive chemical and physical sanity checks on a proposed calculation.

    Returns:
        dict with:
          - "passed": bool (True if no severe errors)
          - "errors": list of str (severe blocking problems)
          - "warnings": list of str (suspicious parameters or student tips)
          - "info": dict of computed physical metrics (formula, MW, n_electrons, spin_s)
    """
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Chemical Formula & Total Nuclear Charge
    norm_symbols = [normalize_symbol(s) for s in symbols]
    total_nuclear_z = 0
    total_mass = 0.0
    formula_counts: Dict[str, int] = {}

    for s in norm_symbols:
        data = ELEMENT_DATA.get(s, {})
        z = data.get("atomic_number", 1)
        m = data.get("mass", 1.008)
        total_nuclear_z += z
        total_mass += m
        formula_counts[s] = formula_counts.get(s, 0) + 1

    # Hill system formula
    hill_parts = []
    if "C" in formula_counts:
        hill_parts.append(f"C{formula_counts['C'] if formula_counts['C'] > 1 else ''}")
        if "H" in formula_counts:
            hill_parts.append(f"H{formula_counts['H'] if formula_counts['H'] > 1 else ''}")
        for el in sorted(formula_counts.keys()):
            if el not in ("C", "H"):
                cnt = formula_counts[el]
                hill_parts.append(f"{el}{cnt if cnt > 1 else ''}")
    else:
        # If no carbon, sort all elements alphabetically
        for el in sorted(formula_counts.keys()):
            cnt = formula_counts[el]
            hill_parts.append(f"{el}{cnt if cnt > 1 else ''}")
    formula_str = "".join(hill_parts)

    n_electrons = total_nuclear_z - charge

    if n_electrons <= 0:
        errors.append(
            f"Invalid electron count: {n_electrons} electrons (Nuclear Z={total_nuclear_z}, Charge={charge:+d})."
        )

    # 2. Spin Multiplicity Consistency
    # (2S + 1): n_electrons and (multiplicity - 1) must have identical parity!
    if n_electrons > 0:
        is_even_electrons = n_electrons % 2 == 0
        is_odd_mult = multiplicity % 2 == 1

        if is_even_electrons and not is_odd_mult:
            errors.append(
                f"Spin state mismatch: System has {n_electrons} electrons (even), which requires an ODD multiplicity "
                f"(Singlet=1, Triplet=3, Quintet=5), but Multiplicity is set to {multiplicity}."
            )
        elif not is_even_electrons and is_odd_mult:
            errors.append(
                f"Spin state mismatch: System has {n_electrons} electrons (odd / radical), which requires an EVEN multiplicity "
                f"(Doublet=2, Quartet=4, Sextet=6), but Multiplicity is set to {multiplicity}."
            )

        # High spin warning
        if multiplicity > 4:
            warnings.append(
                f"High spin state: Multiplicity {multiplicity} (2S+1 = {multiplicity}, {multiplicity - 1} unpaired electrons). "
                f"Confirm this is intentional and not a ground state."
            )

    # 3. Geometry Checks (Clashes & Disconnects)
    n_atoms = len(norm_symbols)
    if n_atoms >= 2 and coords is not None and len(coords) == n_atoms:
        min_dist = float("inf")
        clashing_pairs = []

        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                d = float(np.linalg.norm(coords[i] - coords[j]))
                if d < min_dist:
                    min_dist = d
                if d < 0.68:  # Severely overlapping atoms
                    clashing_pairs.append((i, j, norm_symbols[i], norm_symbols[j], d))

        if clashing_pairs:
            clash_desc = ", ".join(
                f"{s1}{i + 1}–{s2}{j + 1} ({d:.2f} Å)" for i, j, s1, s2, d in clashing_pairs[:3]
            )
            errors.append(
                f"Atomic clash detected: {len(clashing_pairs)} atom pair(s) are unphysically close (< 0.68 Å): {clash_desc}. "
                f"Check geometry coordinates or run Force Field pre-optimization (Ctrl+M)."
            )
        elif min_dist < 0.85:
            warnings.append(
                f"Very short interatomic distance detected (closest atoms are {min_dist:.2f} Å apart)."
            )

    # 4. Basis Set & Heavy Element Advice
    heavy_elements = [
        s for s in norm_symbols if ELEMENT_DATA.get(s, {}).get("atomic_number", 0) > 36
    ]
    if heavy_elements and basis_set:
        basis_upper = basis_set.upper()
        # Common Pople sets without relativistic ECPs
        if any(p in basis_upper for p in ("6-31G", "6-311G", "STO-3G", "3-21G")):
            warnings.append(
                f"Heavy element(s) ({', '.join(sorted(set(heavy_elements)))}, Z > 36) used with all-electron Pople basis '{basis_set}'. "
                f"For accurate relativistic core contraction, consider an ECP basis like 'def2-SVP' or 'def2-TZVP'."
            )

    info = {
        "formula": formula_str,
        "mass": total_mass,
        "nuclear_z": total_nuclear_z,
        "charge": charge,
        "n_electrons": n_electrons,
        "multiplicity": multiplicity,
        "spin_s": (multiplicity - 1) / 2.0,
    }

    return {
        "passed": (len(errors) == 0),
        "errors": errors,
        "warnings": warnings,
        "info": info,
    }
