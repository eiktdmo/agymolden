"""QM input/log loaders, companion file prompts, and trajectory playback/export for FileIOMixin."""

import logging
import os
from typing import List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .dialog_service import dialog_service
from .elements import ELEMENT_DATA, normalize_symbol
from .forcefield import (
    detect_bond_orders,
    detect_connectivity,
)
from .topology import (
    norm_bond,
)
from .zmatrix import (
    cartesian_to_zmatrix,
    parse_zmatrix_text,
)

log = logging.getLogger(__name__)


class FileIOQMAndTrajectoryMixin:
    @staticmethod
    def _extract_scan_atoms_from_file(path: str, n_atoms: int) -> List[int]:
        """Extract 0-based scan atom indices from an ORCA or Gaussian .out/.log/.inp file."""
        import re

        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read(512_000)
        except OSError:
            return []
        # ORCA: B 0 1 = ... / A 0 1 2 = ... / D 0 1 2 3 = ...
        m_orca = re.search(r"(?im)^\s*[BAD]\s+(\d+(?:\s+\d+){1,3})\s*=", text)
        if m_orca:
            idxs = [int(x) for x in m_orca.group(1).split()]
            if len(idxs) in (2, 3, 4) and all(0 <= i < n_atoms for i in idxs):
                return idxs
        # Gaussian ModRedundant: B 1 2 S ... / A 1 2 3 S ... / D 1 2 3 4 S ...
        m_gau = re.search(r"(?im)^\s*[BAD]\s+(\d+(?:\s+\d+){1,3})\s+S\b", text)
        if m_gau:
            idxs = [int(x) - 1 for x in m_gau.group(1).split()]
            if len(idxs) in (2, 3, 4) and all(0 <= i < n_atoms for i in idxs):
                return idxs
        return []

    def _on_open_qm_dialog(self, auto_enable_scan: bool = False, target_code: Optional[str] = None):
        """Open the multi-package QM calculation setup dialog (Gaussian, ORCA, PySCF, openLOWDIN, xTB)."""
        symbols = [a.symbol for a in self.zatoms]
        coords = self.coords if len(symbols) > 0 else np.zeros((0, 3))
        frozen = sorted(list(getattr(self, "frozen_atoms", set())))
        sel = [i for i in getattr(self.viewer, "multi_selected", []) if 0 <= i < len(symbols)]
        if not sel:
            qm_res = getattr(self, "_last_qm_res", None)
            cached_scan = getattr(qm_res, "scan_atoms", None) if qm_res is not None else None
            if not cached_scan:
                last_path = getattr(self, "_last_opened_file_path", None) or getattr(
                    qm_res, "source_path", None
                )
                if last_path and os.path.isfile(last_path):
                    cached_scan = self._extract_scan_atoms_from_file(last_path, len(symbols))
            if cached_scan:
                sel = [i for i in cached_scan if 0 <= i < len(symbols)]
                auto_enable_scan = True
        from .dialog_qm_input import QMCalculationDialog

        dlg = QMCalculationDialog(
            self,
            symbols=symbols,
            coords=coords,
            zatoms=self.zatoms,
            variables=self.variables,
            frozen_atoms=frozen,
            selected_atoms=sel,
            auto_enable_scan=bool(auto_enable_scan),
        )
        last_input = getattr(self, "_last_opened_file_path", None)
        if (
            last_input
            and os.path.isfile(last_input)
            and last_input.lower().endswith((".inp", ".in", ".gjf", ".com", ".lowdin", ".py"))
        ):
            try:
                with open(last_input, "r", encoding="utf-8", errors="replace") as f:
                    dlg.text_preview.setPlainText(f.read())
                dlg._loaded_input_path = last_input
            except OSError:
                pass
        if target_code:
            for i in range(dlg.combo_qm_code.count()):
                if target_code.lower() in dlg.combo_qm_code.itemText(i).lower():
                    dlg.combo_qm_code.setCurrentIndex(i)
                    break
        dlg.setModal(False)
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._qm_calc_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _on_open_brorsen_dialog(self):
        """Open the newBRORSEN Input Builder dialog (Positrons, NEO, and CCSD(T))."""
        symbols = [a.symbol for a in self.zatoms] if self.zatoms else []
        coords = self.coords if self.zatoms else np.zeros((0, 3), dtype=float)
        from .brorsen_builder import BrorsenInputBuilderDialog

        dlg = BrorsenInputBuilderDialog(
            self,
            symbols=symbols,
            coords=coords,
            zatoms=self.zatoms or [],
            variables=self.variables or {},
        )
        dlg.setModal(False)
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._brorsen_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _apply_imported_cartesian_molecule(
        self, syms: List[str], crds: np.ndarray, path: str, label: str = "Input"
    ):
        """Helper to commit imported Cartesian coordinates into the active viewer and Z-matrix."""
        if not syms or len(crds) != len(syms):
            return
        self._push_undo_state()
        self.variables = {}
        self.cross_bonds = set()
        self.strict_topology = False
        bonds = detect_connectivity(syms, crds)
        bo = detect_bond_orders(syms, crds, bonds)
        zatoms = cartesian_to_zmatrix(syms, crds, user_bonds=bonds, strict_bonds=True)
        self.set_molecule_from_zatoms(zatoms, exact_coords=crds)
        self.viewer.bond_orders = bo
        self.viewer.update()
        self._remember_file(path)
        self.statusBar().showMessage(
            f"Loaded {label} geometry ({len(syms)} atoms) from {os.path.basename(path)}", 4500
        )

    def _load_gaussian_input_path(self, path: str):
        """Parse a Gaussian (.gjf / .com) input deck and load its geometry (Cartesian or Z-matrix)."""
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            # Gaussian deck structure:
            # [%link0 lines]
            # # route section (may span lines until blank line)
            # <blank line>
            # Title section
            # <blank line>
            # Charge Multiplicity
            # Coordinates block (Cartesian or Z-matrix)
            lines = content.splitlines()
            idx = 0
            # Skip Link 0 (%) and comments
            while idx < len(lines) and (
                not lines[idx].strip() or lines[idx].strip().startswith("%")
            ):
                idx += 1
            # Skip Route (#) block until blank line
            if idx < len(lines) and lines[idx].strip().startswith("#"):
                while idx < len(lines) and lines[idx].strip():
                    idx += 1
            # Skip blank lines before Title
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            # Skip Title block until blank line
            while idx < len(lines) and lines[idx].strip():
                idx += 1
            # Skip blank lines before Charge/Multiplicity
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            # Skip Charge & Multiplicity line (e.g. "0 1")
            if idx < len(lines):
                cm_toks = lines[idx].split()
                if len(cm_toks) >= 2 and all(t.lstrip("+-").isdigit() for t in cm_toks[:2]):
                    idx += 1

            geom_lines = []
            while idx < len(lines):
                s = lines[idx].strip()
                if not s:
                    # Check if followed by Variables: block for Z-matrix
                    rem = "\n".join(lines[idx + 1 :])
                    if "variables:" in rem.lower() or any(
                        "=" in l for l in lines[idx + 1 : idx + 15]
                    ):
                        geom_lines.append("")
                        geom_lines.extend(lines[idx + 1 :])
                    break
                geom_lines.append(s)
                idx += 1

            # Determine if Cartesian (4 tokens per line: Symbol X Y Z) or Z-matrix
            first_geom = [l for l in geom_lines if l.strip()]
            is_cart = False
            if first_geom:
                p0 = first_geom[0].split()
                if len(p0) == 4:
                    try:
                        float(p0[1])
                        float(p0[2])
                        float(p0[3])
                        is_cart = True
                    except ValueError:
                        is_cart = False

            if is_cart:
                syms, crds = [], []
                for l in first_geom:
                    p = l.split()
                    if len(p) >= 4 and normalize_symbol(p[0]) in ELEMENT_DATA:
                        try:
                            syms.append(normalize_symbol(p[0]))
                            crds.append([float(p[1]), float(p[2]), float(p[3])])
                        except ValueError:
                            break
                if syms:
                    self._apply_imported_cartesian_molecule(
                        syms, np.array(crds, dtype=np.float64), path, label="Gaussian"
                    )
                    return

            # Fallback to Z-Matrix parser
            zatoms, vars_dict = parse_zmatrix_text("\n".join(geom_lines))
            if zatoms:
                self._push_undo_state()
                self.cross_bonds = set()
                self.strict_topology = False
                self.variables = vars_dict
                self.set_molecule_from_zatoms(zatoms)
                self._remember_file(path)
                self.statusBar().showMessage(
                    f"Loaded Gaussian Z-Matrix ({len(zatoms)} atoms) from {os.path.basename(path)}",
                    4500,
                )
        except Exception as e:
            dialog_service.error(self, "Error Opening Gaussian Input", str(e), exc=e)

    def _load_openlowdin_input_path(self, path: str):
        """Parse an openLOWDIN (.lowdin) input file and load its molecular geometry."""
        try:
            import re

            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()

            dirac_matches = re.findall(
                r"^\s*([A-Z][a-z]?)\s+dirac\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)",
                text,
                re.MULTILINE,
            )
            if not dirac_matches:
                dirac_matches = re.findall(
                    r"^\s*e-\(([A-Za-z]+)\)\s+\S+\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)",
                    text,
                    re.MULTILINE,
                )
            if dirac_matches:
                syms = [normalize_symbol(m[0]) for m in dirac_matches]
                crds = np.array(
                    [[float(m[1]), float(m[2]), float(m[3])] for m in dirac_matches],
                    dtype=np.float64,
                )
                self._apply_imported_cartesian_molecule(syms, crds, path, label="openLOWDIN")
            else:
                raise ValueError(
                    f"No GEOMETRY coordinates found in openLOWDIN file: {os.path.basename(path)}"
                )
        except Exception as e:
            dialog_service.error(self, "Error Opening openLOWDIN File", str(e), exc=e)

    def _load_pyscf_script_path(self, path: str):
        """Extract molecular geometry from a PySCF Python script (.py) and load it into the viewer."""
        try:
            import re

            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()

            m_at = re.search(r'mol\.atom\s*=\s*(?:"""(.*?)"""|\'\'\'(.*?)\'\'\')', text, re.DOTALL)
            if not m_at:
                raise ValueError(
                    f'Could not find \'mol.atom = """..."""\' geometry block in {os.path.basename(path)}'
                )
            blk = m_at.group(1) or m_at.group(2) or ""
            syms, crds = [], []
            for l in blk.replace(";", "\n").replace("'", "").replace('"', "").splitlines():
                p = l.split()
                if len(p) >= 4 and normalize_symbol(p[0]) in ELEMENT_DATA:
                    try:
                        syms.append(normalize_symbol(p[0]))
                        crds.append([float(p[1]), float(p[2]), float(p[3])])
                    except ValueError:
                        pass
            if not syms:
                raise ValueError(f"No valid atomic coordinates found in {os.path.basename(path)}")
            self._apply_imported_cartesian_molecule(
                syms, np.array(crds, dtype=np.float64), path, label="PySCF"
            )
        except Exception as e:
            dialog_service.error(self, "Error Opening PySCF Script", str(e), exc=e)

    def _load_brorsen_inp_path(self, path: str):
        """Directly parse and load a newBRORSEN, ORCA, or Q-Chem input file (*.inp / *.in) into AGYMolden."""
        try:
            import re

            from .brorsen_builder.generator import BrorsenInputGenerator

            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            # 1. Check if this is a Q-Chem input file ($molecule ... $end)
            if "$molecule" in content.lower() and "$rem" in content.lower():
                m_mol = re.search(
                    r"\$molecule\s*\n\s*[-+]?\d+\s+\d+\s*\n(.*?)\$end",
                    content,
                    re.DOTALL | re.IGNORECASE,
                )
                if m_mol:
                    syms, crds = [], []
                    for l in m_mol.group(1).strip().splitlines():
                        p = l.split()
                        if len(p) >= 4 and normalize_symbol(p[0]) in ELEMENT_DATA:
                            syms.append(normalize_symbol(p[0]))
                            crds.append([float(p[1]), float(p[2]), float(p[3])])
                    if syms:
                        self._apply_imported_cartesian_molecule(
                            syms, np.array(crds, dtype=np.float64), path, label="Q-Chem"
                        )
                        return

            # 2. Distinguish newBRORSEN vs ORCA .inp files:
            # newBRORSEN bang lines contain sector keywords (ELECTRONIC, POSITRON, PROTON) or %jobname / %pos_basis
            is_brorsen = bool(
                re.search(
                    r"^\s*!.*\b(?:ELECTRONIC|POSITRON|PROTON|SP_ENERGY)\b",
                    content,
                    re.MULTILINE | re.IGNORECASE,
                )
                or re.search(
                    r"^\s*%(?:jobname|n_pos|pos_basis|nuc_basis|next)\b",
                    content,
                    re.MULTILINE | re.IGNORECASE,
                )
            )

            gen = BrorsenInputGenerator()
            stages, geom_info = gen.load_from_text(content)

            # Check if there is geometry in the input file, update the canvas
            if geom_info and geom_info.get("lines"):
                lines = geom_info["lines"]
                fmt = geom_info.get("format", "xyz")
                if fmt == "zmat":
                    from .zmatrix import parse_zmatrix_text

                    zatoms, vars_dict = parse_zmatrix_text("\n".join(lines))
                    if zatoms:
                        self._push_undo_state()
                        self.cross_bonds = set()
                        self.strict_topology = False
                        self.variables = vars_dict
                        self.set_molecule_from_zatoms(zatoms)
                else:
                    from .zmatrix import cartesian_to_zmatrix, parse_xyz

                    xyz_txt = f"{len(lines)}\nfrom inp\n" + "\n".join(lines)
                    syms, crds = parse_xyz(xyz_txt, is_path=False)
                    if syms and len(crds) == len(syms):
                        self._push_undo_state()
                        self.variables = {}
                        self.cross_bonds = set()
                        self.strict_topology = False
                        bonds = detect_connectivity(syms, crds)
                        bo = detect_bond_orders(syms, crds, bonds)
                        zatoms = cartesian_to_zmatrix(
                            syms, crds, user_bonds=bonds, strict_bonds=True
                        )
                        self.set_molecule_from_zatoms(zatoms, exact_coords=crds)
                        self.viewer.bond_orders = bo
                        self.viewer.update()

            self._remember_file(path)
            if is_brorsen:
                # Launch the newBRORSEN input builder dialog
                self._on_open_brorsen_input_file_direct(path)
            else:
                self.statusBar().showMessage(
                    f"Loaded ORCA input geometry from {os.path.basename(path)}", 4500
                )
        except Exception as e:
            dialog_service.error(self, "Error Opening Input File", str(e), exc=e)

    def _on_open_brorsen_input_file_direct(self, path: str):
        symbols = [a.symbol for a in self.zatoms] if self.zatoms else []
        coords = self.coords if hasattr(self, "coords") else None
        from .brorsen_builder import BrorsenInputBuilderDialog

        dlg = BrorsenInputBuilderDialog(
            self,
            symbols=symbols,
            coords=coords,
            zatoms=self.zatoms,
            variables=self.variables,
        )
        dlg.load_input_file(path)
        if dlg.zatoms and len(dlg.zatoms) > 0:
            self._push_undo_state()
            self.set_molecule_from_zatoms(dlg.zatoms, exact_coords=dlg.coords)
            bonds = detect_connectivity(dlg.symbols, dlg.coords)
            self.viewer.bond_orders = detect_bond_orders(dlg.symbols, dlg.coords, bonds)
            self.viewer.update()
        self._remember_file(path)
        dlg.exec()

    def _on_open_brorsen_input_file(self):
        """Open a newBRORSEN *.inp input file into AGYMolden and the Input Builder."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open newBRORSEN Input File",
            self._last_dir(),
            "newBRORSEN Input Files (*.inp *.in *.txt);;All Files (*)",
        )
        if not path:
            return

        symbols = [a.symbol for a in self.zatoms] if self.zatoms else []
        coords = self.coords if hasattr(self, "coords") else None
        from .brorsen_builder import BrorsenInputBuilderDialog

        dlg = BrorsenInputBuilderDialog(
            self,
            symbols=symbols,
            coords=coords,
            zatoms=self.zatoms,
            variables=self.variables,
        )
        dlg.load_input_file(path)

        # If molecule was updated from the input file, update AGYMolden main window as well
        if dlg.zatoms and len(dlg.zatoms) > 0:
            self._push_undo_state()
            self.set_molecule_from_zatoms(dlg.zatoms, exact_coords=dlg.coords)
            bonds = detect_connectivity(dlg.symbols, dlg.coords)
            self.viewer.bond_orders = detect_bond_orders(dlg.symbols, dlg.coords, bonds)
            self.viewer.update()

        self._remember_file(path)
        dlg.exec()

    def _on_import_qm_log(self):
        """Import quantum chemistry output file (.log, .out) from Gaussian, ORCA, Q-Chem, or xTB."""
        from .controllers import ImportController

        ImportController(self).import_qm_log()

    def _load_qm_log_path(self, path: str):
        from .controllers import ImportController

        ImportController(self).load_qm_log_path(path)
        # Auto-link sibling wavefunction (.molden.input / .molden) for instant MO access
        if path and os.path.isfile(path) and path.lower().endswith((".out", ".log")):
            base_no_ext = os.path.splitext(path)[0]
            for ext in (".molden.input", ".molden"):
                cand = base_no_ext + ext
                if os.path.isfile(cand) and hasattr(self, "load_orbitals_from_molden"):
                    try:
                        self.load_orbitals_from_molden(cand, auto_render=False)
                    except Exception:
                        log.debug(
                            "Ignored exception auto-linking sibling Molden file", exc_info=True
                        )
                    break

    def _on_view_qm_output_file(self):
        """Open the QM Output & Log Viewer Dialog."""
        path = None

        # 1. Currently loaded file if it is an output/log/text file
        cur = getattr(self, "current_file_path", None)
        if cur and os.path.isfile(cur) and cur.lower().endswith((".out", ".log", ".txt")):
            path = cur

        # 2. Last explicitly loaded QM log path
        if not path or not os.path.isfile(path):
            cand_last = getattr(self, "_last_loaded_qm_log_path", None)
            if cand_last and os.path.isfile(cand_last):
                path = cand_last

        # 3. Sibling .out / .log file matching the currently loaded file (e.g. .molden, .xyz, .inp)
        if (not path or not os.path.isfile(path)) and cur:
            stem = cur
            for sfx in (".molden.input", ".molden", ".xyz", ".inp", ".gjf", ".com", ".zmat"):
                if stem.lower().endswith(sfx):
                    stem = stem[: -len(sfx)]
                    break
            else:
                stem = os.path.splitext(cur)[0]
            for ext in (".out", ".log"):
                cand = stem + ext
                if os.path.isfile(cand):
                    path = cand
                    break

        # 4. Active calculation runner (from dock or standalone job monitor)
        if not path or not os.path.isfile(path):
            monitors = []
            if hasattr(self, "dock_manager") and "job_monitor" in getattr(
                self.dock_manager, "docks", {}
            ):
                monitors.append(self.dock_manager.docks["job_monitor"].monitor)
            if getattr(self, "_job_monitor_dlg", None) is not None:
                monitors.append(self._job_monitor_dlg)
            for job_mon in monitors:
                runner = getattr(job_mon, "runner", None)
                if not runner:
                    continue
                if getattr(runner, "log_file", None) and os.path.isfile(runner.log_file):
                    path = runner.log_file
                    break
                if getattr(runner, "input_file", None):
                    base_no_ext = os.path.splitext(runner.input_file)[0]
                    for d in filter(
                        None,
                        [getattr(runner, "work_dir", None), os.path.dirname(runner.input_file)],
                    ):
                        for ext in (".out", ".log"):
                            cand = os.path.join(d, os.path.basename(base_no_ext) + ext)
                            if os.path.isfile(cand):
                                path = cand
                                break
                        if path and os.path.isfile(path):
                            break
                    if path and os.path.isfile(path):
                        break

        if not path or not os.path.isfile(path):
            # Prompt user to choose a .out or .log file to view
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Select QM Output / Log File to View",
                self._last_dir(),
                "QM Output Files (*.out *.log *.txt);;All Files (*)",
            )
            if not path:
                return

        self._last_loaded_qm_log_path = path
        from .dialog_output_viewer import QMOutputViewerDialog

        win = getattr(self, "_output_viewer_win", None)
        if win is None:
            win = QMOutputViewerDialog(None, file_path=path)
            win._main_window_ref = self
            win.setModal(False)
            win.setWindowFlags(
                win.windowFlags()
                | QtCore.Qt.WindowType.Window
                | QtCore.Qt.WindowType.WindowMinimizeButtonHint
                | QtCore.Qt.WindowType.WindowMaximizeButtonHint
            )
            self._output_viewer_win = win
        else:
            win._main_window_ref = self
            win.load_file(path)
        win.refresh_theme()
        win.show()
        win.raise_()
        win.activateWindow()

    def _check_and_prompt_companion_files(self, base_file_path: str):
        """
        Scan directory for matching newBRORSEN / QM companion files:
        - Electron density cube: *_hf_electron_density.cube or *.cube
        - Molden wavefunctions: *_hf_electrons.molden, *_positron.molden
        - PES scan output: *.scan
        If found, offer the user to load/overlay them automatically.
        """
        directory = os.path.dirname(base_file_path)
        base_name = os.path.splitext(os.path.basename(base_file_path))[0]
        # Clean prefix: remove trailing _checkpoint, _final, etc.
        prefix = base_name
        for suffix in ("_checkpoint", "_final", "_summary", "_profile"):
            if prefix.endswith(suffix):
                prefix = prefix[: -len(suffix)]

        companions = {}
        # Candidate patterns
        cand_cube_elec = os.path.join(directory, f"{prefix}_hf_electron_density.cube")
        cand_cube_pos = os.path.join(directory, f"{prefix}_positron_density.cube")
        cand_molden_elec = os.path.join(directory, f"{prefix}_hf_electrons.molden")
        cand_molden_orca = os.path.join(directory, f"{prefix}.molden.input")
        cand_molden_std = os.path.join(directory, f"{prefix}.molden")
        cand_molden_pos = os.path.join(directory, f"{prefix}_positron.molden")
        cand_molden_pos_hf = os.path.join(directory, f"{prefix}_hf_positrons.molden")
        cand_molden_pos_pl = os.path.join(directory, f"{prefix}_positrons.molden")
        cand_scan = os.path.join(directory, f"{prefix}.scan")

        # Also scan [Artifact Generated] lines inside .out/.log for multi-stage (%next) Molden files
        artifact_moldens = []
        if base_file_path.lower().endswith((".out", ".log")) and os.path.isfile(base_file_path):
            try:
                import re

                with open(base_file_path, "r", encoding="utf-8", errors="ignore") as f_log:
                    log_txt = f_log.read()
                for m_art in re.finditer(
                    r"\[Artifact Generated\]\s+([^\s]+\.molden(?:\.input)?)", log_txt
                ):
                    art_file = m_art.group(1).strip()
                    art_full = (
                        art_file if os.path.isabs(art_file) else os.path.join(directory, art_file)
                    )
                    if os.path.isfile(art_full) and art_full not in artifact_moldens:
                        artifact_moldens.append(art_full)
            except Exception:
                log.debug("Ignored non-fatal exception", exc_info=True)
        if artifact_moldens:
            self._related_molden_files = list(artifact_moldens)
            elec_arts = [
                p for p in artifact_moldens if "positron" not in os.path.basename(p).lower()
            ]
            pos_arts = [p for p in artifact_moldens if "positron" in os.path.basename(p).lower()]
            if elec_arts:
                cand_molden_elec = elec_arts[-1]
            if pos_arts:
                cand_molden_pos = pos_arts[-1]

        if os.path.isfile(cand_cube_elec):
            companions["Electron Density Cube"] = cand_cube_elec
        if os.path.isfile(cand_cube_pos):
            companions["Positron Density Cube"] = cand_cube_pos
        active_m = (
            os.path.realpath(str(getattr(self, "_active_molden_path", "")))
            if getattr(self, "_active_molden_path", None)
            else ""
        )
        if not active_m:
            if os.path.isfile(cand_molden_elec):
                companions["Electronic Wavefunction (Molden)"] = cand_molden_elec
            elif os.path.isfile(cand_molden_orca):
                companions["ORCA Wavefunction (.molden.input)"] = cand_molden_orca
            elif os.path.isfile(cand_molden_std):
                companions["Electronic Wavefunction (.molden)"] = cand_molden_std
        active_pos = (
            os.path.realpath(str(getattr(self, "_companion_positron_molden_path", "")))
            if getattr(self, "_companion_positron_molden_path", None)
            else ""
        )
        if not active_pos:
            if os.path.isfile(cand_molden_pos):
                companions["Positron Wavefunction (Molden)"] = cand_molden_pos
            elif os.path.isfile(cand_molden_pos_hf):
                companions["Positron Wavefunction (Molden)"] = cand_molden_pos_hf
            elif os.path.isfile(cand_molden_pos_pl):
                companions["Positron Wavefunction (Molden)"] = cand_molden_pos_pl
        if os.path.isfile(cand_scan):
            companions["PES Scan Curve (.scan)"] = cand_scan

        if not companions:
            return

        comp_list_text = "\n".join(f" • {k}: {os.path.basename(v)}" for k, v in companions.items())
        msg = (
            f"Detected {len(companions)} companion file(s) for this job:\n\n"
            f"{comp_list_text}\n\n"
            f"Would you like to load/overlay them automatically?"
        )
        reply = QtWidgets.QMessageBox.question(
            self,
            "newBRORSEN Companion Files Found",
            msg,
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.Yes,
        )
        if reply == QtWidgets.QMessageBox.StandardButton.Yes:
            if "Positron Wavefunction (Molden)" in companions:
                self._companion_positron_molden_path = companions["Positron Wavefunction (Molden)"]
            # Load electron cube or molden
            if "Electron Density Cube" in companions:
                self._load_cube_path(companions["Electron Density Cube"])
            elif "Electronic Wavefunction (Molden)" in companions:
                self._load_molden_path(companions["Electronic Wavefunction (Molden)"])
            elif "ORCA Wavefunction (.molden.input)" in companions:
                self._load_molden_path(companions["ORCA Wavefunction (.molden.input)"])
            elif "Electronic Wavefunction (.molden)" in companions:
                self._load_molden_path(companions["Electronic Wavefunction (.molden)"])
            elif "Positron Wavefunction (Molden)" in companions:
                self._load_molden_path(companions["Positron Wavefunction (Molden)"])

            # If PES Scan exists, trigger PES Scan Dialog
            if "PES Scan Curve (.scan)" in companions and hasattr(self, "_on_open_pes_scan_dialog"):
                self._on_open_pes_scan_dialog(companions["PES Scan Curve (.scan)"])

    def _on_trajectory_slider_changed(self, step: int):
        if not hasattr(self, "trajectory_coords") or not self.trajectory_coords:
            return
        if not (0 <= step < len(self.trajectory_coords)):
            return

        coords = self.trajectory_coords[step]
        if len(coords) != len(self.zatoms):
            if (
                hasattr(self, "_traj_timer")
                and self._traj_timer is not None
                and self._traj_timer.isActive()
            ):
                self._traj_timer.stop()
            if hasattr(self, "btn_traj_play") and self.btn_traj_play:
                self.btn_traj_play.setText("▶ Play")
            return
        n_steps = len(self.trajectory_coords)
        if hasattr(self, "lbl_trajectory_step"):
            self.lbl_trajectory_step.setText(f"Step {step + 1}/{n_steps}")

        if hasattr(self, "lbl_trajectory_energy") and hasattr(self, "trajectory_energies"):
            if self.trajectory_energies and step < len(self.trajectory_energies):
                e_val = self.trajectory_energies[step]
                e_ha = e_val / 27.211386245988
                e_diff_kcal = (e_val - self.trajectory_energies[0]) * 23.0605  # eV to kcal/mol
                self.lbl_trajectory_energy.setText(
                    f"E = {e_ha:.6f} Ha (ΔE: {e_diff_kcal:+.2f} kcal/mol)"
                )

        if hasattr(self, "sparkline_trajectory"):
            self.sparkline_trajectory.set_active_step(step)

        self.coords = np.array(coords, dtype=np.float64, copy=True)
        self.viewer.set_molecule(
            symbols=[a.symbol for a in self.zatoms],
            coords=self.coords,
            user_bonds=self._current_explicit_bonds(),
        )
        self.viewer.update()

        # Sync active PES dialog if open
        if hasattr(self, "_pes_dlg") and self._pes_dlg and self._pes_dlg.isVisible():
            self._pes_dlg.set_active_step(step)

    def _on_open_pes_plot(self):
        """Open interactive PES Scan & Morse Fit Curve Viewer."""
        from .dialog_pes_scan import PESScanDialog

        dlg = getattr(self, "_pes_dlg", None)
        if dlg is None:
            dlg = PESScanDialog(
                self, viewer=self.viewer, trajectory_coords=getattr(self, "trajectory_coords", [])
            )
            self._pes_dlg = dlg

            def on_point_selected(step):
                if hasattr(self, "slider_trajectory"):
                    self.slider_trajectory.setValue(step)

            dlg.point_selected.connect(on_point_selected)

        # Pre-populate with current trajectory energies if available
        if hasattr(self, "trajectory_energies") and self.trajectory_energies:
            e_ha = [e / 27.211386245988 for e in self.trajectory_energies]
            qm_res = getattr(self, "_last_qm_res", None)
            is_irc = getattr(qm_res, "is_irc", False)
            irc_pts = getattr(qm_res, "irc_path_points", None)
            max_f = getattr(qm_res, "trajectory_max_forces", None)
            rms_f = getattr(qm_res, "trajectory_rms_forces", None)
            if is_irc and irc_pts and len(irc_pts) == len(e_ha):
                coords_pts = irc_pts
                c_lbl = "Reaction Coordinate s (amu½·Bohr)"
            else:
                coords_pts = [float(i + 1) for i in range(len(e_ha))]
                c_lbl = "Reaction / Optimization Step"
            dlg.load_scan_data(
                coords_pts,
                e_ha,
                coord_label=c_lbl,
                trajectory_coords=getattr(self, "trajectory_coords", None),
                max_forces=max_f,
                rms_forces=rms_f,
            )
            if hasattr(self, "slider_trajectory"):
                dlg.set_active_step(self.slider_trajectory.value())

        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_traj_first_step(self):
        """Jump immediately to initial trajectory geometry (Step 1)."""
        if hasattr(self, "slider_trajectory"):
            self.slider_trajectory.setValue(0)

    def _on_traj_last_step(self):
        """Jump immediately to final optimized geometry."""
        if hasattr(self, "slider_trajectory"):
            self.slider_trajectory.setValue(self.slider_trajectory.maximum())

    def _on_adopt_trajectory_frame(self):
        """Adopt the currently displayed trajectory frame into the editable Z-Matrix table (with Undo)."""
        if not hasattr(self, "trajectory_coords") or not self.trajectory_coords:
            return
        step = self.slider_trajectory.value() if hasattr(self, "slider_trajectory") else 0
        if not (0 <= step < len(self.trajectory_coords)):
            return
        frame_coords = np.array(self.trajectory_coords[step], dtype=np.float64, copy=True)
        symbols = [a.symbol for a in self.zatoms]
        if len(symbols) != len(frame_coords):
            return
        self._push_undo_state()
        detected_bonds = detect_connectivity(symbols, frame_coords, strict=False)
        detected_bo = detect_bond_orders(symbols, frame_coords, detected_bonds)
        zatoms = cartesian_to_zmatrix(
            symbols,
            frame_coords,
            existing_zatoms=self.zatoms,
            user_bonds=detected_bonds,
            strict_bonds=True,
        )
        tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
        self.cross_bonds = {
            norm_bond(u, v) for u, v in detected_bonds if norm_bond(u, v) not in tree
        }
        self.strict_topology = True
        self.set_molecule_from_zatoms(zatoms, exact_coords=frame_coords)
        self.viewer.bond_orders = {
            norm_bond(u, v): o for (u, v), o in detected_bo.items() if o != 1
        }
        self.viewer.update()
        self.statusBar().showMessage(
            f"📌 Adopted trajectory frame {step + 1}/{len(self.trajectory_coords)} into active Z-Matrix (Ctrl+Z to undo).",
            4500,
        )

    def _on_traj_prev_step(self):
        if hasattr(self, "slider_trajectory"):
            val = self.slider_trajectory.value()
            if val > 0:
                self.slider_trajectory.setValue(val - 1)

    def _on_traj_next_step(self):
        if hasattr(self, "slider_trajectory"):
            val = self.slider_trajectory.value()
            if val < self.slider_trajectory.maximum():
                self.slider_trajectory.setValue(val + 1)

    def _on_traj_speed_changed(self, idx: int):
        """Adjust animation timer interval based on user selected playback speed."""
        if hasattr(self, "combo_traj_speed"):
            interval = self.combo_traj_speed.currentData() or 120
            if not hasattr(self, "_traj_timer"):
                self._traj_timer = QtCore.QTimer(self)
                self._traj_timer.timeout.connect(self._on_traj_timer_tick)
                self._traj_direction = 1
            self._traj_timer.setInterval(int(interval))

    def _on_traj_toggle_play(self):
        """Toggle animated playback of the trajectory (optimization / IRC pathway)."""
        if not hasattr(self, "_traj_timer"):
            self._traj_timer = QtCore.QTimer(self)
            interval = (
                self.combo_traj_speed.currentData() if hasattr(self, "combo_traj_speed") else 120
            )
            self._traj_timer.setInterval(int(interval or 120))
            self._traj_timer.timeout.connect(self._on_traj_timer_tick)
            self._traj_direction = 1

        if self._traj_timer.isActive():
            self._traj_timer.stop()
            if hasattr(self, "btn_traj_play"):
                self.btn_traj_play.setText("▶ Play")
        else:
            self._traj_direction = 1
            # If already at end, restart from beginning
            if (
                hasattr(self, "slider_trajectory")
                and self.slider_trajectory.value() >= self.slider_trajectory.maximum()
            ):
                self.slider_trajectory.setValue(0)
            self._traj_timer.start()
            if hasattr(self, "btn_traj_play"):
                self.btn_traj_play.setText("⏸ Pause")

    def _on_traj_timer_tick(self):
        if not hasattr(self, "slider_trajectory"):
            return
        val = self.slider_trajectory.value()
        max_val = self.slider_trajectory.maximum()
        if max_val <= 0:
            return

        mode_text = (
            self.combo_traj_mode.currentText() if hasattr(self, "combo_traj_mode") else "Loop"
        )
        direction = getattr(self, "_traj_direction", 1)

        if "Bounce" in mode_text:
            next_val = val + direction
            if next_val >= max_val:
                self._traj_direction = -1
                next_val = max_val
            elif next_val <= 0:
                self._traj_direction = 1
                next_val = 0
            self.slider_trajectory.setValue(next_val)
        elif "Once" in mode_text:
            if val >= max_val:
                self._on_traj_toggle_play()
            else:
                self.slider_trajectory.setValue(val + 1)
        else:  # Loop
            if val >= max_val:
                self.slider_trajectory.setValue(0)
            else:
                self.slider_trajectory.setValue(val + 1)

    def _on_export_trajectory_movie(self):
        """Export optimization or MD trajectory steps as animated GIF or MP4/WebM movie."""
        if not hasattr(self, "trajectory_coords") or len(self.trajectory_coords) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Export Trajectory Movie",
                "Please load a calculation with multiple trajectory steps first.",
            )
            return

        path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Trajectory Movie",
            "trajectory_movie.gif",
            "Animated GIF (*.gif);;MP4 Video (*.mp4);;WebM Video (*.webm);;All Files (*)",
        )
        if not path:
            return

        ext = os.path.splitext(path)[1].lower()
        if not ext:
            ext = ".gif"
            path += ext

        # Pause active playback during export
        was_playing = getattr(self, "_traj_timer", None) is not None and self._traj_timer.isActive()
        if was_playing:
            self._traj_timer.stop()

        current_step = self.slider_trajectory.value()
        progress = QtWidgets.QProgressDialog(
            "Rendering trajectory movie frames...", "Cancel", 0, len(self.trajectory_coords), self
        )
        progress.setWindowModality(QtCore.Qt.WindowModality.NonModal)

        frames_rgb = []
        try:
            for idx in range(len(self.trajectory_coords)):
                progress.setValue(idx)
                if progress.wasCanceled():
                    return

                self.slider_trajectory.setValue(idx)
                self.viewer.repaint()
                QtWidgets.QApplication.processEvents()

                if self.viewer.isValid() and self.viewer.context() is not None:
                    qimg = self.viewer.grabFramebuffer().convertToFormat(
                        QtGui.QImage.Format.Format_RGBA8888
                    )
                else:
                    w = max(400, self.viewer.width())
                    h = max(300, self.viewer.height())
                    qimg = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGBA8888)
                    qimg.fill(QtGui.QColor(30, 33, 41))

                w, h = qimg.width(), qimg.height()
                ptr = qimg.bits()
                ptr.setsize(h * w * 4)
                arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4)).copy()
                frames_rgb.append(arr[:, :, :3])

            progress.setLabelText("Encoding movie file...")
            progress.setValue(len(self.trajectory_coords))

            if ext in (".mp4", ".webm"):
                try:
                    import imageio

                    writer = imageio.get_writer(path, fps=10)
                    for f in frames_rgb:
                        writer.append_data(f)
                    writer.close()
                except Exception as vid_err:
                    # Fallback to Pillow GIF if video codec/FFmpeg is unavailable
                    gif_path = os.path.splitext(path)[0] + ".gif"
                    from PIL import Image

                    imgs = [Image.fromarray(f) for f in frames_rgb]
                    imgs[0].save(
                        gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0
                    )
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Video Codec Notice",
                        f"Direct MP4/WebM encoding encountered: {vid_err}\n"
                        f"Successfully fell back to high-resolution GIF at:\n{gif_path}",
                    )
                    return
            else:
                from PIL import Image

                imgs = [Image.fromarray(f) for f in frames_rgb]
                imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0)

            self.statusBar().showMessage(
                f"Exported trajectory movie to {os.path.basename(path)}", 5000
            )
            QtWidgets.QMessageBox.information(
                self, "Export Complete", f"Trajectory movie exported successfully to:\n{path}"
            )
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Export Error", f"Failed to export trajectory movie:\n{e}"
            )
        finally:
            progress.close()
            self.slider_trajectory.setValue(current_step)
            if was_playing:
                self._traj_timer.start()
