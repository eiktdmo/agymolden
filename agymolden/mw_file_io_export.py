"""Multi-format importers (XYZ/PDB/SDF/MOL2/CIF), project bundles, and Z-matrix export for FileIOMixin."""

import logging
import os
from typing import Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .dialog_service import dialog_service
from .forcefield import (
    detect_bond_orders,
    detect_connectivity,
)
from .topology import (
    norm_bond,
)
from .zmatrix import (
    assign_symmetric_variables,
    cartesian_to_zmatrix,
    clear_variables,
    format_zmatrix_numeric,
    format_zmatrix_text,
    format_zmatrix_variables,
    parse_cif,
    parse_mol2,
    parse_mol_sdf,
    parse_pdb,
    parse_zmatrix_text,
    sync_variables_from_atoms,
)

log = logging.getLogger(__name__)


class FileIOFormatsMixin:
    def _on_import_xyz(self):
        from .controllers import ImportController

        ImportController(self).import_xyz()

    def _load_xyz_path(self, path: str):
        from .controllers import ImportController

        ImportController(self).load_xyz_path(path)

    def _load_pdb_path(self, path: str):
        try:
            symbols, coords, bonds = parse_pdb(path)
            if len(symbols) == 0:
                dialog_service.warning(self, "Empty File", "No atoms found in PDB file.")
                return
            self._push_undo_state()
            self.variables = {}
            if not bonds:
                bonds = detect_connectivity(symbols, coords, strict=False)
            detected_bo = detect_bond_orders(symbols, coords, bonds)
            zatoms = cartesian_to_zmatrix(symbols, coords, user_bonds=bonds, strict_bonds=True)
            tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
            self.cross_bonds = {norm_bond(u, v) for u, v in bonds if norm_bond(u, v) not in tree}
            self.strict_topology = True
            self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
            self.viewer.bond_orders = {
                norm_bond(u, v): o for (u, v), o in detected_bo.items() if o != 1
            }
            self.viewer.update()
            self._remember_file(path)
            self.statusBar().showMessage(
                f"Loaded PDB {os.path.basename(path)} ({len(symbols)} atoms).", 4000
            )
        except Exception as e:
            dialog_service.error(self, "Error Opening PDB", str(e), exc=e)

    def _load_sdf_path(self, path: str):
        try:
            symbols, coords, bonds, bo_dict = parse_mol_sdf(path)
            if len(symbols) == 0:
                dialog_service.warning(self, "Empty File", "No atoms found in SDF / MOL file.")
                return
            self._push_undo_state()
            self.variables = {}
            if not bonds:
                bonds = detect_connectivity(symbols, coords, strict=False)
                bo_dict = detect_bond_orders(symbols, coords, bonds)
            zatoms = cartesian_to_zmatrix(symbols, coords, user_bonds=bonds, strict_bonds=True)
            tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
            self.cross_bonds = {norm_bond(u, v) for u, v in bonds if norm_bond(u, v) not in tree}
            self.strict_topology = True
            self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
            self.viewer.bond_orders = {
                norm_bond(u, v): o for (u, v), o in bo_dict.items() if o != 1
            }
            self.viewer.update()
            self._remember_file(path)
            self.statusBar().showMessage(
                f"Loaded SDF/MOL {os.path.basename(path)} ({len(symbols)} atoms).", 4000
            )
        except Exception as e:
            dialog_service.error(self, "Error Opening SDF/MOL", str(e), exc=e)

    def _load_mol2_path(self, path: str):
        try:
            symbols, coords, bonds, bo_dict = parse_mol2(path)
            if len(symbols) == 0:
                dialog_service.warning(self, "Empty File", "No atoms found in Mol2 file.")
                return
            self._push_undo_state()
            self.variables = {}
            if not bonds:
                bonds = detect_connectivity(symbols, coords, strict=False)
                bo_dict = detect_bond_orders(symbols, coords, bonds)
            zatoms = cartesian_to_zmatrix(symbols, coords, user_bonds=bonds, strict_bonds=True)
            tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
            self.cross_bonds = {norm_bond(u, v) for u, v in bonds if norm_bond(u, v) not in tree}
            self.strict_topology = True
            self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
            self.viewer.bond_orders = {
                norm_bond(u, v): o for (u, v), o in bo_dict.items() if o != 1
            }
            self.viewer.update()
            self._remember_file(path)
            self.statusBar().showMessage(
                f"Loaded Mol2 {os.path.basename(path)} ({len(symbols)} atoms).", 4000
            )
        except Exception as e:
            dialog_service.error(self, "Error Opening Mol2", str(e), exc=e)

    def _load_cif_path(self, path: str):
        try:
            symbols, coords, cell = parse_cif(path)
            if len(symbols) == 0:
                dialog_service.warning(self, "Empty File", "No atomic sites found in CIF file.")
                return
            self._push_undo_state()
            self.variables = {}
            detected_bonds = detect_connectivity(symbols, coords, strict=False)
            detected_bo = detect_bond_orders(symbols, coords, detected_bonds)

            zatoms = cartesian_to_zmatrix(
                symbols, coords, user_bonds=detected_bonds, strict_bonds=True
            )
            tree = {norm_bond(a.ref1, i) for i, a in enumerate(zatoms) if a.ref1 is not None}
            self.cross_bonds = {
                norm_bond(u, v) for u, v in detected_bonds if norm_bond(u, v) not in tree
            }
            self.strict_topology = True

            self.set_molecule_from_zatoms(zatoms, exact_coords=coords)
            self.viewer.bond_orders = {
                norm_bond(u, v): o for (u, v), o in detected_bo.items() if o != 1
            }

            from .pbc import UnitCell

            self.unit_cell = UnitCell.from_dict(cell)
            self.viewer.unit_cell = self.unit_cell
            self.viewer.show_unit_cell = True

            self.viewer.update()
            self._remember_file(path)

            cell_str = (
                f"a={cell.get('a', 0):.2f} b={cell.get('b', 0):.2f} c={cell.get('c', 0):.2f} Å"
            )
            self.statusBar().showMessage(
                f"Loaded CIF crystal structure {os.path.basename(path)} ({len(symbols)} sites, {cell_str}).",
                5000,
            )
        except Exception as e:
            dialog_service.error(self, "Error Opening CIF", str(e), exc=e)

    def _on_save_project_bundle(self):
        """Save complete modeling session into an .agyproj bundle."""
        if len(self.zatoms) == 0:
            QtWidgets.QMessageBox.information(
                self, "Save Project", "No molecule to save in the project bundle."
            )
            return

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save AgyMol Project Bundle",
            "session.agyproj",
            "AgyMol Project (*.agyproj);;All Files (*)",
        )
        if not path:
            return

        from .project_bundle import save_project_bundle

        calc_hist = getattr(self, "calculation_history", [])
        viewer_st = {
            "theme": getattr(self, "current_theme", "white"),
            "style": getattr(self, "current_style", "Ball & Stick"),
            "show_labels": getattr(self.viewer, "show_labels", False),
        }

        try:
            save_project_bundle(
                filepath=path,
                zatoms=self.zatoms,
                coords=self.coords,
                variables=self.variables,
                cross_bonds=list(self.cross_bonds),
                calculation_history=calc_hist,
                viewer_state=viewer_st,
                metadata={"num_atoms": len(self.zatoms)},
            )
            self._remember_file(path)
            self.statusBar().showMessage(f"Saved project session to {os.path.basename(path)}", 5000)
        except Exception as e:
            dialog_service.error(self, "Error Saving Project Bundle", str(e), exc=e)

    def _load_project_bundle_path(self, path: str):
        from .project_bundle import load_project_bundle

        try:
            data = load_project_bundle(path)
            if not data or not data.get("zatoms"):
                dialog_service.error(
                    self, "Error Opening Project", "Invalid or empty project bundle."
                )
                return

            self._push_undo_state()
            self.cross_bonds = set(data.get("cross_bonds", []))
            self.variables = data.get("variables", {})
            self.set_molecule_from_zatoms(data["zatoms"])
            if "calculation_history" in data:
                self.calculation_history = data["calculation_history"]

            self._remember_file(path)
            self.statusBar().showMessage(
                f"Loaded project bundle {os.path.basename(path)} ({len(self.zatoms)} atoms).", 5000
            )
        except Exception as e:
            dialog_service.error(self, "Error Opening Project Bundle", str(e), exc=e)

    def _on_save_zmat(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Z-Matrix File",
            "molecule.zmat",
            "Z-Matrix (*.zmat);;Gaussian Input (*.gjf *.inp);;All Files (*)",
        )
        if path:
            try:
                txt = format_zmatrix_text(self.zatoms, self.variables)
                with open(path, "w") as f:
                    f.write(txt)
                self._remember_file(path)
                self.statusBar().showMessage(f"Saved Z-matrix to {os.path.basename(path)}", 4000)
            except (OSError, IOError) as e:
                dialog_service.error(self, "Error Saving File", str(e), exc=e)

    def _on_save_zmat_format(self, fmt: str):
        default = "molecule_num.zmat" if fmt == "numeric" else "molecule_var.zmat"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Z-Matrix File",
            default,
            "Z-Matrix (*.zmat);;Gaussian Input (*.gjf *.inp);;All Files (*)",
        )
        if not path:
            return
        try:
            if self.variables:
                self.variables = sync_variables_from_atoms(self.zatoms, self.variables)
            if fmt == "numeric":
                txt = format_zmatrix_numeric(self.zatoms)
            else:
                txt = format_zmatrix_variables(self.zatoms, self.variables)
            with open(path, "w") as f:
                f.write(txt)
            self._remember_file(path)
            self.statusBar().showMessage(
                f"Saved Z-matrix ({fmt}) to {os.path.basename(path)}", 4000
            )
        except (OSError, IOError) as e:
            dialog_service.error(self, "Error Saving File", str(e), exc=e)

    def _on_assign_symmetric_bond_variables(self):
        if len(self.zatoms) < 2:
            return
        self._push_undo_state()
        self.variables = assign_symmetric_variables(
            self.zatoms, include_angles=False, include_dihedrals=False
        )
        self.update_geometry_live()
        self.table_widget.load_zatoms(self.zatoms)
        n_bonds = max(0, len(self.zatoms) - 1)
        self.statusBar().showMessage(
            f"Assigned {len(self.variables)} symmetric bond variable(s) for {n_bonds} bonds (angles & dihedrals kept fixed).",
            6000,
        )

    def _on_assign_symmetric_variables(self):
        if len(self.zatoms) < 2:
            return
        self._push_undo_state()
        self.variables = assign_symmetric_variables(self.zatoms)
        self.update_geometry_live()
        self.table_widget.load_zatoms(self.zatoms)
        n_coords = sum(min(i, 3) for i in range(len(self.zatoms)))
        self.statusBar().showMessage(
            f"Assigned {len(self.variables)} symmetric variables for {n_coords} internal coordinates.",
            6000,
        )

    def _on_assign_individual_variables(self):
        if len(self.zatoms) < 2:
            return
        self._push_undo_state()
        clear_variables(self.zatoms)
        zatoms, vars_dict = parse_zmatrix_text(format_zmatrix_variables(self.zatoms, {}))
        for a, b in zip(self.zatoms, zatoms):
            a.dist_var, a.angle_var, a.dihedral_var = b.dist_var, b.angle_var, b.dihedral_var
        self.variables = vars_dict
        self.table_widget.load_zatoms(self.zatoms)
        self._sync_raw_text()
        self.statusBar().showMessage(f"Assigned {len(vars_dict)} individual variables.", 4000)

    def _on_clear_variables(self):
        self._push_undo_state()
        clear_variables(self.zatoms)
        self.variables = {}
        self.table_widget.load_zatoms(self.zatoms)
        self._sync_raw_text()
        self.statusBar().showMessage("Variables cleared; Z-matrix uses numbers.", 4000)

    def _on_export_xyz(self):
        from .controllers import ExportController

        return ExportController(self).export_xyz()

    def _on_export_pdb(self):
        from .controllers import ExportController

        return ExportController(self).export_pdb()

    def _on_export_sdf(self):
        from .controllers import ExportController

        return ExportController(self).export_sdf()

    def _on_export_mol2(self):
        """Export current molecule and bonds to Tripos Mol2 format."""
        from .controllers import ExportController

        return ExportController(self).export_mol2()

    def _on_export_cif(self):
        """Export current molecule and unit cell parameters to standard CIF syntax."""
        from .controllers import ExportController

        return ExportController(self).export_cif()

    def _on_export_html(self):
        """Export current molecule and calculation results to standalone interactive 3D WebGL HTML."""
        from .html_export import generate_interactive_html

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Interactive 3D HTML",
            "molecule.html",
            "HTML Webpage (*.html);;All Files (*)",
        )
        if not path:
            return

        try:
            symbols = [a.symbol for a in self.zatoms]
            coords = self.coords
            bonds = self._current_explicit_bonds()

            # Gather summary details if available
            qm_summary = {}
            res = getattr(self, "_last_qm_res", None) or getattr(self, "_last_qm_result", None)
            if res:
                if getattr(res, "program_name", ""):
                    qm_summary["program"] = res.program_name
                if getattr(res, "trajectory_energies", None) and res.trajectory_energies:
                    qm_summary["energy_ha"] = res.trajectory_energies[-1] / 27.211386245988
                if getattr(res, "dipole_debye", None) is not None:
                    qm_summary["dipole_debye"] = res.dipole_debye
                if getattr(res, "homo_ev", None) is not None:
                    qm_summary["homo_ev"] = res.homo_ev
                if getattr(res, "lumo_ev", None) is not None:
                    qm_summary["lumo_ev"] = res.lumo_ev
                if getattr(res, "vibrational_analysis", None) and hasattr(
                    res.vibrational_analysis, "n_modes"
                ):
                    qm_summary["frequencies_count"] = res.vibrational_analysis.n_modes

            traj = getattr(self, "trajectory_coords", None)
            energies = getattr(self, "trajectory_energies", None)

            title = f"{symbols[0] if symbols else 'Molecule'} System"
            if hasattr(self, "title_override") and self.title_override:
                title = self.title_override

            html_content = generate_interactive_html(
                symbols=symbols,
                coords=coords,
                title=title,
                bonds=bonds,
                trajectory=traj,
                trajectory_energies=energies,
                qm_summary=qm_summary if qm_summary else None,
            )

            with open(path, "w", encoding="utf-8") as f:
                f.write(html_content)

            self.statusBar().showMessage(
                f"Exported interactive 3D HTML to {os.path.basename(path)}", 4000
            )
            res_box = QtWidgets.QMessageBox.information(
                self,
                "HTML Export Complete",
                f"Interactive 3D HTML successfully generated:\n{path}\n\n"
                "This file is completely self-contained and can be opened in any web browser, "
                "tablet, or phone without installing Python.\n\n"
                "Would you like to open it in your default web browser now?",
                QtWidgets.QMessageBox.StandardButton.Open | QtWidgets.QMessageBox.StandardButton.Ok,
                QtWidgets.QMessageBox.StandardButton.Open,
            )
            if res_box == QtWidgets.QMessageBox.StandardButton.Open:
                import webbrowser

                webbrowser.open(f"file://{os.path.abspath(path)}")
        except Exception as e:
            dialog_service.error(self, "Error Exporting HTML", str(e), exc=e)

    def _on_export_reproducibility_bundle(self):
        """Export complete Supporting Information (SI) reproducibility bundle (.zip)."""
        if len(self.zatoms) == 0:
            QtWidgets.QMessageBox.information(
                self,
                "Export SI Bundle",
                "Please build or load a molecule before exporting a reproducibility bundle.",
            )
            return

        from .reproducibility import create_reproducibility_bundle

        default_name = "reproducibility_bundle.zip"
        loaded_path = getattr(self, "current_file_path", None)
        if loaded_path:
            stem = os.path.splitext(os.path.basename(loaded_path))[0]
            default_name = f"{stem}_SI_bundle.zip"

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export SI Reproducibility Bundle",
            os.path.join(self._last_dir(), default_name),
            "ZIP Archives (*.zip);;All Files (*)",
        )
        if not path:
            return

        try:
            symbols = [a.symbol for a in self.zatoms]
            coords = self.coords
            res = getattr(self, "_last_qm_res", None) or getattr(self, "_last_qm_result", None)

            input_path = None
            log_path = None
            if loaded_path and os.path.isfile(loaded_path):
                ext = os.path.splitext(loaded_path)[1].lower()
                if ext in (".com", ".gjf", ".inp", ".in", ".py", ".lowdin"):
                    input_path = loaded_path
                elif ext in (".log", ".out", ".fchk", ".fch", ".molden"):
                    log_path = loaded_path
                    stem = os.path.splitext(loaded_path)[0]
                    for in_ext in (".com", ".gjf", ".inp", ".in"):
                        cand = stem + in_ext
                        if os.path.isfile(cand):
                            input_path = cand
                            break

            title = f"{symbols[0] if symbols else 'Molecule'} System"
            if hasattr(self, "title_override") and self.title_override:
                title = self.title_override
            elif loaded_path:
                title = os.path.splitext(os.path.basename(loaded_path))[0]

            out_zip = create_reproducibility_bundle(
                output_archive_path=path,
                symbols=symbols,
                coords=coords,
                log_result=res,
                log_file_path=log_path,
                input_file_path=input_path,
                job_title=title,
            )
            self.statusBar().showMessage(
                f"Exported SI Reproducibility Bundle to {os.path.basename(out_zip)}", 5000
            )
            QtWidgets.QMessageBox.information(
                self,
                "SI Bundle Exported",
                f"Supporting Information Bundle successfully exported to:\n{out_zip}\n\nIncludes:\n"
                f"• GEOMETRY.xyz (Cartesian coordinates)\n"
                f"• GEOMETRY.zmat (Z-matrix coordinates)\n"
                f"• CALCULATION_SUMMARY.json (Thermochemical & orbital properties)\n"
                f"• COMPUTATIONAL_DETAILS.md (Publication-ready SI methods & tables)\n"
                + (f"• Raw output log: {os.path.basename(log_path)}\n" if log_path else "")
                + (f"• Raw input file: {os.path.basename(input_path)}\n" if input_path else ""),
            )
        except Exception as e:
            dialog_service.error(
                self, "Export Error", f"Failed to export reproducibility bundle:\n{e}", exc=e
            )

    def export_image(
        self,
        path: str,
        transparent: bool = False,
        bg_mode: Optional[str] = None,
        scale: int = 2,
        clean_only: bool = True,
        dpi: int = 300,
    ) -> QtGui.QImage:
        """Render and save a PNG image of the 3D molecule with customizable background (dark, white, or transparent) and embedded DPI metadata."""
        prev_trans = getattr(self.viewer, "transparent_bg", False)
        prev_clean = getattr(self.viewer, "export_clean_mode", False)
        prev_bg_mode = getattr(self.viewer, "bg_color_mode", "dark")
        try:
            self.viewer.transparent_bg = bool(transparent)
            self.viewer.export_clean_mode = bool(clean_only)
            if bg_mode in ("dark", "white"):
                self.viewer.bg_color_mode = bg_mode
            self.viewer.update()
            QtWidgets.QApplication.processEvents()
            if self.viewer.isValid() and self.viewer.context() is not None:
                img = self.viewer.grabFramebuffer()
            else:
                w = max(400, self.viewer.width())
                h = max(300, self.viewer.height())
                img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_ARGB32)
                if transparent:
                    img.fill(QtCore.Qt.GlobalColor.transparent)
                elif bg_mode == "white" or (not transparent and prev_bg_mode == "white"):
                    img.fill(QtCore.Qt.GlobalColor.white)
                else:
                    img.fill(QtGui.QColor(30, 33, 41))
        finally:
            self.viewer.transparent_bg = prev_trans
            self.viewer.export_clean_mode = prev_clean
            self.viewer.bg_color_mode = prev_bg_mode
            self.viewer.update()

        if scale > 1 and not img.isNull():
            img = img.scaled(
                img.width() * scale,
                img.height() * scale,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            )
        if not img.isNull() and dpi > 0:
            dpm = int(dpi / 0.0254)
            img.setDotsPerMeterX(dpm)
            img.setDotsPerMeterY(dpm)

        if path:
            img.save(path, "PNG")
        return img

    def copy_image_to_clipboard(
        self, transparent: bool = True, scale: int = 2, clean_only: bool = True
    ):
        """Quickly render and copy high-resolution viewport image to system clipboard (GaussView/Chemcraft style)."""
        try:
            bg_mode = getattr(self.viewer, "bg_color_mode", "dark")
            img = self.export_image(
                path="",
                transparent=transparent,
                bg_mode=bg_mode,
                scale=scale,
                clean_only=clean_only,
            )
            QtWidgets.QApplication.clipboard().setImage(img)
            self.statusBar().showMessage(
                f"Copied {img.width()}x{img.height()} 3D image to clipboard ({'transparent' if transparent else 'solid'}). Ready to paste!",
                4000,
            )
        except Exception as e:
            log.exception("Unhandled error copying viewport image to clipboard")
            QtWidgets.QMessageBox.warning(self, "Copy Image Failed", str(e))

    def _on_export_svg(self):
        """Export current 3D view as an infinite-resolution Scalable Vector Graphics (SVG) file."""
        from .controllers import ExportController

        ExportController(self).export_svg()

    def _on_export_image(self):
        """Export publication-quality image with custom resolution and background presets."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Export Publication Image (High-DPI PNG)")
        dlg.resize(460, 310)
        layout = QtWidgets.QVBoxLayout(dlg)

        form = QtWidgets.QFormLayout()
        form.setSpacing(12)

        # Journal Presets
        combo_preset = QtWidgets.QComboBox()
        combo_preset.addItem("Custom Scaling / Resolution", None)
        combo_preset.addItem(
            "ACS Single Column (3.25 in / 8.25 cm @ 300 DPI - JACS/JOC)",
            {"scale": 2, "dpi": 300, "bg": "transparent"},
        )
        combo_preset.addItem(
            "ACS Double Column (7.0 in / 17.8 cm @ 300 DPI)",
            {"scale": 4, "dpi": 300, "bg": "transparent"},
        )
        combo_preset.addItem(
            "RSC Single Column (8.3 cm @ 300 DPI - Chem. Sci./PCCP)",
            {"scale": 2, "dpi": 300, "bg": "transparent"},
        )
        combo_preset.addItem(
            "Nature / Springer (89 mm @ 300 DPI)", {"scale": 2, "dpi": 300, "bg": "white"}
        )
        combo_preset.addItem(
            "TOC / Graphical Abstract Square (300 DPI)",
            {"scale": 3, "dpi": 300, "bg": "transparent"},
        )
        combo_preset.addItem(
            "Presentation Slide Widescreen (16:9 @ 300 DPI)",
            {"scale": 3, "dpi": 300, "bg": "transparent"},
        )
        form.addRow("<b>Journal Preset:</b>", combo_preset)

        # Resolution preset
        combo_res = QtWidgets.QComboBox()
        combo_res.addItem("Standard (1x screen resolution, ~96 DPI)", 1)
        combo_res.addItem("High Quality (2x, ~200 DPI - Presentations)", 2)
        combo_res.addItem("Publication Print (4x, ~400 DPI - Journal figures)", 4)
        combo_res.addItem("Ultra-High Resolution (8x, ~800 DPI)", 8)
        combo_res.setCurrentIndex(1)  # Default 2x
        form.addRow("<b>Resolution:</b>", combo_res)

        # DPI metadata
        combo_dpi = QtWidgets.QComboBox()
        combo_dpi.addItem("300 DPI (Standard Journal Submission)", 300)
        combo_dpi.addItem("600 DPI (High-Density Print / Line Art)", 600)
        combo_dpi.addItem("150 DPI (Web & Screen)", 150)
        combo_dpi.addItem("72 DPI (Standard Web)", 72)
        form.addRow("<b>Physical DPI:</b>", combo_dpi)

        # Background mode
        combo_bg = QtWidgets.QComboBox()
        combo_bg.addItem("Transparent Background (Recommended for papers/slides)", "transparent")
        combo_bg.addItem("Pure White Background (Print)", "white")
        combo_bg.addItem("Dark Background (Current Viewport Theme)", "dark")
        form.addRow("<b>Background:</b>", combo_bg)

        # Clean mode
        chk_clean = QtWidgets.QCheckBox("Hide selection rings, labels, and coordinate axes")
        chk_clean.setChecked(True)
        form.addRow("Clean Graphics:", chk_clean)

        def _on_preset_selected(idx):
            data = combo_preset.itemData(idx)
            if data:
                scale_val = data.get("scale", 2)
                dpi_val = data.get("dpi", 300)
                bg_val = data.get("bg", "transparent")
                for i in range(combo_res.count()):
                    if combo_res.itemData(i) == scale_val:
                        combo_res.setCurrentIndex(i)
                        break
                for i in range(combo_dpi.count()):
                    if combo_dpi.itemData(i) == dpi_val:
                        combo_dpi.setCurrentIndex(i)
                        break
                for i in range(combo_bg.count()):
                    if combo_bg.itemData(i) == bg_val:
                        combo_bg.setCurrentIndex(i)
                        break

        combo_preset.currentIndexChanged.connect(_on_preset_selected)

        layout.addLayout(form)
        layout.addSpacing(10)

        # Action Buttons
        btn_box = QtWidgets.QHBoxLayout()
        btn_box.addStretch()
        btn_cancel = QtWidgets.QPushButton("Cancel")
        btn_cancel.clicked.connect(dlg.reject)
        btn_box.addWidget(btn_cancel)

        btn_save = QtWidgets.QPushButton("💾 Save Image...")
        btn_save.setStyleSheet(
            "background-color: #2563eb; color: white; font-weight: bold; padding: 6px 14px;"
        )
        btn_save.clicked.connect(dlg.accept)
        btn_box.addWidget(btn_save)

        layout.addLayout(btn_box)

        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        scale_factor = int(combo_res.currentData())
        dpi_val = int(combo_dpi.currentData())
        bg_choice = combo_bg.currentData()
        clean_only = chk_clean.isChecked()

        default_path = (
            os.path.join(self._last_dir(), "molecule.png") if self._last_dir() else "molecule.png"
        )
        path, sel_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Image File",
            default_path,
            "PNG Image (*.png);;Scalable Vector Graphics (*.svg);;All Files (*)",
        )
        if not path:
            return

        if path.lower().endswith(".svg") or "svg" in sel_filter.lower():
            if not path.lower().endswith(".svg"):
                path += ".svg"
            try:
                from .svg_exporter import export_molecule_svg

                symbols = [a.symbol for a in self.zatoms]
                coords = np.array(self.coords, copy=True)
                bonds = (
                    self._current_explicit_bonds()
                    if hasattr(self, "_current_explicit_bonds")
                    else getattr(self, "bonds", [])
                )
                bg = (
                    "transparent"
                    if bg_choice == "transparent"
                    else ("#ffffff" if bg_choice == "white" else "#111827")
                )
                svg_data = export_molecule_svg(
                    symbols,
                    coords,
                    bonds=bonds,
                    background=bg,
                    dark_mode=(bg_choice == "dark"),
                )
                with open(path, "w", encoding="utf-8") as f:
                    f.write(svg_data)
                self.statusBar().showMessage(
                    f"Exported publication vector SVG to {os.path.basename(path)}", 4000
                )
                return
            except Exception as e:
                dialog_service.error(
                    self, "Export SVG Error", f"Failed to export SVG vector file:\n{e}", exc=e
                )
                return

        if not path.lower().endswith(".png"):
            path += ".png"

        transparent = bg_choice == "transparent"
        bg_mode = "white" if bg_choice == "white" else "dark"
        try:
            img = self.export_image(
                path,
                transparent=transparent,
                bg_mode=bg_mode,
                scale=scale_factor,
                clean_only=clean_only,
                dpi=dpi_val,
            )

            self._remember_file(path)
            self.statusBar().showMessage(
                f"Exported {img.width()}x{img.height()} ({bg_choice}, {scale_factor}x) PNG to {os.path.basename(path)}",
                5000,
            )
        except Exception as e:
            dialog_service.error(self, "Error Exporting Image", str(e), exc=e)

    def _on_show_shortcuts(self):
        """Display an interactive dialog showing keyboard and mouse shortcuts with search filter."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("AgyMol - Keyboard & Mouse Shortcuts")
        dlg.resize(750, 560)
        layout = QtWidgets.QVBoxLayout(dlg)

        header = QtWidgets.QLabel(
            "<h3>⌨️ Keyboard & Mouse Controls</h3><p style='color: #94a3b8;'>Search or browse shortcuts below:</p>"
        )
        layout.addWidget(header)

        filter_edit = QtWidgets.QLineEdit()
        filter_edit.setPlaceholderText(
            "🔍 Type to filter shortcuts (e.g. bond, select, rotate, delete)..."
        )
        layout.addWidget(filter_edit)

        table = QtWidgets.QTableWidget()
        table.setColumnCount(3)
        table.setHorizontalHeaderLabels(["Key / Action", "Description", "Context / Category"])
        table.horizontalHeader().setStretchLastSection(True)
        table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        layout.addWidget(table)

        shortcuts_data = [
            ("Left-Click & Drag (Canvas)", "Orbit / rotate 3D camera", "3D Navigation"),
            ("Right-Click & Drag", "Pan camera in screen plane", "3D Navigation"),
            ("Scroll Wheel / Middle Drag", "Zoom in / out", "3D Navigation"),
            ("Space", "Reset camera view & auto-center molecule", "3D Navigation"),
            ("F5", "Toggle Perspective vs Orthographic projection", "3D Navigation"),
            ("Tab", "Toggle ✏️ Build/Draw mode vs 🔍 Inspect/Measure mode", "Modes"),
            (
                "Left-Drag from Atom (Build)",
                "Sprout new bond / atom or close ring to target atom",
                "Building",
            ),
            ("Double-Click Canvas / Atom", "Paste current element or fragment", "Building"),
            (
                "Double-Click Bond",
                "Cycle bond order (Single -> Double -> Triple -> Aromatic)",
                "Building",
            ),
            (
                "1 / 2 / 3 (with bond selected)",
                "Set bond order to Single, Double, or Triple",
                "Building",
            ),
            (
                "C, H, O, N, S, P, F, B, I, X",
                "Select element brush (or mutate selected atom in Build mode)",
                "Building",
            ),
            (
                "Shift + C, Shift + S, Shift + B",
                "Select Cl (Chlorine), Si (Silicon), or Br (Bromine)",
                "Building",
            ),
            ("Delete / Backspace", "Delete all currently selected atoms / bonds", "Editing"),
            (
                "Shift + Click / Ctrl + Click",
                "Multi-select atoms to measure Distance, Angle, or Dihedral",
                "Selection",
            ),
            ("Shift + Drag (Canvas)", "Rubber-band box selection", "Selection"),
            (
                "Ctrl + Left-Drag Atom(s)",
                "Translate selected atom(s) in camera plane",
                "Manipulation",
            ),
            (
                "Alt + Left-Drag (>= 2 atoms)",
                "Rotate selected subgroup in 3D around its centroid",
                "Manipulation",
            ),
            (
                "Alt + Left-Drag on Bond",
                "Interactive 3D dihedral / rotamer torsion twist",
                "Manipulation",
            ),
            ("Ctrl+Z / Ctrl+Y", "Undo / Redo last geometry modification", "History"),
            (
                "Ctrl+O",
                "Universal file opener (.out, .xyz, .molden, .cube, .zmat, .inp)",
                "File I/O",
            ),
            ("Ctrl+S", "Save Z-Matrix (.zmat)", "File I/O"),
            ("Ctrl+C / Ctrl+V", "Copy selected atoms / Paste molecule into 3D space", "Clipboard"),
            ("Ctrl+K", "Flush clipboard memory", "Clipboard"),
            ("Ctrl+M", "Quick Optimize Geometry (Force Field / xTB)", "Tools"),
            ("Ctrl+W", "Open Molecular Cycle Welder & Peri-Annulation Studio", "Building"),
            (
                "Ctrl+Alt+P",
                "1-Click 3D Electrostatic Potential (ESP) Mapped Density Surface",
                "Surfaces",
            ),
            ("Ctrl+Alt+O", "Molecular Orbitals & Volumetric Isosurfaces Studio", "Surfaces"),
            ("Ctrl+E", "Export high-resolution PNG image", "Export"),
            ("F1", "Open this Keyboard & Mouse Shortcuts dialog", "Help"),
            ("F2", "View and search active QM Calculation Output Log", "Help"),
            ("F3", "View internal Diagnostic Log (agymolden.log)", "Help"),
            ("Shift+F1", "Open complete User Manual (USER_MANUAL.md)", "Help"),
            ("Esc", "Clear active 3D orbital/isosurface or cancel picking", "General"),
        ]

        def _populate(text=""):
            q = text.strip().lower()
            table.setRowCount(0)
            for key, desc, cat in shortcuts_data:
                if not q or (q in key.lower() or q in desc.lower() or q in cat.lower()):
                    row = table.rowCount()
                    table.insertRow(row)
                    item_key = QtWidgets.QTableWidgetItem(key)
                    item_key.setFont(QtGui.QFont("Monospace", 9, QtGui.QFont.Weight.Bold))
                    table.setItem(row, 0, item_key)
                    table.setItem(row, 1, QtWidgets.QTableWidgetItem(desc))
                    table.setItem(row, 2, QtWidgets.QTableWidgetItem(cat))

        _populate()
        filter_edit.textChanged.connect(_populate)

        btn_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        btn_box.rejected.connect(dlg.reject)
        layout.addWidget(btn_box)
        dlg.exec()

    def _on_view_diagnostic_log(self):
        """Open a dedicated dialog displaying the internal session log file (agymolden.log)."""
        import os

        from . import _log_file_path

        log_path = _log_file_path()
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("AgyMol - Diagnostic Log")
        dlg.resize(800, 520)
        layout = QtWidgets.QVBoxLayout(dlg)

        header_lbl = QtWidgets.QLabel(f"<b>Session Log File:</b> <code>{log_path}</code>")
        header_lbl.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(header_lbl)

        txt_edit = QtWidgets.QPlainTextEdit()
        txt_edit.setReadOnly(True)
        txt_edit.setFont(QtGui.QFont("Monospace", 9))
        layout.addWidget(txt_edit)

        if os.path.exists(log_path):
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    txt_edit.setPlainText(f.read())
                txt_edit.verticalScrollBar().setValue(txt_edit.verticalScrollBar().maximum())
            except Exception as e:
                txt_edit.setPlainText(f"Error reading log file: {e}")
        else:
            txt_edit.setPlainText(
                f"Log file does not exist yet at:\n{log_path}\n(Logs will appear here once warnings or errors occur)."
            )

        btn_row = QtWidgets.QHBoxLayout()
        btn_refresh = QtWidgets.QPushButton("🔄 Refresh")

        def _refresh():
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    txt_edit.setPlainText(f.read())
                txt_edit.verticalScrollBar().setValue(txt_edit.verticalScrollBar().maximum())

        btn_refresh.clicked.connect(_refresh)
        btn_row.addWidget(btn_refresh)

        btn_copy = QtWidgets.QPushButton("📋 Copy Full Log")

        def _copy():
            QtWidgets.QApplication.clipboard().setText(txt_edit.toPlainText())
            QtWidgets.QMessageBox.information(dlg, "Copied", "Log contents copied to clipboard!")

        btn_copy.clicked.connect(_copy)
        btn_row.addWidget(btn_copy)

        btn_row.addStretch()
        btn_close = QtWidgets.QPushButton("Close")
        btn_close.clicked.connect(dlg.reject)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

        dlg.exec()

    def _on_export_diagnostic_bundle(self):
        """Export sanitized environment, QM engine status, and log file to a .zip bundle."""
        from .diagnostic_bundle import export_diagnostic_bundle

        default_path = os.path.join(self._last_dir(), "agymolden_diagnostics.zip")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Diagnostic Bundle",
            default_path,
            "ZIP Archive (*.zip);;All Files (*)",
        )
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        try:
            saved = export_diagnostic_bundle(path)
            self.statusBar().showMessage(
                f"Exported diagnostic bundle to {os.path.basename(saved)}", 4500
            )
            dialog_service.info(
                self,
                "Diagnostic Bundle Exported",
                f"Saved sanitized diagnostic bundle to:\n{saved}",
            )
        except Exception as e:
            dialog_service.error(self, "Diagnostic Export Error", str(e), exc=e)

    def _on_open_example_gallery(self):
        """Open the Example Molecule & Calculation Gallery."""
        from .dialog_example_gallery import ExampleGalleryDialog

        dlg = ExampleGalleryDialog(self)
        dlg.exec()

    def _on_open_onboarding_tour(self):
        """Open the interactive quick tour and onboarding guide."""
        from .dialog_onboarding import OnboardingTourDialog

        dlg = OnboardingTourDialog(self)
        dlg.exec()

    def _check_first_run_tour(self):
        """Prompt onboarding tour on first launch if not previously dismissed or disabled."""
        import os

        if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("AGYMOLDEN_HEADLESS"):
            return
        settings = QtCore.QSettings("AgyMolden", "Preferences")
        if settings.value("show_onboarding_on_startup", True, type=bool) and not settings.value(
            "has_seen_onboarding_tour", False, type=bool
        ):
            self._on_open_onboarding_tour()

    def _on_open_manual(self):
        """Open USER_MANUAL.md with the system's default viewer."""
        from .resources import find_resource

        path = find_resource("USER_MANUAL.md")
        if path is None:
            QtWidgets.QMessageBox.information(self, "User Manual", "USER_MANUAL.md was not found.")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def _on_about(self):
        from . import __version__

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("About agymol")
        dlg.setMinimumSize(460, 360)
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            dlg.resize(min(580, int(avail.width() * 0.8)), min(520, int(avail.height() * 0.8)))
        else:
            dlg.resize(560, 480)

        layout = QtWidgets.QVBoxLayout(dlg)
        browser = QtWidgets.QTextBrowser(dlg)
        browser.setOpenExternalLinks(True)
        browser.setHtml(
            f"<h3>agymol (AgyMol) v{__version__}</h3>"
            "<p>Created in <b>Antigravity</b> by <b>Prof. Andrés Reyes</b>,<br>"
            "Department of Chemistry, <b>Universidad Nacional de Colombia</b>.</p>"
            "<p><b>agymol</b> is a cross-platform 3D molecular modeling, quantum chemistry, "
            "and chemical-education workbench. Originally inspired by Molden's Z-matrix workflow, "
            "it has grown into a full interactive environment for teaching and research:</p>"
            "<ul>"
            "<li><b>3D Builder &amp; Z-Matrix Editor:</b> Interactive 3D/2D construction, internal-coordinate sliders, "
            "symmetry detection, Mulliken alignment, and Point Group Character Tables.</li>"
            "<li><b>Wavefunction &amp; Real-Space Analysis:</b> Volumetric Molecular Orbitals, MO Energy Ladder, "
            "Electron Density, ESP, ELF/LOL, and NCI/RDG isosurfaces.</li>"
            "<li><b>Spectroscopy &amp; Vibrations:</b> Normal-mode animation, IR/Raman, UV-Vis, NMR, and DOS spectra, "
            "plus isotopologue/KIE analysis.</li>"
            "<li><b>Multi-Engine QM Studio:</b> Input generation, execution, live convergence tracking, and "
            "QC Doctor diagnostics for ORCA, Gaussian, PySCF, xTB, and openLOWDIN.</li>"
            "<li><b>Built-in Teaching Tools:</b> Full-window Wacom stylus annotation (<code>F8</code>) "
            "and detachable, resizable analysis panels.</li>"
            "</ul>"
            "<p>Licensed under the <b>MIT License</b> &middot; "
            "<a href='https://github.com/eiktdmo/agymolden'>github.com/eiktdmo/agymolden</a></p>"
        )
        layout.addWidget(browser)
        btn_close = QtWidgets.QPushButton("Close", dlg)
        btn_close.clicked.connect(dlg.accept)
        layout.addWidget(btn_close, alignment=QtCore.Qt.AlignmentFlag.AlignRight)
        dlg.exec()

    def _on_create_desktop_shortcut(self):
        """Create a native Desktop or Application Menu shortcut for AgyMol without standalone binaries."""
        import stat
        import sys

        py_exe = sys.executable
        home = os.path.expanduser("~")
        desktop_dir = os.path.join(home, "Desktop")
        if not os.path.isdir(desktop_dir):
            desktop_dir = home

        # 1. Linux: .desktop file
        if sys.platform.startswith("linux"):
            from .cli import _linux_desktop_dir, _mark_desktop_trusted

            desktop_dir = _linux_desktop_dir()
            if not os.path.isdir(desktop_dir):
                desktop_dir = home
            desktop_file = os.path.join(desktop_dir, "AgyMol.desktop")
            data_home = os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
            app_menu_dir = os.path.join(data_home, "applications")
            os.makedirs(app_menu_dir, exist_ok=True)
            app_menu_file = os.path.join(app_menu_dir, "agymolden.desktop")

            pkg_dir = os.path.dirname(os.path.abspath(__file__))
            icon_path = os.path.join(pkg_dir, "icons", "app_icon.png")
            if not os.path.isfile(icon_path):
                icon_path = os.path.join(pkg_dir, "icons", "app.png")

            content = f"""[Desktop Entry]
Version=1.0
Type=Application
Name=AgyMol
Comment=Quantum Chemistry & Molecular Builder Workbench
Exec="{py_exe}" -m agymolden %f
Icon={icon_path if os.path.isfile(icon_path) else "applications-science"}
Terminal=false
Categories=Science;Chemistry;Education;
MimeType=chemical/x-molden;chemical/x-xyz;chemical/x-pdb;
StartupNotify=true
"""
            try:
                # Write to desktop
                with open(desktop_file, "w", encoding="utf-8") as f:
                    f.write(content)
                os.chmod(desktop_file, os.stat(desktop_file).st_mode | stat.S_IEXEC)
                _mark_desktop_trusted(desktop_file)

                # Write to applications menu
                with open(app_menu_file, "w", encoding="utf-8") as f:
                    f.write(content)
                os.chmod(app_menu_file, os.stat(app_menu_file).st_mode | stat.S_IEXEC)

                QtWidgets.QMessageBox.information(
                    self,
                    "Desktop Shortcut Created",
                    f"Successfully created shortcut and App Menu entry:\n• {desktop_file}\n• {app_menu_file}\n\nAgyMol is now integrated into your OS launcher and Desktop!",
                )
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Shortcut Error", f"Could not write desktop shortcut: {e}"
                )

        # 2. Windows: .bat or VBScript shortcut
        elif sys.platform.startswith("win"):
            bat_file = os.path.join(desktop_dir, "AgyMol.bat")
            try:
                with open(bat_file, "w", encoding="utf-8") as f:
                    f.write(f'@echo off\nstart "" "{py_exe}" -m agymolden %*\n')
                QtWidgets.QMessageBox.information(
                    self,
                    "Desktop Shortcut Created",
                    f"Successfully created shortcut:\n{bat_file}\n\nYou can now double-click it on your Desktop.",
                )
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Shortcut Error", f"Could not write desktop shortcut: {e}"
                )

        # 3. macOS: .command shell shortcut
        elif sys.platform == "darwin":
            cmd_file = os.path.join(desktop_dir, "AgyMol.command")
            try:
                with open(cmd_file, "w", encoding="utf-8") as f:
                    f.write(f'#!/bin/bash\nexec "{py_exe}" -m agymolden "$@"\n')
                os.chmod(cmd_file, os.stat(cmd_file).st_mode | stat.S_IEXEC)
                QtWidgets.QMessageBox.information(
                    self,
                    "Desktop Shortcut Created",
                    f"Successfully created shortcut:\n{cmd_file}\n\nYou can now double-click it on your Desktop.",
                )
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Shortcut Error", f"Could not write desktop shortcut: {e}"
                )
        else:
            QtWidgets.QMessageBox.information(
                self, "Desktop Shortcut", f"Platform {sys.platform} not supported."
            )
