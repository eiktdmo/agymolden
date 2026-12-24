"""Regression tests for AgyMolden companion IPC and QC Doctor diagnostics."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PyQt6 import QtWidgets


class TestCompanionAndDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_diagnose_qm_error_explicit_engine_and_orca_mpi_shadowing(self) -> None:
        from agymolden.calc_runner.diagnostics import diagnose_qm_error

        # Gaussian log mentioning 'xtb' must dispatch to Gaussian, not xtb
        g_log = "Running Gaussian 16 on xtb_preopt\nError termination via Lnk1e in l502.exe\n"
        res_g = diagnose_qm_error(g_log, engine="gaussian")
        self.assertIsNotNone(res_g)
        self.assertIn("Gaussian", res_g.title)

        # Parallel ORCA log with Open MPI startup + SCF failure must diagnose SCF, not MPI
        o_log = "mpirun -np 4 orca\nOpen MPI 4.1.1\nSCF NOT CONVERGED AFTER 125 CYCLES\n"
        res_o = diagnose_qm_error(o_log, engine="orca")
        self.assertIsNotNone(res_o)
        self.assertIn("SCF", res_o.title)

    def test_patch_input_file_psi4_no_double_set_and_gaussian_mem(self) -> None:
        from agymolden.calc_runner.diagnostics import (
            QMDiagnosticResult,
            patch_input_file_with_remedy,
        )

        with tempfile.TemporaryDirectory() as td:
            p4 = Path(td) / "calc.in"
            p4.write_text("molecule { H 0 0 0\n H 0 0 0.74 }\n", encoding="utf-8")
            diag_p4 = QMDiagnosticResult(
                "SCF", "fail", "fix", suggested_keywords={"scf": "set maxiter 150\n   set soscf true"}
            )
            self.assertTrue(patch_input_file_with_remedy(str(p4), diag_p4, engine="psi4"))
            txt = p4.read_text(encoding="utf-8")
            self.assertNotIn("set set ", txt)
            self.assertIn("set maxiter 150", txt)
            self.assertIn("set soscf true", txt)
            # Re-running returns False (unchanged)
            self.assertFalse(patch_input_file_with_remedy(str(p4), diag_p4, engine="psi4"))

            gjf = Path(td) / "calc.gjf"
            gjf.write_text("#p B3LYP/6-31G*\n\ntitle\n\n0 1\nH 0 0 0\n", encoding="utf-8")
            diag_g = QMDiagnosticResult("Mem", "oom", "fix", suggested_keywords={"mem": "%mem=8GB"})
            self.assertTrue(patch_input_file_with_remedy(str(gjf), diag_g, engine="gaussian"))
            self.assertTrue(gjf.read_text(encoding="utf-8").startswith("%mem=8GB\n"))

    def test_companion_no_personal_paths_and_venv_resolution(self) -> None:
        from agymolden import companion

        src = Path(companion.__file__).read_text(encoding="utf-8")
        self.assertNotIn("Insync", src)

        with tempfile.TemporaryDirectory() as td:
            ag_dir = Path(td) / "agemacs"
            (ag_dir / ".venv" / "bin").mkdir(parents=True)
            py = ag_dir / ".venv" / "bin" / "python"
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            (ag_dir / "editor.py").write_text("print('hi')\n", encoding="utf-8")
            with unittest.mock.patch.dict(os.environ, {"AGEMACS_DIR": str(ag_dir)}):
                with unittest.mock.patch("shutil.which", return_value=None):
                    cmd = companion.find_agemacs_command()
                    if os.name != "nt":
                        self.assertEqual(cmd, ([str(py), str(ag_dir / "editor.py")], str(ag_dir)))


if __name__ == "__main__":
    unittest.main()
