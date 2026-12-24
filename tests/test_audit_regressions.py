import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agymolden import cdft, companion, qm_log_parser, thermochemistry, volumetric_io
from agymolden.calc_runner.pipeline import ChainedWorkflowPipeline, WorkflowStageConfig
from agymolden.qm_input_generator import QMCalculationParameters


class TestAgyMolAuditRegressions(unittest.TestCase):
    def test_thermochemistry_extract_species_reads_vibrational_analysis(self) -> None:
        class _DummyVA:
            frequencies = [-325.4, 120.0, 1500.0]

        class _DummyRes:
            trajectory_energies = [-2077.5]
            vibrational_analysis = _DummyVA()
            zpe_ha = 0.05
            enthalpy_ha = -76.3
            gibbs_ha = -76.35

        with patch("agymolden.qm_log_parser.parse_qm_logfile", return_value=_DummyRes()):
            sp = thermochemistry.extract_species_from_log_file("/tmp/ts.log", role="ts")
        self.assertAlmostEqual(sp.imaginary_freq_cm1, 325.4, places=2)

    def test_cdft_finite_difference_fukui_signs(self) -> None:
        # Neutral: [0, 0], Cation (lost e-): [+0.7, +0.3], Anion (gained e-): [-0.2, -0.8]
        loc = cdft.compute_condensed_fukui(
            symbols=["C", "O"],
            coords=np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]),
            charges_neutral=[0.0, 0.0],
            charges_cation=[0.7, 0.3],
            charges_anion=[-0.2, -0.8],
        )
        # f- = q(N-1) - q(N) -> [0.7, 0.3]
        # f+ = q(N) - q(N+1) -> [0.2, 0.8]
        self.assertAlmostEqual(loc.f_minus[0], 0.7, places=6)
        self.assertAlmostEqual(loc.f_plus[1], 0.8, places=6)
        # C has f- > f+ (dual < 0), O has f+ > f- (dual > 0)
        self.assertLess(loc.dual_descriptor[0], 0.0)
        self.assertGreater(loc.dual_descriptor[1], 0.0)

    def test_fchk_ignores_cartesian_force_constants(self) -> None:
        fchk_txt = """Test Opt Freq
SP RHF 6-31G
Number of atoms                            I                2
Atomic numbers                             I   N=           2
           6           8
Current cartesian coordinates              R   N=           6
  0.00000000E+00  0.00000000E+00  0.00000000E+00  2.26767135E+00  0.00000000E+00  0.00000000E+00
Cartesian Gradient                         R   N=           6
  1.00000000E-03  0.00000000E+00  0.00000000E+00 -1.00000000E-03  0.00000000E+00  0.00000000E+00
Cartesian Force Constants                  R   N=           6
  9.99000000E+00  8.88000000E+00  7.77000000E+00  6.66000000E+00  5.55000000E+00  4.44000000E+00
Total Energy                               R               -1.12700000E+02
"""
        with tempfile.NamedTemporaryFile("w", suffix=".fchk", delete=False) as tf:
            tf.write(fchk_txt)
            path = tf.name
        try:
            res = qm_log_parser.parse_qm_logfile(path)
            self.assertIsNotNone(res)
            self.assertIsNotNone(res)
            self.assertEqual(len(res.symbols), 2)
        finally:
            os.remove(path)

    def test_cube_parser_supports_negative_angstrom_voxels(self) -> None:
        cube_txt = """Title
Comment
    1   0.000000   0.000000   0.000000
   -2   0.500000   0.000000   0.000000
   -2   0.000000   0.500000   0.000000
   -2   0.000000   0.000000   0.500000
    1   1.000000   0.000000   0.000000   0.000000
  0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8
"""
        with tempfile.NamedTemporaryFile("w", suffix=".cube", delete=False) as tf:
            tf.write(cube_txt)
            path = tf.name
        try:
            vol = volumetric_io.parse_cube_file(path)
            self.assertEqual((vol.voxels_x, vol.voxels_y, vol.voxels_z), (2, 2, 2))
            self.assertAlmostEqual(float(vol.step_x[0]), 0.5, places=6)
        finally:
            os.remove(path)

    def test_pipeline_abort_uses_stop_job(self) -> None:
        class _DummyRunner:
            def __init__(self) -> None:
                self.stopped = False

            def stop_job(self) -> None:
                self.stopped = True

        pipe = ChainedWorkflowPipeline(
            code_key="orca",
            symbols=["H", "H"],
            initial_coords=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
            base_params=QMCalculationParameters(),
            stages=[WorkflowStageConfig("Opt", "Opt")],
            work_dir=tempfile.gettempdir(),
        )
        runner = _DummyRunner()
        pipe.active_runner = runner
        pipe.abort()
        self.assertTrue(runner.stopped)

    def test_companion_open_in_agydesk_and_reveal_in_agyfiles(self) -> None:
        with patch("agymolden.companion._send_local_ipc", return_value=True) as mock_ipc:
            self.assertEqual(companion.open_in_agydesk("/tmp", tab="duplicates"), "ipc")
            mock_ipc.assert_called_with(
                "agydesk_companion_ipc", {"action": "search", "root": "/tmp", "tab": "duplicates"}
            )
            self.assertEqual(companion.reveal_in_agyfiles("/tmp/a.xyz"), "ipc")
            mock_ipc.assert_called_with(
                "agyfiles_companion_ipc", {"action": "reveal", "path": "/tmp/a.xyz"}
            )


if __name__ == "__main__":
    unittest.main()
