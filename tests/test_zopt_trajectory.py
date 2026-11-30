"""Regression: newBRORSEN ZOPT (Z-matrix, energy-only) logs print only the Z-matrix
variables per energy evaluation; the parser must rebuild real trajectory frames from
the input's Z-matrix (dropping dummy atoms) instead of interpolating start -> final."""
import numpy as np

from agymolden.qm_log_parser import parse_qm_logfile

INP = """! OPT CCSD(T) POSITRON DF
%opt_engine zopt
%jobname zjob
* zmat -3 1
X
Cl 1 R1
Cl 1 R1 2 180.0
F 1 R2 2 90.0 3 -180.0
R1 = 2.10
R2 = 2.80
*
"""

OUT = """newBRORSEN v04.10
  input: zjob.inp
============================== ZOPT: Z-MATRIX ENERGY-ONLY OPTIMIZER ==============================
  Eval   1 [computed] R1=2.100000  R2=2.800000   E = -1019.8600000000 Ha   (start; 10.0 s)  <- best
  Eval   2 [computed] R1=2.120000  R2=2.800000   E = -1019.8590000000 Ha   (pattern +1; 10.0 s)
  Eval   3 [computed] R1=2.050000  R2=3.200000   E = -1019.8700000000 Ha   (model step; 10.0 s)  <- best
  Eval   4 [computed] R1=2.010000  R2=4.490000   E = -1019.8760000000 Ha   (model step; 10.0 s)  <- best
"""


def test_zopt_frames_rebuilt_from_zmatrix(tmp_path):
    (tmp_path / "zjob.inp").write_text(INP)
    out = tmp_path / "zjob.out"
    out.write_text(OUT)
    res = parse_qm_logfile(str(out))
    assert res.symbols == ["Cl", "Cl", "F"]
    assert len(res.trajectory_coords) == 3  # start + two improving evals, rejected probe skipped
    ha = 27.211386245988
    assert np.allclose(np.array(res.trajectory_energies) / ha, [-1019.86, -1019.87, -1019.876])
    for frame, (r1, r2) in zip(res.trajectory_coords, [(2.10, 2.80), (2.05, 3.20), (2.01, 4.49)]):
        assert np.isclose(np.linalg.norm(frame[0] - frame[1]), 2 * r1, atol=1e-6)
        assert np.isclose(np.linalg.norm(frame[0] - frame[2]), np.hypot(r1, r2), atol=1e-6)
