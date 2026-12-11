"""Regression tests for newBRORSEN v04.11/v04.12 features in brorsen_builder."""

from agymolden.brorsen_builder.generator import BrorsenInputGenerator, BrorsenStage
from agymolden.zmatrix import ZAtom


def test_v0412_directives_generation_and_roundtrip():
    gen = BrorsenInputGenerator()
    st1 = gen.stages[0]
    st1.run_type = "OPT"
    st1.method = "CCSD(T)"
    st1.sector = "ELECTRONIC"
    st1.reference = "UHF"
    st1.opt_engine = "GEOMETRIC"
    st1.opt_hessian = "previous"

    st2 = gen.add_stage()
    st2.run_type = "OPT"
    st2.method = "CCSD"
    st2.sector = "POSITRON"
    st2.cholesky = "1e-6"
    st2.opt_engine = "ZOPT"
    st2.zopt_curvature = "previous"
    st2.zopt_watch = False
    st2.zopt_fallback = "geometric"

    text = gen.generate_input_text(
        symbols=["H", "F"],
        coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.92)],
    )

    assert "UHF" in text
    assert "%opt_hessian previous" in text
    assert "%cholesky 1e-6" in text
    assert "%zopt_curvature previous" in text
    assert "%zopt_watch false" in text
    assert "%zopt_fallback geometric" in text

    # Round-trip parse
    stages, _ = gen.load_from_text(text)
    assert len(stages) >= 2
    assert stages[0].reference == "UHF"
    assert stages[0].opt_hessian == "previous"
    assert stages[-1].cholesky == "1e-6"
    assert stages[-1].zopt_curvature == "previous"
    assert stages[-1].zopt_watch is False
    assert stages[-1].zopt_fallback == "geometric"


def test_v0412_defaults_not_emitted():
    st = BrorsenStage()
    bang = st.build_bang_line()
    assert "RHF" not in bang
    assert "UHF" not in bang

    directives = "\n".join(st.generate_directives(final_opt=True))
    assert "%cholesky" not in directives
    assert "%opt_hessian" not in directives
    assert "%zopt_curvature" not in directives
    assert "%zopt_watch" not in directives
    assert "%zopt_fallback" not in directives


def test_newbrorsen_in_qm_generators():
    import numpy as np

    from agymolden.qm_input_generator import QM_GENERATORS, QMCalculationParameters

    assert "newBRORSEN (Positron / NEO)" in QM_GENERATORS
    gen = QM_GENERATORS["newBRORSEN (Positron / NEO)"]()
    params = QMCalculationParameters(
        job_type="Geometry Optimization",
        method="CCSD",
        basis="def2-tzvp",
        charge=0,
        multiplicity=1,
        n_procs=4,
        memory_gb=4,
    )
    out = gen.generate_input(["H", "F"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]]), params)
    assert "! OPT CCSD ELECTRONIC DF Angs" in out
    assert "%basis def2-tzvp" in out
    assert "%nprocs 4" in out


def test_qm_dialog_detect_qm_input_metadata():
    from agymolden.dialog_qm_input import QMCalculationDialog

    brorsen_inp = (
        "! OPT CCSD POSITRON DF Angs\n"
        "%charge -1\n"
        "%mult 2\n"
        "%nprocs 8\n"
        "%basis aug-cc-pvdz\n"
        "%n_pos 1\n"
    )
    meta = QMCalculationDialog._detect_qm_input_metadata(brorsen_inp, "test.inp")
    assert meta["code"] == "newBRORSEN (Positron / NEO)"
    assert meta["charge"] == -1
    assert meta["mult"] == 2
    assert meta["nprocs"] == 8
    assert meta["basis"] == "aug-cc-pvdz"
    assert meta["method"] == "CCSD"
    assert meta["job_type"] == "Optimization (Opt)"

    brorsen_ccsdt = "! OPT CCSD(T) ELECTRONIC DF Angs\n%charge -1\n%mult 1\n%basis aug-cc-pvtz\n"
    meta_ccsdt = QMCalculationDialog._detect_qm_input_metadata(brorsen_ccsdt, "ccsdt.inp")
    assert meta_ccsdt["method"] == "CCSD(T)"
    assert meta_ccsdt["code"] == "newBRORSEN (Positron / NEO)"

    orca_inp = "# c2h4 scan\n! B3LYP def2-SVP Opt\n%pal nprocs 4 end\n%maxcore 2000\n* xyz 0 1\nH 0 0 0\n*\n"
    meta_orca = QMCalculationDialog._detect_qm_input_metadata(orca_inp, "c2h4scan.inp")
    assert meta_orca["code"] == "ORCA (5.x/6.x)"
    assert meta_orca["charge"] == 0
    assert meta_orca["mult"] == 1
    assert meta_orca["nprocs"] == 4
    assert meta_orca["memory_gb"] == 2
    assert meta_orca["method"] == "B3LYP"
    assert meta_orca["basis"] == "def2-SVP"
    assert meta_orca["job_type"] == "Optimization (Opt)"

    marked = "! agymol-qm-code: Gaussian (09/16)\n#p B3LYP/def2SVP Opt\n"
    assert QMCalculationDialog._detect_qm_input_metadata(marked)["code"] == "Gaussian (09/16)"


def test_default_dispersion_is_none():
    from agymolden.qm_input_generator import QMCalculationParameters

    assert QMCalculationParameters().dispersion == "None"


def test_open_brorsen_dialog_without_molecule(qapp, monkeypatch):
    from PyQt6 import QtWidgets

    from agymolden.main_window import MainWindow

    mw = MainWindow()
    assert len(mw.zatoms) == 0

    called = {"info": False}
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *a, **kw: called.__setitem__("info", True),
    )

    mw._on_open_brorsen_dialog()
    assert not called["info"]
    assert hasattr(mw, "_brorsen_dialog")
    assert mw._brorsen_dialog is not None
    mw._brorsen_dialog.close()
    mw.close()


def test_qm_dialog_preserves_loaded_input_across_package_switches(qapp):
    import numpy as np

    from agymolden.dialog_qm_input import QMCalculationDialog

    dlg = QMCalculationDialog(
        None,
        symbols=["H", "F"],
        coords=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.92]]),
    )
    original_orca = "# c2h4scan\n! B3LYP def2-SVP Opt\n* xyz 0 1\nH 0 0 0\nF 0 0 0.92\n*\n"
    dlg._loaded_input_text = original_orca
    dlg._loaded_input_code = "ORCA (5.x/6.x)"
    dlg.text_preview.setPlainText(original_orca)
    assert dlg.text_preview.toPlainText() == original_orca

    # Switch to PySCF -> adapts to PySCF
    dlg.combo_qm_code.setCurrentText("PySCF (Python Script)")
    assert "pyscf" in dlg.text_preview.toPlainText().lower()

    # Switch to newBRORSEN -> adapts to newBRORSEN
    dlg.combo_qm_code.setCurrentText("newBRORSEN (Positron / NEO)")
    assert "ELECTRONIC" in dlg.text_preview.toPlainText()

    # Switch back to ORCA -> restores exact original loaded input
    dlg.combo_qm_code.setCurrentText("ORCA (5.x/6.x)")
    assert dlg.text_preview.toPlainText() == original_orca
    dlg.close()
