"""Tests for agymolden.qc_validator."""

from agymolden.qc_validator import validate_qc_input


def test_valid_inputs_for_all_packages():
    assert validate_qc_input("orca", "! B3LYP def2-SVP\n* xyz 0 1\nH 0 0 0\n*") == []
    assert validate_qc_input("orca", "%pal nprocs 4 end\n* xyz 0 1\nH 0 0 0\n*") == []
    assert validate_qc_input("gaussian", "# B3LYP/6-31G(d)\n\ntitle\n\n0 1\nH 0 0 0\n") == []
    assert validate_qc_input("psi4", "molecule {\n0 1\nH 0 0 0\n}\n") == []
    assert validate_qc_input("nwchem", "geometry\n H 0 0 0\nend\n") == []
    assert validate_qc_input("nwchem", "task scf energy\n") == []
    assert validate_qc_input("qchem", "$molecule\n0 1\nH 0 0 0\n$end\n") == []


def test_empty_text():
    issues = validate_qc_input("orca", "   \n  ")
    assert len(issues) == 1
    assert "empty" in issues[0].lower()


def test_invalid_multiplicity():
    issues = validate_qc_input("orca", "! HF\n", multiplicity=0)
    assert any("multiplicity" in msg.lower() for msg in issues)


def test_electron_multiplicity_parity():
    # 2 electrons, charge 0 -> even -> singlet (1) or triplet (3) valid
    assert validate_qc_input("orca", "! HF\n", charge=0, multiplicity=1, n_electrons=2) == []
    assert validate_qc_input("orca", "! HF\n", charge=0, multiplicity=3, n_electrons=2) == []
    # 2 electrons, charge 0 -> doublet (2) invalid
    issues = validate_qc_input("orca", "! HF\n", charge=0, multiplicity=2, n_electrons=2)
    assert any("parity" in msg.lower() for msg in issues)
    # 2 electrons, charge +1 -> 1 electron -> doublet (2) valid
    assert validate_qc_input("orca", "! HF\n", charge=1, multiplicity=2, n_electrons=2) == []


def test_missing_package_keywords():
    assert validate_qc_input("orca", "B3LYP def2-SVP")
    assert validate_qc_input("gaussian", "B3LYP/6-31G(d)")
    assert validate_qc_input("psi4", "energy('scf')")
    assert validate_qc_input("nwchem", "basis\n * library 6-31G*\nend")
    assert validate_qc_input("qchem", "$rem\nMETHOD B3LYP\n$end")
