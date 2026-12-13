"""Validation helpers for quantum chemistry input decks."""

from __future__ import annotations

_PACKAGE_KEYWORDS: dict[str, tuple[tuple[str, ...], str]] = {
    "orca": (("!", "%"), "ORCA input must contain a '!' keyword line or '%' block."),
    "gaussian": (("#",), "Gaussian input must contain a '#' route card."),
    "psi4": (("molecule",), "Psi4 input must contain a 'molecule' block."),
    "nwchem": (("geometry", "task"), "NWChem input must contain a 'geometry' or 'task' directive."),
    "qchem": (("$molecule",), "Q-Chem input must contain a '$molecule' section."),
}


def validate_qc_input(
    package: str,
    text: str,
    charge: int = 0,
    multiplicity: int = 1,
    n_electrons: int | None = None,
) -> list[str]:
    """Validate quantum chemistry input text and spin/charge parameters.

    Returns a list of clear validation warnings/errors; an empty list if valid.
    """
    issues: list[str] = []

    if multiplicity < 1:
        issues.append(f"Multiplicity must be >= 1 (got {multiplicity}).")

    if n_electrons is not None:
        if (n_electrons - charge) % 2 != (multiplicity - 1) % 2:
            issues.append(
                f"Electron-count/multiplicity parity mismatch: "
                f"n_electrons={n_electrons}, charge={charge}, multiplicity={multiplicity}."
            )

    if not text or not text.strip():
        issues.append("Input text is empty.")
        return issues

    pkg = package.strip().lower()
    if pkg in _PACKAGE_KEYWORDS:
        keywords, message = _PACKAGE_KEYWORDS[pkg]
        lowered = text.lower()
        if not any(kw in lowered for kw in keywords):
            issues.append(message)

    return issues
