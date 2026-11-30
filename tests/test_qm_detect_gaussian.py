"""Regression tests for Gaussian executable detection.

A broad install glob such as ``~/Programs/gaussian*/g*/g*`` previously matched
unrelated Gaussian helper binaries (for example ``grate``) and reported a
false-positive "Gaussian found" result.  Launching a job then failed.
"""

import stat

from agymolden import qm_detect


class _EmptySettings:
    def value(self, key, default=None):
        return default


def _fake_executable(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _isolate_routes(monkeypatch):
    monkeypatch.setattr(
        "agymolden.session_state.get_settings",
        lambda _name: _EmptySettings(),
    )


def test_gaussian_detection_rejects_helper_binary(tmp_path, monkeypatch):
    """A runnable ``grate`` helper must not be reported as g16."""
    helper = _fake_executable(tmp_path / "g16" / "grate")
    monkeypatch.setattr(qm_detect, "_probe_paths", lambda _key: [str(helper)])
    _isolate_routes(monkeypatch)

    info = qm_detect.detect_qm_executable("gaussian")

    assert info.found is False
    assert info.resolved_path == ""


def test_gaussian_detection_accepts_real_g16(tmp_path, monkeypatch):
    """The expected g16 filename is still detected and version-tagged."""
    g16 = _fake_executable(tmp_path / "g16" / "g16")
    monkeypatch.setattr(qm_detect, "_probe_paths", lambda _key: [str(g16)])
    _isolate_routes(monkeypatch)

    info = qm_detect.detect_qm_executable("gaussian")

    assert info.found is True
    assert info.resolved_path == str(g16)
    assert info.version_str == "Gaussian 16"
