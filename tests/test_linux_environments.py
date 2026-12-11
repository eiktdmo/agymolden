"""Regression tests for Linux multi-environment display, subprocess isolation, and desktop integration."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import pytest

from agymolden import _configure_linux_display_platform, _find_system_libstdcpp
from agymolden.calc_runner.base import _sanitize_qm_subprocess_env
from agymolden.cli import cmd_doctor, cmd_install_desktop


def _clear_display_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "QT_QPA_PLATFORM",
        "PYOPENGL_PLATFORM",
        "QT_ENABLE_HIGHDPI_SCALING",
        "QT_SCALE_FACTOR_ROUNDING_POLICY",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XDG_SESSION_TYPE",
        "AGYMOLDEN_ALLOW_WAYLAND",
    ):
        monkeypatch.delenv(key, raising=False)


def test_configure_linux_display_wayland_xwayland_defaults(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("DISPLAY", ":0")

    _configure_linux_display_platform(force_in_pytest=True)

    assert os.environ.get("QT_QPA_PLATFORM") == "xcb"
    assert os.environ.get("PYOPENGL_PLATFORM") == "glx"
    assert os.environ.get("QT_ENABLE_HIGHDPI_SCALING") == "1"
    assert os.environ.get("QT_SCALE_FACTOR_ROUNDING_POLICY") == "PassThrough"


def test_configure_linux_display_wayland_display_only_with_x11(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")

    _configure_linux_display_platform(force_in_pytest=True)

    assert os.environ.get("QT_QPA_PLATFORM") == "xcb"
    assert os.environ.get("PYOPENGL_PLATFORM") == "glx"


def test_configure_linux_display_pure_wayland(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")

    _configure_linux_display_platform(force_in_pytest=True)

    assert "QT_QPA_PLATFORM" not in os.environ
    assert os.environ.get("PYOPENGL_PLATFORM") == "egl"
    assert os.environ.get("QT_ENABLE_HIGHDPI_SCALING") == "1"
    assert os.environ.get("QT_SCALE_FACTOR_ROUNDING_POLICY") == "PassThrough"


def test_configure_linux_display_opt_in_wayland(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("AGYMOLDEN_ALLOW_WAYLAND", "1")

    _configure_linux_display_platform(force_in_pytest=True)

    assert "QT_QPA_PLATFORM" not in os.environ
    assert "PYOPENGL_PLATFORM" not in os.environ


def test_configure_linux_display_pure_x11(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")

    _configure_linux_display_platform(force_in_pytest=True)

    assert "QT_QPA_PLATFORM" not in os.environ
    assert os.environ.get("PYOPENGL_PLATFORM") == "glx"
    assert os.environ.get("QT_ENABLE_HIGHDPI_SCALING") == "1"
    assert os.environ.get("QT_SCALE_FACTOR_ROUNDING_POLICY") == "PassThrough"


def test_configure_linux_display_multi_token_qpa(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland;xcb")
    _configure_linux_display_platform(force_in_pytest=True)
    assert os.environ.get("PYOPENGL_PLATFORM") == "egl"

    _clear_display_env(monkeypatch)
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb;wayland")
    _configure_linux_display_platform(force_in_pytest=True)
    assert os.environ.get("PYOPENGL_PLATFORM") == "glx"


def test_configure_linux_display_headless_render_vs_gui(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")

    _configure_linux_display_platform(force_in_pytest=True, render_image=True)
    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    assert "PYOPENGL_PLATFORM" not in os.environ

    _clear_display_env(monkeypatch)
    _configure_linux_display_platform(force_in_pytest=True, render_image=False)
    assert "QT_QPA_PLATFORM" not in os.environ


def test_configure_linux_display_explicit_offscreen_and_non_linux(monkeypatch):
    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    _configure_linux_display_platform(force_in_pytest=True)
    assert "PYOPENGL_PLATFORM" not in os.environ

    _clear_display_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("DISPLAY", ":0")
    _configure_linux_display_platform(force_in_pytest=True)
    assert "QT_QPA_PLATFORM" not in os.environ
    assert "PYOPENGL_PLATFORM" not in os.environ


def test_find_system_libstdcpp_returns_existing_or_none(monkeypatch, tmp_path):
    monkeypatch.setattr(
        os.path, "isfile", lambda p: p == "/usr/lib/aarch64-linux-gnu/libstdc++.so.6"
    )
    assert _find_system_libstdcpp() == "/usr/lib/aarch64-linux-gnu/libstdc++.so.6"


def test_headless_gui_exits_cleanly_without_display():
    env = os.environ.copy()
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM", "PYTEST_CURRENT_TEST"):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-m", "agymolden"],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 1
    assert "no graphical display" in proc.stderr.lower()
    assert "--render-image" in proc.stderr


def test_sanitize_qm_subprocess_env_strips_appimage_and_qt_vars():
    from PyQt6 import QtCore

    q_env = QtCore.QProcessEnvironment()
    q_env.insert("APPIMAGE", "/tmp/AgyMolden.AppImage")
    q_env.insert("APPDIR", "/tmp/.mount_AgyMol123")
    q_env.insert("PYTHONHOME", "/tmp/.mount_AgyMol123/usr")
    q_env.insert("_MEIPASS", "/tmp/_MEI999")
    q_env.insert("QT_QPA_PLATFORM", "xcb")
    q_env.insert("PYOPENGL_PLATFORM", "glx")
    q_env.insert("QT_SCALE_FACTOR", "1.5")
    q_env.insert("_AGYMOLDEN_ORIG_LD_PRELOAD", "/usr/local/lib/custom.so")
    q_env.insert("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/usr/local/lib/custom.so")
    q_env.insert("LD_LIBRARY_PATH", "/tmp/.mount_AgyMol123/usr/lib:/opt/orca/lib")

    _sanitize_qm_subprocess_env(q_env)

    for stripped in (
        "APPIMAGE",
        "APPDIR",
        "PYTHONHOME",
        "_MEIPASS",
        "QT_QPA_PLATFORM",
        "PYOPENGL_PLATFORM",
        "QT_SCALE_FACTOR",
    ):
        assert not q_env.contains(stripped)
    assert q_env.value("LD_PRELOAD") == "/usr/local/lib/custom.so"
    assert q_env.value("LD_LIBRARY_PATH") == "/opt/orca/lib"

    q_env2 = QtCore.QProcessEnvironment()
    q_env2.insert("LD_LIBRARY_PATH", "/tmp/.mount_AgyMol123/usr/lib")
    q_env2.insert("LD_LIBRARY_PATH_ORIG", "/opt/openmpi/lib")
    _sanitize_qm_subprocess_env(q_env2)
    assert not q_env2.contains("LD_LIBRARY_PATH_ORIG")
    assert q_env2.value("LD_LIBRARY_PATH") == "/opt/openmpi/lib"


def test_cmd_doctor_prints_linux_display_section(capsys, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    rc = cmd_doctor(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == 0
    assert "Linux Display & System Libraries" in out
    assert "MPI (mpirun):" in out


def test_cmd_install_desktop_quotes_spaces_and_uses_xdg_dirs(monkeypatch, tmp_path):
    import platform

    data_home = tmp_path / "xdg_data"
    desktop_dir = tmp_path / "Desktop"
    desktop_dir.mkdir()
    spaced_py = tmp_path / "my python dir" / "python"
    spaced_py.parent.mkdir()
    spaced_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    monkeypatch.setattr(sys, "executable", str(spaced_py))
    monkeypatch.setattr("agymolden.cli._linux_desktop_dir", lambda: str(desktop_dir))
    monkeypatch.setattr("agymolden.cli._mark_desktop_trusted", lambda _p: None)

    rc = cmd_install_desktop(argparse.Namespace())
    assert rc == 0

    menu_entry = data_home / "applications" / "agymolden.desktop"
    desk_entry = desktop_dir / "AgyMol.desktop"
    assert menu_entry.is_file()
    assert desk_entry.is_file()
    text = desk_entry.read_text(encoding="utf-8")
    assert f'Exec="{spaced_py}" -m agymolden %F' in text


def test_build_appimage_apprun_guards_glxinfo_and_saves_ld_library_path():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script_path = os.path.join(repo_root, "scripts", "build_appimage.sh")
    with open(script_path, "r", encoding="utf-8") as fh:
        content = fh.read()
    assert "command -v glxinfo" in content
    assert "LD_LIBRARY_PATH_ORIG" in content
