"""Static regression checks for the unified Windows installers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_install_agymol_bat_invariants():
    text = (ROOT / "install-agymol.bat").read_text(encoding="utf-8")
    assert "setlocal enabledelayedexpansion" in text
    # Inside delayed expansion, always use !errorlevel! instead of %errorlevel%
    assert "%errorlevel%" not in text.lower()
    # Dual-mode detection (local repo vs standalone web)
    assert 'exist "%~dp0pyproject.toml"' in text
    assert "agymolden/archive/refs/heads/main.zip" in text
    # UNC / unextracted zip guard
    assert 'cd /d "%~dp0"' in text
    # Python detection + winget auto-install fallback
    assert "import sys, venv; assert sys.version_info >= (3, 9)" in text
    assert "%LOCALAPPDATA%\\Programs\\Python\\%%D\\python.exe" in text
    assert "winget install -e --id Python.Python.3.12" in text
    # No backslash-escaped quotes in cmd.exe set statements
    assert '\\"%LOCALAPPDATA%' not in text
    # Verification + VC++ hint + Desktop & Start Menu shortcuts
    assert "vc_redist.x64.exe" in text
    assert "GetFolderPath('Desktop')" in text
    assert "GetFolderPath('Programs')" in text
    assert 'if "%NO_PAUSE%"=="0" pause' in text


def test_windows_installer_bat_delegates_to_install_agymol():
    text = (ROOT / "windows-installer.bat").read_text(encoding="utf-8")
    assert 'call "%~dp0install-agymol.bat" %*' in text
