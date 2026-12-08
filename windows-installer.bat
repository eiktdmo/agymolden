@echo off
setlocal
rem ==============================================================================
rem AgyMolden Windows Installer (Compatibility Wrapper)
rem Delegates to the unified bulletproof installer: install-agymol.bat
rem ==============================================================================
if not exist "%~dp0install-agymol.bat" (
    echo [ERROR] install-agymol.bat was not found next to windows-installer.bat.
    pause
    exit /b 1
)
call "%~dp0install-agymol.bat" %*
exit /b %errorlevel%
