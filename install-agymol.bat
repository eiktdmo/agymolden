@echo off
setlocal enabledelayedexpansion
rem ==============================================================================
rem AgyMolden (agymol) Unified Bulletproof Windows Installer (No Conda Required)
rem
rem Works in BOTH modes automatically:
rem   1. Standalone 1-file mode: downloads latest AgyMolden from GitHub into
rem      %USERPROFILE%\AgyMolden, creates .venv, installs, and adds shortcuts.
rem   2. Local repo mode: if pyproject.toml is next to this script, installs
rem      in-place without re-downloading.
rem
rem Also auto-installs Python 3.12 via winget if Python 3.9+ is not found.
rem ==============================================================================

set "NO_PAUSE=0"
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"

set "ZIP_URL=https://github.com/eiktdmo/agymolden/archive/refs/heads/main.zip"
set "ZIP_FILE=%TEMP%\agymol-main.zip"
set "EXTRACT_DIR=%TEMP%\agymol-extract"

rem Detect whether we are running inside an existing repo or standalone
set "LOCAL_MODE=0"
if exist "%~dp0pyproject.toml" (
    if exist "%~dp0agymolden\__init__.py" (
        set "LOCAL_MODE=1"
    )
)

echo ==========================================================
echo        AgyMolden (agymol) Windows Installer
echo ==========================================================
echo.

if "%LOCAL_MODE%"=="1" (
    cd /d "%~dp0" 2>nul
    if !errorlevel! neq 0 (
        echo [ERROR] Could not enter the installer folder: "%~dp0"
        echo If you opened this file directly inside a .zip archive, extract the .zip first!
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
    set "AGY_ROOT=%~dp0"
    if "!AGY_ROOT:~-1!"=="\" set "AGY_ROOT=!AGY_ROOT:~0,-1!"
    echo Mode: Local repository install
    echo Install folder: "!AGY_ROOT!"
) else (
    set "AGY_ROOT=%USERPROFILE%\AgyMolden"
    echo Mode: Standalone web install
    echo Install folder: "!AGY_ROOT!"
)
echo.

rem 1. Detect Python 3.9+ (or auto-install via winget if missing)
call :find_python
if "!PY_CMD!"=="" (
    echo [INFO] Python 3.9+ was not found. Checking if winget can install Python 3.12...
    where winget >nul 2>&1
    if !errorlevel! equ 0 (
        echo Installing Python 3.12 via winget...
        winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
        call :find_python
    )
)

if "!PY_CMD!"=="" (
    echo.
    echo [ERROR] Python 3.9 or newer was not found.
    echo Download Python 3.12 from https://www.python.org/downloads/windows/
    echo Make sure to check "Add python.exe to PATH" during installation, then re-run this installer.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

for /f "delims=" %%V in ('!PY_CMD! -c "import sys; print(sys.version.split()[0])"') do set "PY_VER=%%V"
echo [OK] Found Python !PY_VER! (!PY_CMD!)

rem 2. If standalone mode, download & sync latest AgyMolden from GitHub
if "%LOCAL_MODE%"=="0" (
    echo.
    echo Downloading latest AgyMolden from GitHub...
    if exist "%ZIP_FILE%" del /f /q "%ZIP_FILE%" >nul 2>&1
    if exist "%EXTRACT_DIR%" rmdir /s /q "%EXTRACT_DIR%" >nul 2>&1

    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%ZIP_URL%' -OutFile '%ZIP_FILE%' -UseBasicParsing } catch { Write-Error $_; exit 1 }"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to download AgyMolden from GitHub.
        echo Check your internet connection and try again.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )

    echo Extracting files...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Expand-Archive -Path '%ZIP_FILE%' -DestinationPath '%EXTRACT_DIR%' -Force } catch { Write-Error $_; exit 1 }"
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to extract "%ZIP_FILE%".
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )

    if not exist "!AGY_ROOT!" mkdir "!AGY_ROOT!"
    robocopy "%EXTRACT_DIR%\agymolden-main" "!AGY_ROOT!" /E /XD .venv .git __pycache__ /NFL /NDL /NJH /NJS /NC /NS >nul
    if !errorlevel! geq 8 (
        echo [ERROR] Failed to copy files into "!AGY_ROOT!".
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )

    del /f /q "%ZIP_FILE%" >nul 2>&1
    rmdir /s /q "%EXTRACT_DIR%" >nul 2>&1

    cd /d "!AGY_ROOT!" 2>nul
    if !errorlevel! neq 0 (
        echo [ERROR] Could not enter "!AGY_ROOT!".
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
)

rem 3. Create isolated .venv
echo.
echo Setting up isolated virtual environment in .venv...
if not exist ".venv\Scripts\python.exe" (
    !PY_CMD! -m venv .venv
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create .venv virtual environment.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
)

rem 4. Install core dependencies first (must succeed), then optional chemistry extras
echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1

echo Installing core AgyMolden dependencies...
".venv\Scripts\python.exe" -m pip install -e .
if !errorlevel! neq 0 (
    echo [ERROR] Core installation failed. Check your internet connection and try again.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo Installing optional chemistry extras (best-effort)...
for %%P in (basis_set_exchange rdkit ase spglib) do (
    ".venv\Scripts\python.exe" -m pip install %%P >nul 2>&1 && echo   [OK] %%P || echo   [--] %%P skipped ^(optional^)
)

rem 5. Verify installation
echo.
".venv\Scripts\python.exe" -c "import agymolden, PyQt6, numpy, scipy, matplotlib; print('[OK] Verified AgyMolden', agymolden.__version__)"
if !errorlevel! neq 0 (
    echo [ERROR] Verification import failed.
    echo If PyQt6 failed to load a DLL on a fresh Windows PC, install the Microsoft
    echo Visual C++ Redistributable: https://aka.ms/vs/17/release/vc_redist.x64.exe
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

rem 6. Create Desktop and Start Menu shortcuts (handles spaces in folder paths safely)
echo.
echo Creating Desktop and Start Menu shortcuts...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root = $env:AGY_ROOT; $ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([System.IO.Path]::Combine([Environment]::GetFolderPath('Desktop'), 'AgyMolden.lnk')); $s.TargetPath = [System.IO.Path]::Combine($root, '.venv', 'Scripts', 'pythonw.exe'); $s.Arguments = '\"' + [System.IO.Path]::Combine($root, 'run.py') + '\"'; $s.WorkingDirectory = $root; $s.Description = 'AgyMolden Molecular Builder and Viewer'; $s.Save()" >nul 2>&1
if !errorlevel! equ 0 (
    echo [OK] Desktop shortcut created: AgyMolden.lnk
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root = $env:AGY_ROOT; $ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([System.IO.Path]::Combine([Environment]::GetFolderPath('Programs'), 'AgyMolden.lnk')); $s.TargetPath = [System.IO.Path]::Combine($root, '.venv', 'Scripts', 'pythonw.exe'); $s.Arguments = '\"' + [System.IO.Path]::Combine($root, 'run.py') + '\"'; $s.WorkingDirectory = $root; $s.Description = 'AgyMolden Molecular Builder and Viewer'; $s.Save()" >nul 2>&1
if !errorlevel! equ 0 (
    echo [OK] Start Menu shortcut created: AgyMolden.lnk
)

echo.
echo ==========================================================
echo [OK] Installation completed successfully!
echo.
echo Launch AgyMolden anytime with:
echo    "!AGY_ROOT!\.venv\Scripts\agymolden.exe"
echo    (or double-click the AgyMolden Desktop / Start Menu shortcut)
echo ==========================================================
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 0

:find_python
set "PY_CMD="
py -3 -c "import sys, venv; assert sys.version_info >= (3, 9)" >nul 2>&1
if !errorlevel! equ 0 (
    set "PY_CMD=py -3"
    exit /b 0
)
python -c "import sys, venv; assert sys.version_info >= (3, 9)" >nul 2>&1
if !errorlevel! equ 0 (
    set "PY_CMD=python"
    exit /b 0
)
for %%D in (Python313 Python312 Python311 Python310 Python39) do (
    if exist "%LOCALAPPDATA%\Programs\Python\%%D\python.exe" (
        "%LOCALAPPDATA%\Programs\Python\%%D\python.exe" -c "import sys, venv; assert sys.version_info >= (3, 9)" >nul 2>&1
        if !errorlevel! equ 0 (
            set PY_CMD="%LOCALAPPDATA%\Programs\Python\%%D\python.exe"
            exit /b 0
        )
    )
)
exit /b 1
