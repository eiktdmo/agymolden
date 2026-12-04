@echo off
title agymol (AgyMolden) One-Click Installer & Launcher
setlocal enabledelayedexpansion

cd /d "%~dp0" || (
    echo [ERROR] Could not change directory to "%~dp0".
    echo If you are running from a network/UNC path or inside a .zip, extract to a local folder first.
    pause
    exit /b 1
)
set "BUNDLE_DIR=%~dp0"
if "%BUNDLE_DIR:~-1%"=="\" set "BUNDLE_DIR=%BUNDLE_DIR:~0,-1%"

echo ========================================================
echo          agymol (AgyMolden) Launcher (Windows)
echo ========================================================
echo.

REM 1. Detect real Python 3.9+ (avoids Windows Microsoft Store stub)
set "PY_CMD="
set "PY_IS_EXE=0"
py -3 -c "import sys, venv; assert sys.version_info >= (3, 9)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3"
) else (
    python -c "import sys, venv; assert sys.version_info >= (3, 9)" >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=python"
    )
)

REM Check standard per-user AppData install paths if not in PATH
if "%PY_CMD%"=="" (
    for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
        if exist "%%D\python.exe" (
            "%%D\python.exe" -c "import sys, venv; assert sys.version_info >= (3, 9)" >nul 2>&1
            if not errorlevel 1 (
                set "PY_CMD=%%D\python.exe"
                set "PY_IS_EXE=1"
            )
        )
    )
)

REM 2. If Python is still missing, attempt automated 1-click winget install
if "%PY_CMD%"=="" (
    echo [NOTICE] Python 3.9+ was not detected on your system.
    echo Attempting automatic installation via Windows Package Manager (winget)...
    echo.
    where winget >nul 2>&1
    if not errorlevel 1 (
        echo Installing official Python 3.12...
        winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
        if not errorlevel 1 (
            echo [SUCCESS] Python 3.12 installed!
            for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
                if exist "%%D\python.exe" (
                    set "PY_CMD=%%D\python.exe"
                    set "PY_IS_EXE=1"
                )
            )
        )
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.9 or newer was not detected on your system.
    echo.
    echo Please install Python 3.12 from:
    echo   https://www.python.org/downloads/windows/
    echo.
    echo [IMPORTANT] Check the box "Add Python to PATH" during setup, then double-click this file again!
    echo.
    pause
    exit /b 1
)

echo [OK] Found Python: %PY_CMD%

REM 3. Locate newest .whl package in this folder
set "WHL_FILE="
for /f "delims=" %%f in ('dir /b /o-d "*.whl" 2^>nul') do (
    if "!WHL_FILE!"=="" set "WHL_FILE=%%f"
)

if "%WHL_FILE%"=="" (
    echo [ERROR] No .whl file found in this folder.
    echo Please make sure you extracted the ENTIRE .zip file before double-clicking!
    echo.
    pause
    exit /b 1
)

echo [OK] Package found: %WHL_FILE%
echo.

REM 4. Create or update isolated virtual environment
if not exist "agymolden_env\Scripts\python.exe" (
    echo [1/2] Setting up local isolated environment in .\agymolden_env...
    if "%PY_IS_EXE%"=="1" (
        "%PY_CMD%" -m venv agymolden_env
    ) else (
        %PY_CMD% -m venv agymolden_env
    )
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    "agymolden_env\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
    echo [2/2] Installing agymol (AgyMolden) and dependencies (this takes ~30 seconds)...
    "agymolden_env\Scripts\python.exe" -m pip install "%WHL_FILE%"
    if errorlevel 1 (
        echo.
        echo [ERROR] Installation failed. Please check your internet connection and try again.
        pause
        exit /b 1
    )
) else (
    echo Updating agymol to %WHL_FILE%...
    "agymolden_env\Scripts\python.exe" -m pip install --upgrade --force-reinstall --no-deps "%WHL_FILE%"
    if errorlevel 1 (
        echo [WARNING] Could not update wheel cleanly; attempting full repair...
        "agymolden_env\Scripts\python.exe" -m pip install --upgrade --force-reinstall "%WHL_FILE%"
        if errorlevel 1 (
            echo [ERROR] Update failed.
            pause
            exit /b 1
        )
    )
)

REM 5. Verify PyQt6 / OpenGL / AgyMolden imports before launching (catches missing VC++ Redistributable)
echo Verifying agymol environment...
"agymolden_env\Scripts\python.exe" -c "import agymolden, PyQt6.QtWidgets, OpenGL.GL, numpy, scipy, matplotlib; print('[OK] agymol', agymolden.__version__, 'ready!')"
if errorlevel 1 (
    echo.
    echo [ERROR] agymol failed to load its GUI/OpenGL libraries.
    echo.
    echo Common Windows fix:
    echo   If you see "DLL load failed while importing QtWidgets", install the
    echo   Microsoft Visual C++ Redistributable ^(x64^) from:
    echo     https://aka.ms/vs/17/release/vc_redist.x64.exe
    echo   Then double-click Run_Windows.bat again.
    echo.
    pause
    exit /b 1
)

REM 6. Create Desktop one-click shortcut (handles spaces in paths safely)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root = $env:BUNDLE_DIR; $ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([System.IO.Path]::Combine([Environment]::GetFolderPath('Desktop'), 'agymol (AgyMolden).lnk')); $s.TargetPath = [System.IO.Path]::Combine($root, 'agymolden_env', 'Scripts', 'pythonw.exe'); $s.Arguments = '-m agymolden'; $s.WorkingDirectory = $root; $s.Description = 'agymol (AgyMolden) Quantum Chemistry Workbench'; $s.Save()" >nul 2>&1

echo.
echo Starting agymol (AgyMolden)...
"%BUNDLE_DIR%\agymolden_env\Scripts\python.exe" -m agymolden
if errorlevel 1 (
    echo.
    echo [ERROR] agymol exited with an error ^(code !errorlevel!^).
    echo Please screenshot this message if you need help.
    echo.
    pause
    exit /b !errorlevel!
)
exit /b 0
