param([switch]$Uninstall)
$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir = Join-Path $env:LOCALAPPDATA "Programs\AgyApps"
$VenvDir = Join-Path $AppDir ".venv"
$Launcher = Join-Path $BinDir "agymol.bat"
$LauncherFull = Join-Path $BinDir "agymolden.bat"
$StartMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\AgyMolden.lnk"
$DesktopShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "AgyMolden.lnk"

if ($Uninstall) {
    Remove-Item -Force -ErrorAction SilentlyContinue $Launcher, $LauncherFull, $StartMenu, $DesktopShortcut
    Write-Host "Uninstalled AgyMolden launcher and shortcuts."
    exit 0
}

Set-Location $AppDir
if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "[OK] uv detected - provisioning standalone Python 3.11 runtime..."
    if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
        uv python install 3.11
        uv venv --python 3.11 $VenvDir
    }
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    uv pip install --python $VenvPy -r requirements.txt
    uv pip install --python $VenvPy -e .
} else {
    $PyCmd = $null
    foreach ($cand in @("py", "python")) {
        if (Get-Command $cand -ErrorAction SilentlyContinue) {
            $PyCmd = $cand
            break
        }
    }
    if (-not $PyCmd) {
        throw "Python 3.10+ or 'uv' is required. Install Python from https://www.python.org/downloads/windows/ or uv from https://astral.sh/uv."
    }
    if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
        if ($PyCmd -eq "py") {
            & py -3 -m venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
    }
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    & $VenvPy -m pip install --upgrade pip | Out-Null
    & $VenvPy -m pip install -r requirements.txt
    & $VenvPy -m pip install -e .
}

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$PyW = Join-Path $VenvDir "Scripts\pythonw.exe"
$Runner = Join-Path $AppDir "run.py"
$BatContent = "@echo off`r`nstart `"`" `"$PyW`" `"$Runner`" %*"
$BatContent | Set-Content -Encoding ASCII $Launcher
$BatContent | Set-Content -Encoding ASCII $LauncherFull

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) {
    [Environment]::SetEnvironmentVariable("Path", $BinDir, "User")
} elseif ($UserPath -notlike "*$BinDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$BinDir", "User")
}

$Wsh = New-Object -ComObject WScript.Shell
foreach ($LnkPath in @($StartMenu, $DesktopShortcut)) {
    $Shortcut = $Wsh.CreateShortcut($LnkPath)
    $Shortcut.TargetPath = $PyW
    $Shortcut.Arguments = "`"$Runner`""
    $Shortcut.WorkingDirectory = $AppDir
    $Shortcut.Description = "AgyMolden 3D Molecular Builder & Quantum Chemistry Workbench"
    $Shortcut.Save()
}

& (Join-Path $VenvDir "Scripts\python.exe") -c "import agymolden, PyQt6, numpy; print('Verified AgyMolden', agymolden.__version__)"
Write-Host "Installed AgyMolden to $BinDir and added Start Menu + Desktop shortcuts."
