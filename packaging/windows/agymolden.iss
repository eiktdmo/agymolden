; Inno Setup Installer Script for AgyMolden
; Build prerequisites:
;   1. Provision standalone uv Python runtime into ..\..\dist\win_runtime:
;      uv python install 3.11
;      uv venv --python 3.11 dist\win_runtime
;      uv pip install --python dist\win_runtime\Scripts\python.exe -r requirements.txt
;   2. Compile with Inno Setup 6: iscc packaging\windows\agymolden.iss

#define MyAppName "AgyMolden"
#define MyAppShortName "agymolden"
#define MyAppVersion "1.2.2"
#define MyAppPublisher "Prof. Andres Reyes (AgyApps)"
#define MyAppURL "https://github.com/eiktdmo/agymolden"
#define MyAppExeName "agymolden.bat"

[Setup]
AppId={{6A9E3C12-7B4F-4D28-9E15-3C8F2D1B7A40}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={localappdata}\Programs\AgyMolden
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\..\README.md
OutputDir=..\..\dist
OutputBaseFilename=AgyMolden-{#MyAppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ChangesAssociations=yes
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "Add agymolden and agymol to user PATH"; GroupDescription: "System Integration"
Name: "assocfiles"; Description: "Associate .xyz, .molden, .zmat, and .agyproj files with AgyMolden"; GroupDescription: "File Associations"; Flags: unchecked

[Files]
Source: "..\..\agymolden\*"; Excludes: "__pycache__,*.pyc,*.pyo"; DestDir: "{app}\agymolden"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\run.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\icon-256.png"; DestDir: "{app}\assets"; Flags: ignoreversion
; Standalone uv Python runtime staged before running iscc
Source: "..\..\dist\win_runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\runtime\Scripts\pythonw.exe"; Parameters: "-m agymolden"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\AgyMolden"; Filename: "{app}\runtime\Scripts\pythonw.exe"; Parameters: "-m agymolden"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}\bin"; Tasks: addtopath; Check: NeedsAddPath('{app}\bin')
Root: HKCU; Subkey: "Software\Classes\.xyz\OpenWithProgids"; ValueType: string; ValueName: "AgyApps.AgyMolden.mol"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assocfiles
Root: HKCU; Subkey: "Software\Classes\.molden\OpenWithProgids"; ValueType: string; ValueName: "AgyApps.AgyMolden.mol"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assocfiles
Root: HKCU; Subkey: "Software\Classes\.zmat\OpenWithProgids"; ValueType: string; ValueName: "AgyApps.AgyMolden.mol"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assocfiles
Root: HKCU; Subkey: "Software\Classes\.agyproj\OpenWithProgids"; ValueType: string; ValueName: "AgyApps.AgyMolden.mol"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assocfiles
Root: HKCU; Subkey: "Software\Classes\AgyApps.AgyMolden.mol\shell\open\command"; ValueType: string; ValueData: """{app}\runtime\Scripts\pythonw.exe"" -m agymolden ""%1"""; Flags: uninsdeletekey; Tasks: assocfiles

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  BinDir, BatPath, BatAliasPath, BatText: string;
begin
  if CurStep = ssPostInstall then
  begin
    BinDir := ExpandConstant('{app}\bin');
    ForceDirectories(BinDir);
    BatPath := BinDir + '\agymolden.bat';
    BatAliasPath := BinDir + '\agymol.bat';
    BatText := '@echo off' + #13#10 +
               'set PYTHONPATH=%~dp0..;%PYTHONPATH%' + #13#10 +
               'if exist "%~dp0..\runtime\Scripts\pythonw.exe" (' + #13#10 +
               '  start "" "%~dp0..\runtime\Scripts\pythonw.exe" -m agymolden %*' + #13#10 +
               ') else (' + #13#10 +
               '  pythonw "%~dp0..\run.py" %*' + #13#10 +
               ')' + #13#10;
    SaveStringToFile(BatPath, BatText, False);
    SaveStringToFile(BatAliasPath, BatText, False);
  end;
end;

function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Param + ';', ';' + OrigPath + ';') = 0;
end;

[Run]
Filename: "{app}\runtime\Scripts\pythonw.exe"; Parameters: "-m agymolden"; WorkingDir: "{app}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
