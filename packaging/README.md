# Packaging & Distribution (`agymolden`)

## Local Installers
- **Linux / macOS (`.venv` + desktop entry):**
  - Run `./setup.sh` (or `./install.sh`) — detects clean non-Conda Python or `uv`, installs dependencies, links `~/.local/bin/agymolden`, and creates desktop menu entries on Linux.
  - Uninstall with `./setup.sh --uninstall` (or `./install.sh --uninstall`).
- **Windows (10 / 11):**
  - Run `powershell -ExecutionPolicy Bypass -File .\install.ps1` (prefers `uv` standalone Python 3.11, falls back to `py -3` / `python`).
  - Uninstall with `.\install.ps1 -Uninstall`.

## Cross-OS Packaging Templates & Scripts
- **Linux (`INST-1`):**
  - Desktop & AppStream metadata: `packaging/desktop/org.agymolden.AgyMolden.desktop`, `packaging/desktop/org.agymolden.AgyMolden.metainfo.xml`
  - Debian `.deb`: `./packaging/build-deb.sh [--out-dir DIR] [--stage-only]`
  - AppImage (with optional relocatable `uv` runtime): `./packaging/build-appimage.sh [--out-dir DIR] [--stage-only] [--no-runtime]`
  - RPM: `./packaging/build-rpm.sh [--out-dir DIR] [--stage-only]` (`packaging/agymolden.spec`)
  - Flatpak: `packaging/flatpak/org.agymolden.AgyMolden.yaml`
- **macOS (`INST-2`):**
  - `.app` + `.dmg` (with standalone `uv` runtime): `./packaging/macos/build-dmg.sh [--out-dir DIR] [--stage-only] [--no-runtime]`
  - Homebrew Cask template: `packaging/macos/agymolden.rb`
- **Windows (`INST-3`):**
  - Inno Setup (with standalone `uv` runtime): `packaging/windows/agymolden.iss`
  - MSIX manifest: `packaging/windows/AppxManifest.xml`
  - Winget manifest template: `packaging/windows/agymolden.winget.yaml`
