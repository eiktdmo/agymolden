# AgyMolden (`agymolden`) Project Rules

## 1. Purpose & Ecosystem Role

- **AgyMolden (`agymol`)** is a Molden-inspired 3D molecular builder, Z-matrix editor, orbital/density/surface viewer, and quantum chemistry (QM) input generator and runner.
- The user refers to `agymolden` as **`agymol`**; use `agymol` in conversation and honor it in new user-facing branding when requested, while keeping existing repo/package/CLI names (`agymolden`) intact for backwards compatibility unless an explicit rename migration is requested.
- Its independent companion application is **Agemacs** (`/home/andres/Programs/agemacs`), a text, LaTeX, and QM editor with a QM Output Navigator.
- Keep the two repositories separate, but treat **cross-app compatibility** as a first-class contract: never change CLI flags, IPC payloads, bundle layouts, or QM diagnostic conventions without checking how `agemacs` interacts with them.

## 2. Codebase Map

- **Main window & mixins**:
  - `agymolden/main_window.py`: `MainWindow` composed of `UIMixin` (`mw_ui.py`, `mw_ui_tabs.py`, `mw_ui_actions.py`), `MenusMixin` (`mw_menus.py`), `EditingMixin` (`mw_editing.py`, `mw_editing_context.py`, `mw_editing_clipboard.py`), `CalculationsMixin` (`mw_calculations.py`, `mw_calculations_orbitals.py`), `FileIOMixin` (`mw_file_io.py`, `mw_file_io_qm.py`, `mw_file_io_export.py`), `GeometrySlidersMixin` (`mw_geometry_sliders.py`), `ThemeAndShortcutsMixin` (`mw_theme_and_shortcuts.py`), and `ReorderMixin` (`mw_reorder.py`).
- **3D Viewer & Volumetric engine**:
  - `agymolden/viewer.py`: `MoleculeViewer` composed of `ViewerInteractionMixin` (`viewer_interaction.py`), `ViewerCameraMixin` (`viewer_camera.py`), `ViewerOverlaysMixin` (`viewer_overlays.py`), plus `viewer_meshes.py`.
  - `agymolden/volumetric.py`: Public facade + PySCF wavefunction grid calculators, re-exporting `volumetric_io.py`, `volumetric_fallback.py`, and `volumetric_surfaces.py`.
- **Domain controllers**:
  - `agymolden/controllers/`: `export_controller.py`, `fragment_controller.py`, `import_controller.py`, `job_controller.py`, `orbital_controller.py`, `ring_controller.py`, `symmetry_controller.py`, `tweezers_controller.py`, `vibration_controller.py`.
- **QM calculation runners & diagnostics**:
  - `agymolden/calc_runner/`: `base.py` (`BaseCalcRunner`), `orca_runner.py`, `generic_runner.py` (Gaussian, PySCF, openLOWDIN, xTB, Q-Chem), `brorsen_runner.py`, `remote_ssh.py`, `preflight.py`, `diagnostics.py`.
- **Companion IPC & discovery**:
  - `agymolden/companion.py`: `QLocalSocket` IPC bridge to `agemacs` (server name `agemacs_companion_ipc`, JSON payload `{"action": "open", "files": [...]}`) and AppImage/CLI discovery (`find_agemacs_command`).
- **Themes & UI dialogs**:
  - `agymolden/theme.py` and `agymolden/dialog_*.py`: Qt6 dark/light theme system and dialogs (Output Viewer, 2D Sketcher, Quick ORCA, QM Input Generator, Command Palette, Onboarding, etc.).
- **Installers & packaging**:
  - `setup.sh`, `windows-installer.bat`, `scripts/make_oneclick_bundle.sh`, `AgyMolden_Student_Release.zip`, `pyproject.toml`.

## 3. Non-Negotiable Invariants ("Never Break These")

1. **No Conda / Anaconda**:
   - All Linux, macOS, and Windows student installers (`setup.sh`, `windows-installer.bat`) must work with standard Python `>=3.9` and `.venv` — never require Conda or Anaconda.
2. **Qt6 Dark & Light Themes, Wayland HiDPI & Non-Modal Dialogs**:
   - Every dialog and widget must respect live theme switching (`theme.py`).
   - Avoid QSS double-padding on spinboxes/comboboxes and light-on-white labels.
   - Preserve beginner-friendly menus and full-height right-docked Output Viewer / QM input generators.
   - When `QT_QPA_PLATFORM=xcb` is forced on Wayland, keep `QT_ENABLE_HIGHDPI_SCALING=1` and `QT_SCALE_FACTOR_ROUNDING_POLICY=PassThrough` (`__init__.py`)—even if `PYOPENGL_PLATFORM` is already set—so the UI renders at full DPI instead of blurry 1x upscaling.
   - **Linux Multi-Environment Display Matrix** (`__init__.py:_configure_linux_display_platform`):
     - Wayland+XWayland (`XDG_SESSION_TYPE=wayland` or `WAYLAND_DISPLAY` + `DISPLAY`, without `AGYMOLDEN_ALLOW_WAYLAND=1`): set `QT_QPA_PLATFORM=xcb`, `PYOPENGL_PLATFORM=glx`, and HiDPI env vars.
     - Pure Wayland (no `DISPLAY`) or explicit `QT_QPA_PLATFORM=wayland*`: set `PYOPENGL_PLATFORM=egl` and HiDPI env vars.
     - Pure X11 (`DISPLAY` only): set `PYOPENGL_PLATFORM=glx` and HiDPI env vars.
     - `AGYMOLDEN_ALLOW_WAYLAND=1` with `DISPLAY`: leaves both `QT_QPA_PLATFORM` and `PYOPENGL_PLATFORM` unset.
     - Headless Linux (`DISPLAY` and `WAYLAND_DISPLAY` both unset): `--render-image` auto-selects `QT_QPA_PLATFORM=offscreen`; GUI launch exits cleanly (code `1`) with actionable SSH/offscreen/CLI instructions instead of `SIGABRT`.
   - When launching `agymol` from `agemacs` (`chem_tools.py`) or `agemacs` from `agymol` (`companion.py`), always strip inherited Qt/OpenGL display & scale overrides (`QT_QPA_PLATFORM`, `PYOPENGL_PLATFORM`, `QT_SCALE_FACTOR`, `QT_SCREEN_SCALE_FACTORS`, `QT_AUTO_SCREEN_SCALE_FACTOR`) so each app initializes its own stable HiDPI and OpenGL environment.
   - Dialogs that can launch `agemacs` (e.g., `QuickOrcaDialog`) must be **non-modal** (`setModal(False)` + `show()`) so switching between `agymol` and `agemacs` never locks the main window.
   - Never call `setWindowFlags()` inside `QEvent.Type.Show` (breaks focus/clicks on Linux Qt6); set minimize/maximize flags on `Polish` before `Show` and support `F11` full-screen on dialogs/docks.
   - Main window launches maximized (`showMaximized()`); popups and detached docks right-align (`ui_safeguards.py:align_popup_right`) to top-right quarter or right half with post-map `QTimer.singleShot(0, ...)`.
   - Both the `◧ Inspector` pane (`mw_ui.py`/`mw_file_io.py`) and all `WorkspaceDockWidget` panels (`dock_panels.py`) provide 1-click Close (`✕`), Detach/Re-dock (`↗`/`↙`), and Full-Screen (`⛶`/`F11`); `View → ◧ Inspector Panels` and `_open_inspector_tab()` auto-reveal Vibrations/Orbitals/Symmetry.
   - In Build mode, clicking an empty 3D canvas (`len(zatoms) == 0`) places the first atom (`mw_editing.py`); `DEFAULT_VALENCES` includes Group 1/2/main-group elements (`Be`, `Li`, halogens, `H`); double-clicking suppresses trailing `Move`/`Release` (with 250 ms + deactivate reset) and never replaces `H` with `H`; `Ctrl+click`/`Ctrl+drag` and Tweezers always bypass `picking_active` (connectivity picking banner), `Ctrl`/`Shift` double-clicks never trigger atom/bond mutation, and clicking empty canvas (`drag_d < 12`) clears both selection and `picking_active`.
   - Volumetric MO/density evaluation (`volumetric.py`) must check `_MO_CTX_MAX_BYTES` (128 MB) *before* allocating `(n_pts, nao)` and stream in ~16 MB chunks for large basis sets; split mixed-spin UHF `[MO]` blocks if PySCF raises `NotImplementedError`.
   - Input generator dropdowns (`qm_input_generator.py`, `dialog_qm_input.py`, `dialog_quick_orca.py`, `brorsen_builder/schema.py`) stay ordered **simple → sophisticated** while preserving sensible defaults (`B3LYP`, `def2-SVP`, `Opt`).
   - **Teaching, Vibrations, MO Ladder & Symmetry Invariants**:
     - `annotation_overlay.py`: App-wide `F8` Wacom/mouse chalkboard overlay (`WA_TabletTracking` enabled only when active; `releaseMouse()` + `hide()` before flipping `WA_TransparentForMouseEvents`; ink swatches rendered as `QIcon` circles).
     - `dialog_character_table.py`: Non-modal always-on-top (`📌 On Top`) Character Table with linear/rotation (`p`/`R`), quadratic (`d`), and IR/Raman columns, accessible from Symmetry, Vibrations, Orbitals, and Output Viewer.
     - `spectrum_widget.py` + `vibration_controller.py`: Compact multi-row spectrum toolbars (zero horizontal overflow in docked Vibrations tab); IR spectrum & table always default to **unscaled (`1.0000`)** matching raw QM output; prompt before overwriting loaded QM frequencies with Force Field.
     - `symmetry.py` + `symmetry_controller.py`: `align_molecule_to_symmetry()` places planar $C_{2v}$ molecules in the **$yz$-plane** (Mulliken 1955 convention); `align_symmetry()` preserves loaded QM `vibrational_analysis` across rigid rotation (`total_R`).
     - `mo_ladder_widget.py` + `mw_ui_tabs.py`: MO Energy Ladder uses vertical `QSplitter` (full width), `QFontMetricsF`-scaled fonts & bold `↑↓` arrows (`Ctrl+Wheel`), and a detached `⤢ Ladder` window with `A-`/`100%`/`A+`. Main ribbon includes **`✕ Clear Overlays`**; detached `WorkspaceDockWidget` closes on **`Esc`** / **`Ctrl+W`**.
    - **Clean Canvas Startup, Standardized Ribbon & FF Vibrations Invariants**:
      - `main_window.py` + `mw_ui.py` + `mw_theme_and_shortcuts.py`: Startup defaults to **clean canvas-only mode** (`_on_toggle_right_pane(False)`). Top ribbon = View/Symmetry/Overlays/Panes; bottom ribbon = single workflow-ordered Build/Edit/Optimize row (`Mode | Add Atoms/Groups/BO | Edit | Optimize/Method/Auto-Relax/Sliders`). `lbl_measurement` lives in `statusBar()`; `show_brush_badge` and `show_watermark` default to `False` (`viewer_overlays.py`). All 8 ribbon toggle buttons (`Tweezers`, `Auto-Relax`, `2D | 3D`, `Inspector`, `Annotate`, `Auto-H`, `Impose Symm.`, `Sliders`) share one uniform OFF/ON style (`#059669` active emerald) in both Dark and Light modes. `⚡ Optimize` (`Ctrl+M`) automatically freezes unselected atoms for partial selections; `Auto-H` is the single ribbon hydrogen toggle (`Ctrl+H` for one-shot).
      - `vibrations.py` + `mw_ui_tabs.py` + `mw_ui_actions.py`: Force-field Hessian uses AMBER/CHARMM curvature ($V = K_r(r-r_0)^2 + K_\theta(\theta-\theta_0)^2$, no extra `0.5` factor), smooth $C^\infty$ cosine bending $2 K_\theta(1+\cos\theta)$ for linear/trans angles ($\ge 175^\circ$), skips collinear torsions (`|sin| < 0.15`), and applies SVD Eckart TR projection. Vibrations tab exposes `combo_vib_method` synced with `combo_opt_method` + `QM Freq...`; `Analyze → 🎵 Vibrations` opens the tab without auto-running FF.
3. **QM Subprocess Isolation**:
   - Never leak GUI `LD_PRELOAD` / `libstdc++` or AppImage/PyInstaller/Qt environment variables (`APPIMAGE`, `APPDIR`, `LD_LIBRARY_PATH` mounts, `LD_LIBRARY_PATH_ORIG`, `PYTHONHOME`, `_MEIPASS`, `QT_QPA_PLATFORM`, `PYOPENGL_PLATFORM`, `QT_SCALE_FACTOR`) into QM engine, VPN terminal, or companion subprocesses (`calc_runner/base.py:_sanitize_qm_subprocess_env`, `calc_runner/dialog_launch.py`, `companion.py`).
   - Only run the multiarch `libstdc++.so.6` `LD_PRELOAD` re-exec when Conda is actually active (`agymolden/__init__.py`, `run.py`).
   - In `scripts/build_appimage.sh` `AppRun`, save `LD_LIBRARY_PATH_ORIG` and guard the software-GL fallback with `command -v glxinfo` so distros without `mesa-utils` do not falsely force `LIBGL_ALWAYS_SOFTWARE=1`.
   - Always quote and properly handle file paths containing spaces (especially for ORCA).
4. **Optional Dependencies**:
   - `pyscf` is optional and non-Windows (`sys_platform != 'win32'`); guard tests and imports cleanly so Windows and minimal environments never crash.
5. **GitHub Actions Storage Quota**:
   - Keep CI lightweight and manual-only (`workflow_dispatch`) for heavy or cross-OS builds to stay well under the 0.5 GB Actions storage limit. Never re-enable automatic heavy binary builds on push without asking.
6. **Companion Compatibility Rule**:
   - Any change to CLI arguments, file-open behavior, `companion.py`, bundle paths (`agymolden_env/Scripts/agymolden.exe`, AppImage naming), or QM output diagnostics/parsers MUST be checked against `/home/andres/Programs/agemacs` (`chem_tools.py`, `mainwindow.py`, `qm_navigator.py`, `qm_runner.py`).
7. **Uninstalled QM Codes Rule**:
   - When modifying input generators, CLI runners, or output parsers for QM codes not installed locally (e.g., Gaussian, Psi4, Q-Chem, openLOWDIN, xTB), cross-check authoritative companion reference codes (`cclib`, `ASE`, `QCEngine`, `Avogadro2`, official documentation) and add/update golden-fixture or mocked-runner tests (`tests/test_verified_input_generators.py`, `tests/test_parser_golden.py`, `tests/test_contract_binaries.py`).
8. **Unified Distribution & One-Click Launchers**:
   - Distribution `.zip` bundles for `agymol` (`agymolden`) and `agemacs` must share a consistent naming structure and internal layout/features.
   - Every OS installer must create both a **Desktop one-click launcher** and an **Applications / Start Menu entry** so users can launch directly after installing.
   - On Linux (`make_desktop_entry.sh`, `cli.py:cmd_install_desktop`, `mw_file_io.py`), launchers must respect `XDG_DATA_HOME`, resolve localized Desktop folders via `xdg-user-dir DESKTOP`, quote `Exec="..."` for paths with spaces, and best-effort mark Desktop files trusted via `gio`.
   - On Windows (`install-agymol.bat`, `windows-installer.bat`, `bundle_template/Run_Windows.bat`), always guard `cd /d "%~dp0"` against UNC/unextracted-zip paths, use `!errorlevel!` (not `%errorlevel%`) inside `setlocal enabledelayedexpansion` blocks, and `pause` on every error path so the console never flashes and closes silently. `install-agymol.bat` is the **unified bulletproof Windows installer**: it auto-detects local repo mode (`pyproject.toml` present → installs in place) vs. standalone 1-file web mode (downloads `main.zip` from GitHub into `%USERPROFILE%\AgyMolden`), auto-installs Python 3.12 via `winget` if Python 3.9+ is missing (also probing `%LOCALAPPDATA%\Programs\Python\Python3*`), creates `.venv`, verifies imports (with VC++ Redistributable hint), and creates Desktop + Start Menu shortcuts. `windows-installer.bat` is a thin backwards-compatible wrapper delegating to `install-agymol.bat`.
9. **Proactive Self-Service Error & Dependency Notices**:
   - Anticipate common environment failures (e.g., missing MPI/`mpirun` for parallel ORCA, missing QM binaries, missing OpenGL/system libraries, spaces in paths, missing companion app).
   - Surface clear, actionable in-app notices with 1-click fixes or exact OS-specific install commands so students can resolve issues themselves without messaging the maintainer.
10. **Strict Explicit-Only Bundling, Committing & Pushing**:
    - Store all project rules (`AGENTS.md`) and skills (`.agents/skills/*/SKILL.md`) inside the Git repo so `git pull` / `git push` synchronizes them across all machines.
    - Keep GitHub activity clean and low-usage (lightweight/manual-only CI, no unnecessary binary churn).
    - **NEVER** generate/update distribution `.zip` bundles (`scripts/make_oneclick_bundle.sh`), run `git commit`, or run `git push` unless the user **explicitly asks for that specific action in the current request**. Always leave changes local and wait for explicit approval.
11. **Stringent Testing & Regression Discipline (Verify Before Reporting)**:
    - **Only report a task or fix as complete when you are 100% sure it works end-to-end** — verified via real execution/event delivery, not assumptions or partial checks. If anything is unverified or failing, say so explicitly and fix it before reporting.
    - Always run stringent tests before declaring work complete. Whenever a bug or issue is found and fixed, **add a targeted regression test** (with isolated state/`QSettings`) so it never recurs.
    - **Never declare a UI, shortcut, or mouse-wheel fix complete based only on synthetic helper calls**: verify with real Qt event delivery (`QApplication.sendEvent` / `QShortcut` / live widget hierarchy) and check QSS selector validity when appending rules.
12. **Clean, Extensible Architecture (Refactor Early)**:
    - Keep code modular and easily extensible; do not wait to refactor when files, mixins, or dialogs become entangled.
13. **Anti-Clutter, Small-Screen & Intuitive Menu Policy**:
    - Proactively prevent UI clutter—especially on small/laptop screens (predict responsive layouts, collapsible panes, clean spacing, UI scaling/font controls).
    - Keep menus intuitive and user-configurable so each user can tailor how the app looks and persist preferences cleanly.
14. **Depth Over Bloat & Top-Tier Benchmarking**:
    - `agymol` already covers a wide feature set—avoid adding disconnected features; instead polish and strengthen existing workflows, benchmarking against top web/standalone tools and checking GitHub/reference ecosystems.
15. **Ample, Sufficient User Guides**:
    - Keep `README.md`, `USER_MANUAL.md`, and `STUDENT_GUIDE.md` thorough, clear, and updated whenever user-facing behavior changes.
16. **Cost-Effective Model & Token-Saving Guidance (Pro Plan)**:
    - Proactively recommend the most cost-effective model tier when a task is over- or under-powered for the user's current setup (Orchestrator Gemini 4 Neon Medium + Hydrogen Medium):
      - **Fast / Low-Cost (Flash / Flash-Lite)**: `git pull`/`push`, running tests, doc/typo edits, log checks, simple Q&A, single-file tweaks.
      - **Balanced (Medium orchestrator)**: everyday multi-file features, bug fixes + regression tests, UI/theme polish, `agymol` ↔ `agemacs` updates.
      - **High / Deep (or `/boost`)**: only for complex architectural refactors, hard Qt/OpenGL/IPC/QM math bugs, or full 7-pillar audits.
    - Keep token usage low: batch tool calls, use `flash`/`flash_lite` for trivial subagent lookups, suggest `/compact` on long threads, and suggest a fresh chat when switching topics (`AGENTS.md` + `.agents/skills/` preserve project memory).

## 4. Verification Commands (Light Audit vs. Full Audit)

- **Light Audit (~1–2 min — Flash / Medium model):** Run after everyday fixes, UI tweaks, or doc edits:
  ```bash
  bash -n setup.sh make_desktop_entry.sh scripts/build_appimage.sh bundle_template/Run_Mac_or_Linux.sh
  env -u DISPLAY -u WAYLAND_DISPLAY -u QT_QPA_PLATFORM .venv/bin/python -m agymolden doctor
  .venv/bin/ruff check agymolden tests
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_surfaces_and_orca_ui.py tests/test_ui_usability_fixes.py tests/test_linux_environments.py -q
  ```

- **Full Audit (Long, ~1+ hr — Medium / High or `/boost` + `/goal`):** Run before major releases or for 7-pillar reviews (`agy-full-audit`):
  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest -m "not slow and not network and not benchmark" -q
  ```

## 5. Repo Skills (`.agents/skills/`)

- `agymol-workflow`: Maintainer runbook, launchers, themes, ORCA/PySCF, self-service notices, and on-request `.zip` checklist.
- `agy-companion-ecosystem`: `agymol` ↔ `agemacs` compatibility contract and uninstalled QM code reference-verification protocol.
- `agy-full-audit`: 7-pillar audit runbook (say *"run a full audit on agymol"* to activate).
