---
name: agymol-workflow
description: >-
  Maintainer runbook and cross-OS checklist for AgyMolden (agymol). Use when
  setting up local/global agymol executables and Desktop/Applications launchers,
  auditing Qt6 dark/light themes, debugging ORCA/PySCF/Molden workflows, adding
  proactive self-service dependency notices (e.g., missing MPI/mpirun, OpenGL,
  QM binaries), or generating/uploading student distribution .zip bundles on
  explicit user request.
---

# AgyMolden (`agymol`) Maintainer Workflow

## 1. Canonical Location & Immediate Execution
- **Canonical repo**: `/home/andres/Programs/agymolden` (referred to as `agymol` in conversation; keep `agymolden` package/CLI names intact for compatibility).
- **No Conda / Anaconda**: Installers (`setup.sh` for Linux/macOS, `windows-installer.bat` for Windows) must use standard Python `>=3.9` and `.venv`.
- **One-Click Launchers**: Every OS installer must create **both**:
  1. A **Desktop one-click runner** (`AgyMolden.desktop` / `.bat` / `.command`).
  2. An **Applications / Start Menu entry** so users can launch `agymol` directly from their OS app launcher.
- **Immediate CLI Execution**: Ensure `agymolden` (and `agymol` alias if configured) is runnable from `~/.local/bin` / `.venv/bin` without activating `.venv` manually.

## 2. Proactive Self-Service Dependency Notices
Anticipate common student/user environment failures and surface **actionable in-app notices** (1-click fixes or exact copy-paste OS install commands) so users can solve them without messaging the maintainer:
- **Parallel ORCA / Missing MPI (`mpirun`)**: Detect missing `mpirun` / OpenMPI before or on failure; offer 1-click fallback to serial (`nprocs=1`) or show the exact OS install command (`sudo apt install openmpi-bin`, `brew install open-mpi`, etc.).
- **Paths with Spaces**: Always quote paths in ORCA and subprocess invocations (`calc_runner/orca_runner.py`, `calc_runner/base.py`).
- **Missing QM Binaries / `pyscf` / OpenGL libs**: Detect cleanly via `qm_detect.py` / `preflight.py`, show exact install instructions, and guard optional `pyscf` (`sys_platform != 'win32'`).
- **Subprocess Env Isolation**: Strip GUI `LD_PRELOAD` / `libstdc++` and AppImage/PyInstaller vars (`APPIMAGE`, `APPDIR`, `LD_LIBRARY_PATH` mounts, `PYTHONHOME`, `_MEIPASS`) in `calc_runner/base.py` and `companion.py`.
- **Missing `agemacs` Companion**: Show clear discovery/install hint if `find_agemacs_command()` returns `None`.

## 3. Qt6 Theme & Usability Audit Checklist
- Test both **Dark** and **Light** modes (`agymolden/theme.py`) on every modified dialog/widget:
  - No QSS double-padding on `QSpinBox` / `QComboBox`.
  - No light-on-white or dark-on-dark unreadable labels/buttons.
  - Live theme switching updates open dialogs (Output Viewer, Command Palette, Onboarding, etc.).
- Preserve beginner-friendly menus (`MenusMixin` in `mw_menus.py`) and full-height right-docked Output Viewer / QM input generators.
- Verify bond-order sanitization & stale double-bond clearing on preset/file load (`viewer.py`, `mw_file_io.py`).
- Keep `bundle_template/Run_Windows.bat` and `windows-installer.bat` resilient: guard `cd /d "%~dp0"` against UNC/unextracted-zip paths, use `!errorlevel!` (not `%errorlevel%`) inside `setlocal enabledelayedexpansion` blocks, verify real Python 3.9+ (`import sys, venv` to avoid Microsoft Store stub), quote paths with spaces, run a pre-launch PyQt6/OpenGL import check with VC++ Redistributable (`vc_redist.x64.exe`) instructions, and `pause` on every error so the terminal never flashes closed silently.
- Keep teaching/UI invariants intact: `F8` Wacom `AnnotationOverlay`, always-on-top `CharacterTableDialog`, unscaled (`1.0000`) default IR spectrum, Mulliken $yz$-plane planar $C_{2v}$ `Standard Orient` preserving loaded QM vibrations, full-width/pop-out `MOEnergyLadderWidget`, **`✕ Clear Overlays`** ribbon button, and `Esc`/`Ctrl+W` on detached docks.

## 4. On-Request Distribution Zip & Low-Usage GitHub Checklist
- **NEVER** generate/update `AgyMolden_Student_Release.zip` / `AgyMolden_OneClick_Bundle.zip` (`scripts/make_oneclick_bundle.sh`), run `git commit`, or run `git push` unless the user **explicitly requests that specific action in the current turn**. Always leave edits local and wait for approval.
- Keep `.zip` naming structure and internal layout/features unified with `agemacs`.
- Keep GitHub Actions lightweight and manual-only (`workflow_dispatch`) for heavy/cross-OS builds to stay well under the 0.5 GB Actions storage limit.
- **Verification before commit/push**:
  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest -m "not slow and not network and not benchmark"
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_surfaces_and_orca_ui.py tests/test_ui_usability_fixes.py
  .venv/bin/ruff check agymolden tests
  ```

## 5. Quality, Anti-Clutter & Full Audits
- **Regression tests**: Always add an isolated regression test (using temporary `QSettings` / temp dirs) whenever fixing a bug.
- **Refactor early**: Keep mixins, controllers, and dialogs modular and extensible—do not wait to refactor when code becomes entangled.
- **Anti-clutter & depth over bloat**: Optimize for small/laptop screens, keep menus intuitive and user-configurable, strengthen existing workflows against top web/standalone tools rather than adding disconnected features, and keep `README.md`, `USER_MANUAL.md`, and `STUDENT_GUIDE.md` ample and up to date.
- **Full audits**: Load `agy-full-audit` when asked to "run a full audit on agymol".

## Wayland HiDPI, Non-Modal Dialogs & Build Mode Guardrails
- **Wayland + XWayland HiDPI & Cross-App Launch**: Keep `QT_ENABLE_HIGHDPI_SCALING=1` and `QT_SCALE_FACTOR_ROUNDING_POLICY=PassThrough` when `QT_QPA_PLATFORM=xcb` is forced on Wayland (`agymolden/__init__.py`), even if `PYOPENGL_PLATFORM` is already set. When launching `agymol` from `agemacs` (`chem_tools.py`) or `agemacs` from `agymol` (`companion.py`), always strip inherited Qt/OpenGL display & scale overrides (`QT_QPA_PLATFORM`, `PYOPENGL_PLATFORM`, `QT_SCALE_FACTOR`, `QT_SCREEN_SCALE_FACTORS`, `QT_AUTO_SCREEN_SCALE_FACTOR`) so each app initializes its own stable HiDPI and OpenGL environment.
- **Non-Modal Companion Dialogs**: Any dialog that can launch `agemacs` (e.g., `QuickOrcaDialog` in `controllers/job_controller.py`) must use `setModal(False)` + `show()` instead of blocking `exec()`, so switching to `agemacs` and back never freezes `agymol`.
- **Empty-Canvas Build**: In Build mode (`interaction_mode == "build"`), clicking an empty 3D canvas (`len(zatoms) == 0`) must place the first atom (`mw_editing.py:_on_canvas_dragged_or_clicked`).

## newBRORSEN v04.09 Triplet, Launcher Persistence & Window Resizing (2026-11-30)
- **Brorsen environment (no conda/anaconda)**: venv `~/Programs/pyscf` (Python 3.14, `pyscf` 2.15.1) with `pyscf_neo_cc` 0.1.0.post20261105 installed editable (`pip install --no-build-isolation --no-deps -e ~/Programs/pyscf_neo_cc_5_11`) plus `geometric` and `opt_einsum>=3.3`. Wrapper: `~/Programs/newBRORSEN.v04.09.triplet.py`. Verify with `python -c "from pyscf_neo_cc.positron.triplet_df import POSTripletDFCCSD"` and `python <wrapper> --help` (exit 0). The wrapper's "needs pyscf_neo_cc ... not importable" error means the package is not installed in the selected interpreter (working-directory imports don't count).
- **Launcher memory** (`calc_runner/dialog_launch.py`): saved `python_bin` / `brorsen_wrapper` (QSettings group `JobRunner`) must be re-added to the combo if not auto-detected, and `_save_settings()` must call `settings.sync()`.
- **Input builder v04.09 directives** (`brorsen_builder/generator.py`, `dialog.py` Positron tab): `%aux_conditioning` (e.g. `{'policy': 'pivoted', 'minimum_rcond': 1e-12}`, `pivoted`, `fixed`, `none`) and `%df_mem_cap` (GB; 70 recommended for triplet-pair stages). Triplet pair (`n_pos 2`, `pos_spin 2`) DF energy-only stages (ZOPT) use `POSTripletDFCCSD`; analytic-gradient optimizers use `POSSODFCCSD`. Keep `%pos_atom` (`all`, `1`, `O`, `1,3`, `C,O`) and per-atom/element `%pos_basis` (`PSX-TZ H PSX-DZ`, `PSX-TZ {1} PSX-DZ`, `PSX-TZ [1,5] PSX-DZ`) help visible.
- **Live output**: strip ANSI escape codes in `calc_runner/base.py` (`_ANSI_RE`) for stdout and stderr.
- **Ctrl+Arrow resizing (agemacs convention)**: the main window uses its own ApplicationShortcuts for pane dividers (`main_window.py:_on_ctrl_arrow_resize`). The global filter in `__init__.py:_install_window_resize_filter` resizes only active `QDialog`s (30 px), skips text and spin widgets (keeps word navigation), and enables size grips. Never clamp dialog minimum sizes globally, because that makes button text unreadable. `dialog_volumetric.py` keeps a 520×480 size and opens near the main window's top-right.
- **Verify**: `py_compile` touched files; `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_scale.py tests/test_ui_usability_fixes.py tests/test_surfaces_and_orca_ui.py tests/test_preflight.py`.

## Linux Multi-Environment Compatibility & Verification Matrix
- **Display & OpenGL backend (`agymolden/__init__.py:_configure_linux_display_platform`)**:
  - **Wayland + XWayland** (`XDG_SESSION_TYPE=wayland` or `WAYLAND_DISPLAY` + `DISPLAY`, without `AGYMOLDEN_ALLOW_WAYLAND=1`): forces `QT_QPA_PLATFORM=xcb`, `PYOPENGL_PLATFORM=glx`, and HiDPI scaling (`QT_ENABLE_HIGHDPI_SCALING=1`, `QT_SCALE_FACTOR_ROUNDING_POLICY=PassThrough`).
  - **Pure Wayland** (no `DISPLAY`) or explicit `QT_QPA_PLATFORM=wayland*`: sets `PYOPENGL_PLATFORM=egl` and HiDPI scaling.
  - **Pure X11** (`DISPLAY` only): sets `PYOPENGL_PLATFORM=glx` and HiDPI scaling.
  - **Opt-in Wayland (`AGYMOLDEN_ALLOW_WAYLAND=1`) with `DISPLAY`**: leaves both `QT_QPA_PLATFORM` and `PYOPENGL_PLATFORM` unset.
  - **Headless Linux** (neither `DISPLAY` nor `WAYLAND_DISPLAY`): `--render-image` auto-selects `QT_QPA_PLATFORM=offscreen`; GUI launch prints actionable SSH/offscreen/CLI instructions and exits with code `1` (no `SIGABRT`).
- **Conda, Multiarch & Subprocess Isolation**:
  - `agymolden/__init__.py` and `run.py` only preload system `libstdc++.so.6` (using `platform.machine()` multiarch paths) when Conda is active.
  - `calc_runner/base.py:_sanitize_qm_subprocess_env`, `calc_runner/dialog_launch.py` (VPN terminal), and `companion.py` strip AppImage/PyInstaller/Qt overrides and restore `_AGYMOLDEN_ORIG_LD_PRELOAD` / `LD_LIBRARY_PATH_ORIG`.
  - `calc_runner/orca_runner.py` probes multiarch OpenMPI (`x86_64`, `aarch64`, `/usr/lib64/openmpi`, openSUSE `/usr/lib64/mpi/gcc/openmpi*`).
  - `scripts/build_appimage.sh` `AppRun` saves `LD_LIBRARY_PATH_ORIG` and guards software-GL fallback with `command -v glxinfo`.
- **Multi-Distro Installers & Launchers**:
  - `setup.sh` and `cli.py:cmd_doctor` detect/guide across `apt-get` (Debian/Ubuntu), `dnf` (Fedora/RHEL), `pacman` (Arch), and `zypper` (openSUSE).
  - `make_desktop_entry.sh`, `cli.py:cmd_install_desktop`, and `mw_file_io.py` respect `XDG_DATA_HOME`, resolve localized Desktop via `xdg-user-dir DESKTOP`, quote `Exec="..."`, and best-effort mark `.desktop` files trusted via `gio`.
- **Verification commands**:
  ```bash
  bash -n setup.sh make_desktop_entry.sh scripts/build_appimage.sh bundle_template/Run_Mac_or_Linux.sh
  QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_linux_environments.py tests/test_companion_env.py tests/test_ui_usability_fixes.py tests/test_valence_completion.py tests/test_volumetric.py tests/test_ui_safeguards.py
  env -u DISPLAY -u WAYLAND_DISPLAY -u QT_QPA_PLATFORM .venv/bin/python -m agymolden doctor
  ```

## UI Ergonomics, Volumetric Memory & Builder Guardrails (2026-12-01)
- **Window & Pane Ergonomics**: Main window opens maximized (`showMaximized()`); popups and detached docks snap to top-right quarter or right half via `ui_safeguards.py:align_popup_right()` with post-map `QTimer.singleShot(0, ...)`. Never call `setWindowFlags()` in `QEvent.Type.Show` (use `Polish` before `Show`); support `F11` full-screen on all dialogs/docks and `✕` / `↗`/`↙` / `⛶` on `◧ Inspector` and `WorkspaceDockWidget`. Auto-reveal `◧ Inspector` via `_open_inspector_tab()` and `View → ◧ Inspector Panels`.
- **Builder Valence & Double-Click**: `DEFAULT_VALENCES` includes Group 1/2 (`Li`, `Be`, `Na`, `Mg`, ...) and main-group elements; `topology.py:fix_valence_explicit()` preserves valid diatomics (`H2`, `HF`, `HCl`, `LiH`) and completes unbonded monovalent atoms. `viewer_interaction.py:mouseDoubleClickEvent()` cancels drag state and suppresses trailing `Move`/`Release` (250 ms timer + deactivate guard); `_on_atom_double_clicked()` uses `if h_nbs and elem != "H":` to avoid H–H clashes.
- **Volumetric OOM & UHF Molden**: `_get_mo_grid_context()` checks `len(coords) * nao * 8 <= _MO_CTX_MAX_BYTES` (128 MB) *before* allocating `ao_val`, streaming in ~16 MB chunks (`_eval_ao_chunk_size`) when over budget. `_split_uhf_molden_mo_sections()` handles PySCF `NotImplementedError` on square mixed-spin UHF `[MO]` sections.
- **Input Menus & Summary Card**: Input generator menus (`qm_input_generator.py`, `dialog_qm_input.py`, `dialog_quick_orca.py`, `brorsen_builder/schema.py`) are ordered **simple → sophisticated** with sensible defaults (`B3LYP`, `def2-SVP`, `Opt`). `QMSummaryCardDialog` surfaces opt ΔE, final gradients, stationary-point diagnosis + top 3 IR peaks, partial charges, UV-Vis, NMR, and 1-click Copy Summary / Copy XYZ. Note: `QMLogParseResult.trajectory_energies` is stored in **eV** (converted to Hartree in `QMSummaryCardDialog`).

## Windows 11 VM Testing on Linux (`quickemu` + KVM) & Standalone Installer (2026-12-06)
- **Isolated Windows 11 VM**: `quickemu --vm windows-11.conf` in `~/VMs/` keeps Windows completely isolated inside `disk.qcow2`.
  - Microsoft blocks `quickget` automated ISO downloads and `unattended.iso` fails on Win11 24H2+ (`0x80070103 - 0x40031`): remove `unattended/` + `unattended.iso`, set `secureboot="on"` in `windows-11.conf`, and download the Win11 ISO + `virtio-win.iso` manually.
  - During Setup: **Load Driver** → `virtio-win` → `viostor\w11\amd64` (or `vioscsi\w11\amd64`); at network screen, `Shift+F10` → `oobe\bypassnro` for a local account; on Desktop, run `virtio-win-gt-x64.msi` for network.
  - **OpenGL 3.3+ in QEMU**: Windows VM's default GDI Generic (OpenGL 1.1) leaves the 3D canvas black; install `mesa-dist-win` via `systemwidedeploy.cmd` (as Admin) for full OpenGL rendering. (On real student laptops with Intel/AMD/NVIDIA GPUs, this is not needed.)
  - **QEMU display**: Use default SDL (`--width 1600 --height 900`, `Ctrl+Alt+F` fullscreen) if `--display spice` freezes on Intel Xe.
- **Unified bulletproof Windows installer**: `install-agymol.bat` handles both standalone 1-file web installs (downloads `main.zip` into `%USERPROFILE%\AgyMolden`) and local repo installs (`pyproject.toml` next to script), auto-installs Python 3.12 via `winget` if Python 3.9+ is missing (also probing `%LOCALAPPDATA%\Programs\Python\Python3*`), creates `.venv`, verifies imports with a VC++ Redistributable hint, and creates Desktop + Start Menu shortcuts. `windows-installer.bat` is a thin backwards-compatible wrapper delegating to `install-agymol.bat`.

## Modularization, Clean-Canvas Ribbon & FF Vibrations Guardrails (2026-12-07)
- **Modularized core files**: Keep `volumetric.py` (re-exporting `volumetric_io.py`, `volumetric_fallback.py`, `volumetric_surfaces.py`), `viewer.py` (`ViewerCameraMixin`, `ViewerOverlaysMixin`), `mw_editing.py` (`EditingContextMenuMixin`, `EditingClipboardToolsMixin`), `mw_file_io.py` (`FileIOQMAndTrajectoryMixin`, `FileIOFormatsMixin`), `main_window.py` (`GeometrySlidersMixin`, `ThemeAndShortcutsMixin`), `mw_ui.py` (`UIActionsAndCompanionMixin`), and `mw_calculations.py` (`CalculationsOrbitalsMixin`) decoupled; verify wiring via `tests/test_audit_p0_p1_regressions.py`.
- **Clean-canvas startup & 2-row standardized ribbon**: `MainWindow` starts with Inspector collapsed (`_on_toggle_right_pane(False)`), `lbl_measurement` in `statusBar()`, `show_brush_badge`/`show_watermark` off by default, top row = View/Symmetry/Overlays/Panes, bottom row = workflow-ordered Build/Edit/Optimize (`Mode | Add | Edit | Optimize`), `Auto-H` as the single ribbon H toggle, `⚡ Optimize` auto-freezing unselected atoms on partial selection, and all 8 toggle buttons sharing one theme-aware OFF / `#059669` ON style in `mw_theme_and_shortcuts.py:set_color_theme()`.
- **FF Vibrations physics & method selector**: `vibrations.py` uses AMBER/CHARMM $V = K_r(r-r_0)^2 + K_\theta(\theta-\theta_0)^2$, smooth cosine bending $2 K_\theta(1+\cos\theta)$ for linear/trans angles ($\ge 175^\circ$, e.g. octahedral `Fe2H10`), filters collinear torsions (`|sin| < 0.15`), and projects out TR modes via SVD Eckart frame. Vibrations tab provides `combo_vib_method` synced with `combo_opt_method` + `QM Freq...`.
