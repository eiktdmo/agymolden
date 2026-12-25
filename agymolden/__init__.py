"""Package initialization and CLI entrypoint for AgyMol.

Created in Antigravity by Prof. Andres Reyes, Universidad Nacional de Colombia.
"""

import argparse
import logging
import logging.handlers
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Optional

__version__ = "1.2.2"
__author__ = "Prof. Andres Reyes, Universidad Nacional de Colombia"

_REQUIRED = {
    "PyQt6": "PyQt6",
    "OpenGL": "PyOpenGL",
    "numpy": "numpy",
    "scipy": "scipy",
}


def _install_window_resize_filter(app, QtCore, QtWidgets) -> None:
    """Enable size grips on dialogs and Ctrl+Arrow width/height resizing on all windows."""

    _watched = frozenset(
        (
            QtCore.QEvent.Type.Polish,
            QtCore.QEvent.Type.Show,
            QtCore.QEvent.Type.ShortcutOverride,
            QtCore.QEvent.Type.KeyPress,
        )
    )

    class _WindowResizeFilter(QtCore.QObject):
        def eventFilter(self, obj, event):
            etype = event.type()
            if etype not in _watched:
                return False
            if (
                etype == QtCore.QEvent.Type.Polish
                and isinstance(obj, QtWidgets.QDialog)
                and not obj.isVisible()
            ):
                obj.setSizeGripEnabled(True)
                flags = obj.windowFlags()
                want_flags = (
                    QtCore.Qt.WindowType.WindowMinimizeButtonHint
                    | QtCore.Qt.WindowType.WindowMaximizeButtonHint
                )
                if (flags & want_flags) != want_flags:
                    obj.setWindowFlags(flags | want_flags)
            elif etype == QtCore.QEvent.Type.Show and isinstance(obj, QtWidgets.QDialog):
                obj.setSizeGripEnabled(True)
            elif etype in (QtCore.QEvent.Type.ShortcutOverride, QtCore.QEvent.Type.KeyPress):
                active = QtWidgets.QApplication.activeWindow()
                if event.key() == QtCore.Qt.Key.Key_F11 and isinstance(
                    active, (QtWidgets.QDialog, QtWidgets.QDockWidget)
                ):
                    if etype == QtCore.QEvent.Type.ShortcutOverride:
                        event.accept()
                        return True
                    if isinstance(active, QtWidgets.QDockWidget) and not active.isFloating():
                        active.setFloating(True)
                    if active.isFullScreen():
                        active.showNormal()
                    else:
                        active.showFullScreen()
                    return True
                mods = event.modifiers()
                ctrl_only = (
                    (mods & QtCore.Qt.KeyboardModifier.ControlModifier)
                    and not (mods & QtCore.Qt.KeyboardModifier.AltModifier)
                    and not (mods & QtCore.Qt.KeyboardModifier.ShiftModifier)
                )
                focus = QtWidgets.QApplication.focusWidget()
                in_text = isinstance(
                    focus,
                    (
                        QtWidgets.QLineEdit,
                        QtWidgets.QTextEdit,
                        QtWidgets.QPlainTextEdit,
                        QtWidgets.QAbstractSpinBox,
                    ),
                )
                # QMainWindow has its own ApplicationShortcut Ctrl+Arrow handler (_on_ctrl_arrow_resize); never hijack it
                if (
                    ctrl_only
                    and active is not None
                    and not in_text
                    and not isinstance(active, QtWidgets.QMainWindow)
                    and event.key()
                    in (
                        QtCore.Qt.Key.Key_Left,
                        QtCore.Qt.Key.Key_Right,
                        QtCore.Qt.Key.Key_Up,
                        QtCore.Qt.Key.Key_Down,
                    )
                ):
                    key = event.key()
                    want_orient = (
                        QtCore.Qt.Orientation.Horizontal
                        if key in (QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Right)
                        else QtCore.Qt.Orientation.Vertical
                    )

                    # Check for a visible multi-pane QSplitter in the arrow's orientation
                    def _visible_pane_count(sp):
                        return sum(
                            1
                            for i in range(sp.count())
                            if sp.widget(i) is not None and not sp.widget(i).isHidden()
                        )

                    target_sp = None
                    w_cur = focus
                    while w_cur is not None and w_cur is not active.parent():
                        if (
                            isinstance(w_cur, QtWidgets.QSplitter)
                            and w_cur.orientation() == want_orient
                            and _visible_pane_count(w_cur) >= 2
                        ):
                            target_sp = w_cur
                            break
                        w_cur = w_cur.parentWidget()
                    if target_sp is None:
                        for sp in active.findChildren(QtWidgets.QSplitter):
                            if (
                                sp.isVisible()
                                and sp.orientation() == want_orient
                                and _visible_pane_count(sp) >= 2
                            ):
                                target_sp = sp
                                break

                    if target_sp is not None:
                        if etype == QtCore.QEvent.Type.ShortcutOverride:
                            event.accept()
                            return True
                        sizes = target_sp.sizes()
                        vis_idx = [
                            i
                            for i in range(target_sp.count())
                            if target_sp.widget(i) is not None
                            and not target_sp.widget(i).isHidden()
                        ]
                        if len(vis_idx) >= 2:
                            i0, i1 = vis_idx[0], vis_idx[1]
                            # Arrow direction matches divider movement:
                            # Ctrl+Left/Up moves divider left/up (-40); Ctrl+Right/Down moves divider right/down (+40)
                            delta = (
                                -40 if key in (QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Up) else 40
                            )
                            if sizes[i0] + delta >= 80 and sizes[i1] - delta >= 80:
                                sizes[i0] += delta
                                sizes[i1] -= delta
                                target_sp.setSizes(sizes)
                        return True
                    elif not active.isFullScreen():
                        # Only 1 pane open in this orientation: resize window up to full screen width/height
                        if etype == QtCore.QEvent.Type.ShortcutOverride:
                            event.accept()
                            return True
                        step = 40
                        scr = active.screen() or QtWidgets.QApplication.primaryScreen()
                        avail = (
                            scr.availableGeometry()
                            if scr is not None
                            else QtCore.QRect(0, 0, 1920, 1080)
                        )
                        w, h = active.width(), active.height()
                        if key == QtCore.Qt.Key.Key_Left:
                            active.resize(max(active.minimumWidth(), w - step), h)
                        elif key == QtCore.Qt.Key.Key_Right:
                            active.resize(min(avail.width(), w + step), h)
                        elif key == QtCore.Qt.Key.Key_Up:
                            active.resize(w, max(active.minimumHeight(), h - step))
                        elif key == QtCore.Qt.Key.Key_Down:
                            active.resize(w, min(avail.height(), h + step))
                        return True
            return False

    flt = _WindowResizeFilter(app)
    app._window_resize_filter = flt
    app.installEventFilter(flt)


def _install_linux_grab_guard(app, QtCore, QtWidgets) -> None:
    """Prevent stuck X11/XWayland/Wayland pointer & popup grabs when switching apps on Linux."""

    class _LinuxGrabGuard(QtCore.QObject):
        def eventFilter(self, obj, event):
            etype = event.type()
            if etype in (
                QtCore.QEvent.Type.ApplicationDeactivate,
                QtCore.QEvent.Type.WindowDeactivate,
            ):
                try:
                    for _ in range(8):
                        popup = app.activePopupWidget()
                        if popup is None:
                            break
                        popup.close()
                    grabber = QtWidgets.QWidget.mouseGrabber()
                    if grabber is not None:
                        grabber.releaseMouse()
                    kb_grabber = QtWidgets.QWidget.keyboardGrabber()
                    if kb_grabber is not None:
                        kb_grabber.releaseKeyboard()
                    if etype == QtCore.QEvent.Type.ApplicationDeactivate:
                        for top in app.topLevelWidgets():
                            viewer = getattr(top, "viewer", None)
                            if viewer is not None:
                                for flag in (
                                    "atom_move_drag_active",
                                    "torsion_drag_active",
                                    "band_active",
                                    "right_dragged",
                                    "_ignore_next_left_release",
                                ):
                                    if getattr(viewer, flag, False):
                                        setattr(viewer, flag, False)
                                if getattr(viewer, "active_gizmo_axis", None) is not None:
                                    viewer.active_gizmo_axis = None
                except Exception:
                    pass
            return False

    guard = _LinuxGrabGuard(app)
    app._linux_grab_guard = guard
    app.installEventFilter(guard)


def _check_dependencies() -> None:
    """Exit with a readable message if a required package is missing (zero eager imports)."""
    import importlib.util

    missing = []
    for module, pip_name in _REQUIRED.items():
        if importlib.util.find_spec(module) is None:
            missing.append(pip_name)
    if missing:
        sys.stderr.write(
            "AgyMol cannot start: missing Python package(s): "
            + ", ".join(missing)
            + "\nInstall them with:\n    pip install "
            + " ".join(missing)
            + "\n(or run: pip install -r requirements.txt)\n"
        )
        sys.exit(1)


def _log_startup_environment() -> None:
    """Log structured diagnostic line for support & debugging."""
    import importlib.util
    import shutil

    log = logging.getLogger("agymolden")

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    qt_ver = "unknown"
    try:
        from PyQt6.QtCore import PYQT_VERSION_STR

        qt_ver = PYQT_VERSION_STR
    except Exception:
        logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

    opts = {}
    for pkg in ("rdkit", "pyscf", "skimage", "cclib"):
        opts[pkg] = "yes" if importlib.util.find_spec(pkg) is not None else "no"

    bins = {}
    for b in ("orca", "g16", "g09", "xtb", "crest"):
        bins[b] = "found" if shutil.which(b) is not None else "missing"

    g_status = "yes" if bins["g16"] == "found" or bins["g09"] == "found" else "no"
    log.info(
        f"AgyMol v{__version__} starting on {sys.platform} | Python {py_ver} | PyQt6 {qt_ver} | "
        f"Libs: rdkit={opts['rdkit']}, pyscf={opts['pyscf']}, cclib={opts['cclib']} | "
        f"Bins: orca={bins['orca']}, xtb={bins['xtb']}, gaussian={g_status}"
    )


def _log_file_path() -> str:
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "state"
    )
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", base)
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Logs")
    return os.path.join(base, "agymolden", "agymolden.log")


def _setup_logging(debug: bool) -> None:
    """Log to a rotating file (and to the console with --debug)."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        path = _log_file_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            path, maxBytes=500_000, backupCount=2, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass  # logging must never prevent the program from starting
    if debug:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


def _install_excepthook(QtWidgets) -> None:
    """Show unexpected errors in a dialog (the GUI exe has no console)."""
    _in_hook = False

    def hook(exc_type, exc, tb):
        nonlocal _in_hook
        if _in_hook:
            # Prevent recursive repaint / message box loops
            return
        _in_hook = True
        try:
            text = "".join(traceback.format_exception(exc_type, exc, tb))
            logging.getLogger("agymolden").error("Unexpected error:\n%s", text)
            sys.stderr.write(text)
            if QtWidgets.QApplication.instance() is not None:
                box = QtWidgets.QMessageBox()
                box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
                box.setWindowTitle("AgyMol - Unexpected error")
                box.setText(f"{exc_type.__name__}: {exc}")
                box.setDetailedText(text)
                box.exec()
        finally:
            _in_hook = False

    sys.excepthook = hook


def _find_system_libstdcpp() -> Optional[str]:
    """Return the host system libstdc++.so.6 path across Linux distros/architectures."""
    machine = (platform.machine() or "").strip()
    candidates = []
    if machine:
        candidates.append(f"/usr/lib/{machine}-linux-gnu/libstdc++.so.6")
    candidates.extend(
        [
            "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
            "/usr/lib/aarch64-linux-gnu/libstdc++.so.6",
            "/usr/lib64/libstdc++.so.6",
            "/usr/lib/libstdc++.so.6",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _configure_linux_display_platform(
    force_in_pytest: bool = False,
    render_image: bool = False,
) -> None:
    """Configure Qt and PyOpenGL display backends consistently on Linux.

    Handles Wayland+XWayland, pure Wayland, pure X11, and headless offscreen
    rendering before OpenGL or QApplication is initialized.
    """
    if not sys.platform.startswith("linux"):
        return

    has_display = bool(os.environ.get("DISPLAY"))
    has_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    is_wayland_session = os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland" or has_wayland

    if not os.environ.get("QT_QPA_PLATFORM") and (
        force_in_pytest or not os.environ.get("PYTEST_CURRENT_TEST")
    ):
        if not has_display and not has_wayland:
            if render_image:
                os.environ["QT_QPA_PLATFORM"] = "offscreen"
        elif (
            is_wayland_session and has_display and os.environ.get("AGYMOLDEN_ALLOW_WAYLAND") != "1"
        ):
            os.environ["QT_QPA_PLATFORM"] = "xcb"

    qpa_raw = os.environ.get("QT_QPA_PLATFORM", "")
    qpa_primary = qpa_raw.split(";")[0].strip().lower()

    if qpa_primary == "offscreen":
        return

    if qpa_primary == "xcb" or (not qpa_primary and has_display and not is_wayland_session):
        if not os.environ.get("PYOPENGL_PLATFORM"):
            os.environ["PYOPENGL_PLATFORM"] = "glx"
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        os.environ.setdefault("QT_SCALE_FACTOR_ROUNDING_POLICY", "PassThrough")
    elif qpa_primary.startswith("wayland") or (
        not qpa_primary and is_wayland_session and not has_display
    ):
        if not os.environ.get("PYOPENGL_PLATFORM"):
            os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        os.environ.setdefault("QT_SCALE_FACTOR_ROUNDING_POLICY", "PassThrough")


def _try_reuse_running_instance(args) -> bool:
    """Send IPC request to an already-running AgyMolden window for instant open."""
    try:
        from .companion import _send_local_ipc

        if getattr(args, "file", None):
            payload = {"action": "open", "file": str(Path(args.file).resolve())}
        else:
            payload = {"action": "focus"}
        return bool(_send_local_ipc("agymolden_companion_ipc", payload))
    except Exception:
        return False


def main(argv=None):
    raw_args = sys.argv[1:] if argv is None else argv
    if raw_args and raw_args[0] in (
        "parse",
        "gen",
        "check",
        "convert",
        "bundle",
        "doctor",
        "install-desktop",
        "mcp",
        "--mcp",
        "render",
    ):
        if raw_args[0] in ("mcp", "--mcp"):
            from .mcp_server import run_mcp_server_stdio

            run_mcp_server_stdio()
            sys.exit(0)
        from .cli import (
            build_cli_parser,
            cmd_bundle,
            cmd_check,
            cmd_convert,
            cmd_doctor,
            cmd_gen,
            cmd_install_desktop,
            cmd_mcp,
            cmd_parse,
            cmd_render,
        )

        cli_p = build_cli_parser()
        cli_args = cli_p.parse_args(raw_args)
        if cli_args.subcommand == "parse":
            sys.exit(cmd_parse(cli_args))
        elif cli_args.subcommand == "gen":
            sys.exit(cmd_gen(cli_args))
        elif cli_args.subcommand == "check":
            sys.exit(cmd_check(cli_args))
        elif cli_args.subcommand == "convert":
            sys.exit(cmd_convert(cli_args))
        elif cli_args.subcommand == "bundle":
            sys.exit(cmd_bundle(cli_args))
        elif cli_args.subcommand == "doctor":
            sys.exit(cmd_doctor(cli_args))
        elif cli_args.subcommand == "install-desktop":
            sys.exit(cmd_install_desktop(cli_args))
        elif cli_args.subcommand == "mcp":
            sys.exit(cmd_mcp(cli_args))
        elif cli_args.subcommand == "render":
            sys.exit(cmd_render(cli_args))

    parser = argparse.ArgumentParser(
        prog="agymolden",
        description="AgyMol - Z-Matrix molecular builder & quantum chemistry viewer",
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="molecule file to open (.zmat, .inp, .gjf, .xyz, .cube, .molden, .out, .log)",
    )
    parser.add_argument(
        "--render-image",
        dest="render_image",
        help="render publication-quality PNG offscreen and exit without opening GUI",
    )
    parser.add_argument(
        "--width", type=int, default=1920, help="image render width in pixels (default: 1920)"
    )
    parser.add_argument(
        "--height", type=int, default=1080, help="image render height in pixels (default: 1080)"
    )
    parser.add_argument(
        "--background",
        dest="background",
        choices=["dark", "white", "transparent"],
        default="dark",
        help="render image background color: dark, white, or transparent (default: dark)",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="render image with transparent background (shorthand for --background transparent)",
    )
    parser.add_argument(
        "--scale", type=float, default=None, help="global UI scale factor, e.g. 1.25 or 1.5"
    )
    parser.add_argument(
        "--font-size",
        dest="font_size",
        type=int,
        default=None,
        help="base UI font size in points (8-22)",
    )
    parser.add_argument(
        "--new-window",
        action="store_true",
        help="Force opening a new window instead of reusing a running instance",
    )
    parser.add_argument("--debug", action="store_true", help="verbose logging to the console")
    parser.add_argument("--version", action="version", version=f"AgyMol {__version__}")
    args, qt_args = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    # Guard against Conda's bundled libstdc++.so.6 lacking GLIBCXX symbols needed by Mesa/OpenGL on Linux.
    # Only re-exec when Conda's Python or LD_LIBRARY_PATH is actually active — a standard .venv launched
    # from a shell with (base) CONDA_PREFIX set uses system libstdc++ directly and needs no restart.
    _exe_real = os.path.realpath(sys.executable).lower()
    _ld_lib_path = os.environ.get("LD_LIBRARY_PATH", "").lower()
    _using_conda_runtime = ("conda" in _exe_real) or ("conda" in _ld_lib_path)
    if (
        sys.platform.startswith("linux")
        and _using_conda_runtime
        and not os.environ.get("_AGYMOLDEN_LIBSTDCPP_CHECKED")
        and not os.environ.get("PYTEST_CURRENT_TEST")
        and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
    ):
        os.environ["_AGYMOLDEN_LIBSTDCPP_CHECKED"] = "1"
        sys_lib = _find_system_libstdcpp()
        if sys_lib:
            cur_preload = os.environ.get("LD_PRELOAD", "")
            if sys_lib not in cur_preload:
                # Remember the user's own value so child engines (ORCA etc.) don't inherit our preload
                os.environ["_AGYMOLDEN_ORIG_LD_PRELOAD"] = cur_preload
                os.environ["LD_PRELOAD"] = f"{sys_lib}:{cur_preload}".strip(":")
                os.execv(sys.executable, [sys.executable, "-m", "agymolden"] + sys.argv[1:])

    _configure_linux_display_platform(render_image=bool(args.render_image))
    _setup_logging(args.debug)
    _check_dependencies()
    _log_startup_environment()

    if (
        sys.platform.startswith("linux")
        and not args.render_image
        and not os.environ.get("QT_QPA_PLATFORM")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        sys.stderr.write(
            "AgyMol GUI cannot start: no graphical display (DISPLAY or WAYLAND_DISPLAY) detected.\n"
            "Options on headless Linux / SSH / HPC:\n"
            "  - Reconnect with X11 forwarding: ssh -X <host> (or use VNC / XPRA)\n"
            "  - Render offscreen: agymolden mol.xyz --render-image out.png\n"
            "  - Use headless CLI tools: agymolden doctor | parse | gen | check | convert\n"
        )
        sys.exit(1)

    # Prevent Conda's bundled libxkbcommon from failing to locate system XKB data on Linux/Wayland
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("XKB_CONFIG_ROOT")
        and os.path.isdir("/usr/share/X11/xkb")
    ):
        os.environ["XKB_CONFIG_ROOT"] = "/usr/share/X11/xkb"

    from PyQt6 import QtCore, QtGui, QtWidgets

    from .main_window import MainWindow
    from .ui_scale import (
        apply_live_font_size,
        apply_startup_scale_env,
        get_saved_font_size,
        install_ui_scale_filter,
    )

    apply_startup_scale_env(args.scale)

    # Suppress noisy benign Qt Wayland textinput focus warnings on Linux desktops
    existing_rules = os.environ.get("QT_LOGGING_RULES", "").strip()
    wayland_rule = "qt.qpa.wayland.textinput*=false"
    if wayland_rule not in existing_rules:
        QtCore.QLoggingCategory.setFilterRules(
            f"{existing_rules}\n{wayland_rule}".strip() if existing_rules else wayland_rule
        )

    # Enable shared OpenGL contexts before creating QApplication to prevent context recreation flicker
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)

    # Request a modern OpenGL core context (4.1 on macOS, 3.3 on Linux/Windows)
    # and a high-quality surface (24-bit depth + 4x MSAA + double buffering)
    # with 0-bit alpha for the window framebuffer. If the window framebuffer has an alpha channel,
    # semi-transparent objects (such as orbital lobes) blend alpha into the desktop compositor,
    # causing background windows / desktop wallpaper to bleed through the molecule!
    fmt = QtGui.QSurfaceFormat()
    if sys.platform == "darwin":
        fmt.setVersion(4, 1)
    else:
        fmt.setVersion(3, 3)
    fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setAlphaBufferSize(0)
    fmt.setSamples(4)
    fmt.setSwapBehavior(QtGui.QSurfaceFormat.SwapBehavior.DoubleBuffer)
    fmt.setSwapInterval(1)
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    from agymolden.native_style import apply_native_style, configure_platform_env

    configure_platform_env()
    app = QtWidgets.QApplication([sys.argv[0]] + qt_args)
    if not args.render_image and not args.new_window and _try_reuse_running_instance(args):
        sys.exit(0)
    apply_native_style(app, mode="dark")
    _icon_path = Path(__file__).resolve().parent.parent / "assets" / "icon-256.png"
    if _icon_path.exists():
        app.setWindowIcon(QtGui.QIcon(str(_icon_path)))
    from agymolden.session_state import install_file_dialog_session_memory
    from agymolden.ui_safeguards import install_low_resolution_safeguards

    install_file_dialog_session_memory()
    install_low_resolution_safeguards(app)
    app.setApplicationName("AgyMolden")
    # Keep legacy org name: it determines AppDataLocation (autosave/cache paths) and must stay stable
    app.setOrganizationName("AgyMolden")
    app.setApplicationVersion(__version__)
    _install_excepthook(QtWidgets)

    # Standard application font + live font-size scaling across stylesheets
    install_ui_scale_filter(app)
    _install_window_resize_filter(app, QtCore, QtWidgets)
    if sys.platform.startswith("linux"):
        _install_linux_grab_guard(app, QtCore, QtWidgets)
    init_pt = args.font_size if args.font_size is not None else get_saved_font_size()
    apply_live_font_size(init_pt, app=app, persist=(args.font_size is not None))

    window = MainWindow()

    # Headless / Batch rendering mode
    if args.render_image:
        if not args.file:
            sys.stderr.write(
                "Error: --render-image requires an input file (e.g., agymolden mol.xyz --render-image out.png)\n"
            )
            sys.exit(1)
        window.setProperty("_skip_screen_clamp", True)
        window.resize(args.width, args.height)
        window.show()
        window.open_path(args.file)
        QtWidgets.QApplication.processEvents()
        is_transparent = args.transparent or (args.background == "transparent")
        bg_mode = "white" if args.background == "white" else "dark"
        window.export_image(
            args.render_image, transparent=is_transparent, bg_mode=bg_mode, scale=1, clean_only=True
        )
        bg_desc = "transparent" if is_transparent else bg_mode
        print(
            f"Successfully rendered {args.width}x{args.height} image ({bg_desc} background) to: {args.render_image}"
        )
        sys.exit(0)

    window.showMaximized()
    if args.file:
        window.open_path(args.file)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
