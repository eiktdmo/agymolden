"""Companion IPC bridge between AgyMol and agemacs."""

import json
import os
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from PyQt6 import QtCore, QtWidgets

try:
    from PyQt6 import QtNetwork
except ImportError:
    QtNetwork = None  # type: ignore[assignment]


def ipc_server_name(base: str) -> str:
    if hasattr(os, "getuid"):
        return f"{base}_{os.getuid()}"
    return base


def _clean_subprocess_env() -> Dict[str, str]:
    """Return a clean environment stripped of AppImage/PyInstaller/venv/AgyMol wrapper variables."""
    env = os.environ.copy()
    for var in (
        "APPIMAGE",
        "APPDIR",
        "OWD",
        "ARGV0",
        "PYTHONHOME",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "QT_QPA_PLATFORM",
        "PYOPENGL_PLATFORM",
        "QT_SCALE_FACTOR",
        "QT_SCREEN_SCALE_FACTORS",
        "QT_AUTO_SCREEN_SCALE_FACTOR",
        "QT_ENABLE_HIGHDPI_SCALING",
        "QT_SCALE_FACTOR_ROUNDING_POLICY",
        "QT_PLUGIN_PATH",
        "_AGYMOLDEN_LIBSTDCPP_CHECKED",
        "_MEIPASS",
        "_MEIPASS2",
    ):
        env.pop(var, None)
    if "XDG_DATA_DIRS" in env:
        xdg_parts = [p for p in env["XDG_DATA_DIRS"].split(os.pathsep) if "/tmp/.mount_" not in p]
        if xdg_parts:
            env["XDG_DATA_DIRS"] = os.pathsep.join(xdg_parts)
        else:
            env.pop("XDG_DATA_DIRS", None)
    if "_AGYMOLDEN_ORIG_LD_PRELOAD" in env:
        orig_preload = env.pop("_AGYMOLDEN_ORIG_LD_PRELOAD")
        if orig_preload:
            env["LD_PRELOAD"] = orig_preload
        else:
            env.pop("LD_PRELOAD", None)
    if "LD_LIBRARY_PATH_ORIG" in env:
        env["LD_LIBRARY_PATH"] = env.pop("LD_LIBRARY_PATH_ORIG")
    elif "LD_LIBRARY_PATH" in env:
        parts = [p for p in env["LD_LIBRARY_PATH"].split(os.pathsep) if "/tmp/.mount_" not in p]
        if parts:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def _find_agemacs_appimage(search_dirs: List[str]) -> Optional[str]:
    """Search candidate directories for an Agemacs / AgyEditor AppImage."""
    matches: List[Tuple[float, str]] = []
    seen_dirs = set()
    for d in search_dirs:
        if not d:
            continue
        norm_d = os.path.abspath(os.path.expanduser(d))
        if norm_d in seen_dirs or not os.path.isdir(norm_d):
            continue
        seen_dirs.add(norm_d)
        try:
            for entry in os.scandir(norm_d):
                if not entry.is_file():
                    continue
                low = entry.name.lower()
                if low.endswith(".appimage") and ("agemacs" in low or "agyeditor" in low):
                    try:
                        mtime = entry.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    matches.append((mtime, entry.path))
        except OSError:
            continue
    if not matches:
        return None
    matches.sort(reverse=True)
    best = matches[0][1]
    if os.name != "nt" and not os.access(best, os.X_OK):
        try:
            os.chmod(best, os.stat(best).st_mode | 0o111)
        except OSError:
            pass
    return best


def find_agemacs_command(
    extra_dirs: Optional[List[str]] = None,
) -> Optional[Tuple[List[str], Optional[str]]]:
    """Locate an agemacs executable, AppImage, or source launcher.

    Returns ``(cmd_prefix, cwd)`` or ``None`` if not found.
    """
    for env_key in ("AGEMACS_BIN", "AGEMACS_APPIMAGE"):
        explicit = os.environ.get(env_key, "").strip()
        if explicit and os.path.isfile(explicit):
            if os.name != "nt" and not os.access(explicit, os.X_OK):
                try:
                    os.chmod(explicit, os.stat(explicit).st_mode | 0o111)
                except OSError:
                    pass
            return ([explicit], os.path.dirname(os.path.abspath(explicit)))

    agemacs_bin = shutil.which("agemacs")
    if agemacs_bin:
        return ([agemacs_bin], None)

    appimage_path = os.environ.get("APPIMAGE", "").strip()
    appimage_dir = os.path.dirname(os.path.abspath(appimage_path)) if appimage_path else ""
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    appimage_dirs: List[str] = []
    if extra_dirs:
        appimage_dirs.extend(extra_dirs)
    if appimage_dir:
        appimage_dirs.append(appimage_dir)
    appimage_dirs.extend(
        [
            os.environ.get("AGEMACS_DIR", ""),
            os.path.expanduser("~/Applications"),
            os.path.expanduser("~/Programs"),
            os.path.expanduser("~/Programs/agemacs"),
            os.path.expanduser("~/Programs/agemacs/dist"),
            os.path.expanduser("~/Programs/agyapps/agemacs"),
            os.path.expanduser("~/Programs/agyapps/agemacs/dist"),
            os.path.expanduser("~/Downloads"),
            os.path.expanduser("~/Desktop"),
            os.path.expanduser("~/.local/bin"),
            os.path.dirname(proj_root),
        ]
    )
    found_appimage = _find_agemacs_appimage(appimage_dirs)
    if found_appimage:
        return ([found_appimage], os.path.dirname(os.path.abspath(found_appimage)))

    candidate_dirs = [
        os.environ.get("AGEMACS_DIR", ""),
        os.path.join(appimage_dir, "agemacs") if appimage_dir else "",
        os.path.expanduser("~/Programs/agemacs"),
        os.path.expanduser("~/Programs/agyapps/agemacs"),
        os.path.expanduser("~/Projects/agemacs"),
        os.path.expanduser("~/agyprojects/agemacs"),
        os.path.expanduser("~/agemacs"),
        os.path.abspath(os.path.join(proj_root, "..", "agemacs")),
        os.path.abspath(os.path.join(proj_root, "..", "agyprojects", "agemacs")),
    ]
    for agemacs_dir in candidate_dirs:
        if not agemacs_dir or not os.path.isdir(agemacs_dir):
            continue
        if os.name == "nt":
            bat = os.path.join(agemacs_dir, "agemacs.bat")
            if os.path.isfile(bat):
                return ([bat], agemacs_dir)
        else:
            launcher = os.path.join(agemacs_dir, "agemacs")
            if os.path.isfile(launcher) and os.access(launcher, os.X_OK):
                return ([launcher], agemacs_dir)
        for cand in ("editor.py", "agemacs.py", "main.py"):
            script = os.path.join(agemacs_dir, cand)
            if os.path.isfile(script):
                py_cands = (
                    [
                        os.path.join(agemacs_dir, ".venv", "Scripts", "python.exe"),
                        os.path.join(agemacs_dir, "agemacs_env", "Scripts", "python.exe"),
                    ]
                    if os.name == "nt"
                    else [
                        os.path.join(agemacs_dir, ".venv", "bin", "python"),
                        os.path.join(agemacs_dir, "agemacs_env", "bin", "python"),
                    ]
                )
                py_exe = next((p for p in py_cands if os.path.isfile(p)), sys.executable)
                return ([py_exe, script], agemacs_dir)

    return None


def _release_active_qt_grabs() -> None:
    """Close any open popup menus and release mouse/keyboard grabs before raising/launching agemacs.

    On Linux Wayland/XWayland, raising or spawning a native Wayland window while an XWayland
    QMenu still holds an un-flushed X11 pointer grab can wedge mouse input.
    """
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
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
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    except Exception:
        pass


def send_to_agemacs(targets: List[str], parent: Optional[QtWidgets.QWidget] = None) -> bool:
    """Open target files in a running agemacs instance via IPC, or launch agemacs (including AppImage)."""
    import logging

    clean_targets = [os.path.abspath(str(t)) for t in targets if t]
    if not clean_targets:
        return False

    _release_active_qt_grabs()

    if QtNetwork is not None:
        if _send_local_ipc("agemacs_companion_ipc", {"action": "open", "files": clean_targets}):
            _release_active_qt_grabs()
            return True

    found = find_agemacs_command()
    if found is not None:
        cmd, cwd = found
        popen_kwargs: Dict[str, object] = {
            "cwd": cwd,
            "env": _clean_subprocess_env(),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        try:
            subprocess.Popen(cmd + clean_targets, **popen_kwargs)  # type: ignore[arg-type]
            _release_active_qt_grabs()
            return True
        except OSError as exc:
            logging.getLogger(__name__).warning("Failed to launch agemacs (%s): %s", cmd, exc)
            return False

    return False


def send_text_to_agemacs(
    filename: str,
    content: str,
    parent: Optional[QtWidgets.QWidget] = None,
) -> bool:
    """Write generated text (XYZ, ZMAT, ORCA/Gaussian input, etc.) to a temp file and open it in agemacs."""
    import tempfile

    safe_name = os.path.basename(filename or "agymolden_export.txt")
    out_dir = os.path.join(tempfile.gettempdir(), "agymolden_agemacs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, safe_name)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return send_to_agemacs([out_path], parent)


def send_ipc_payload_to_agemacs(payload: dict) -> bool:
    """Send a JSON IPC payload to a running agemacs instance."""
    if QtNetwork is None or not isinstance(payload, dict):
        return False
    return _send_local_ipc("agemacs_companion_ipc", payload)


def start_agymolden_ipc(window: QtWidgets.QMainWindow) -> None:
    """Start QLocalServer on 'agymolden_companion_ipc' to accept files and focus/export commands from agemacs."""
    if QtNetwork is None:
        return
    try:
        server_name = ipc_server_name("agymolden_companion_ipc")
        probe = QtNetwork.QLocalSocket()
        probe.connectToServer(server_name)
        live = probe.waitForConnected(80)
        probe.abort()
        probe.deleteLater()
        if not live:
            QtNetwork.QLocalServer.removeServer(server_name)
        server = QtNetwork.QLocalServer(window)
    except Exception:
        return

    def _on_connection() -> None:
        while server.hasPendingConnections():
            sock = server.nextPendingConnection()
            if sock is None:
                continue
            sock.waitForReadyRead(500)
            raw = bytes(sock.readAll()).decode("utf-8", errors="ignore").strip()
            sock.disconnectFromServer()
            sock.deleteLater()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                msg = {"action": "open", "file": raw}
            if not isinstance(msg, dict):
                continue
            action = msg.get("action")
            if action == "open":
                path = msg.get("file") or (msg.get("files") or [None])[0]
                if path and os.path.isfile(path):

                    def _open_and_raise(p: str = path) -> None:
                        _release_active_qt_grabs()
                        window.open_path(p)
                        window.showNormal()
                        window.raise_()
                        window.activateWindow()

                    QtCore.QTimer.singleShot(0, _open_and_raise)
            elif action == "focus":
                def _focus_target(m: dict = msg) -> None:
                    _release_active_qt_grabs()
                    path = m.get("file")
                    cur = getattr(window, "current_file_path", None) or getattr(window, "_current_path", None)
                    if path and os.path.isfile(path) and (not cur or os.path.abspath(str(cur)) != os.path.abspath(str(path))):
                        window.open_path(path)
                    step = m.get("step")
                    if step is not None and hasattr(window, "slider_trajectory"):
                        s_idx = max(0, min(int(step), window.slider_trajectory.maximum()))
                        window.slider_trajectory.setValue(s_idx)
                    mo = m.get("mo")
                    if mo is not None and hasattr(window, "table_orbitals"):
                        m_idx = int(mo)
                        if 0 <= m_idx < window.table_orbitals.rowCount():
                            window.table_orbitals.selectRow(m_idx)
                            if hasattr(window, "_on_mo_row_clicked"):
                                window._on_mo_row_clicked(m_idx)
                    mode = m.get("mode")
                    if mode is not None and hasattr(window, "table_vibrations"):
                        v_idx = int(mode)
                        if 0 <= v_idx < window.table_vibrations.rowCount():
                            window.table_vibrations.selectRow(v_idx)
                    window.showNormal()
                    window.raise_()
                    window.activateWindow()

                QtCore.QTimer.singleShot(0, _focus_target)
            elif action == "highlight_atom":
                def _highlight_atom(m: dict = msg) -> None:
                    _release_active_qt_grabs()
                    idx = m.get("index")
                    if idx is not None and hasattr(window, "viewer") and window.viewer is not None:
                        try:
                            atom_idx = int(idx)
                            window.viewer.selected_atom_idx = atom_idx
                            window.viewer.multi_selected = {atom_idx}
                            if hasattr(window.viewer, "focus_on_selection"):
                                window.viewer.focus_on_selection()
                            window.viewer.update()
                        except Exception:
                            pass
                    window.showNormal()
                    window.raise_()
                    window.activateWindow()

                QtCore.QTimer.singleShot(0, _highlight_atom)
            elif action == "export_figure":
                def _export_fig(m: dict = msg) -> None:
                    _release_active_qt_grabs()
                    path = m.get("file")
                    cur = getattr(window, "current_file_path", None) or getattr(window, "_current_path", None)
                    if path and os.path.isfile(path) and (not cur or os.path.abspath(str(cur)) != os.path.abspath(str(path))):
                        window.open_path(path)
                    out_path = str(m.get("out_path") or "").strip()
                    if not out_path:
                        return
                    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                    window.export_image(
                        out_path,
                        bg_mode=m.get("bg_mode", "white"),
                        scale=int(m.get("scale", 2)),
                        clean_only=bool(m.get("clean_only", True)),
                        dpi=int(m.get("dpi", 300)),
                    )
                    if m.get("reply_to_agemacs", True) and os.path.isfile(out_path):
                        send_ipc_payload_to_agemacs({
                            "action": "insert_figure",
                            "file": out_path,
                            "caption": str(m.get("caption") or ""),
                        })

                QtCore.QTimer.singleShot(0, _export_fig)

    server.newConnection.connect(_on_connection)
    server.listen(server_name)
    window._companion_server = server


def _send_local_ipc(server_name: str, payload: dict) -> bool:
    if QtNetwork is None:
        return False
    candidates = [ipc_server_name(server_name)]
    if candidates[0] != server_name:
        candidates.append(server_name)
    data = (json.dumps(payload) + "\n").encode("utf-8")
    for cand in candidates:
        sock = QtNetwork.QLocalSocket()
        try:
            sock.connectToServer(cand)
            if not sock.waitForConnected(250):
                continue
            sock.write(data)
            sock.flush()
            sock.waitForBytesWritten(250)
            sock.disconnectFromServer()
            if sock.state() != QtNetwork.QLocalSocket.LocalSocketState.UnconnectedState:
                sock.waitForDisconnected(80)
            return True
        except Exception:
            continue
        finally:
            sock.abort()
            sock.deleteLater()
    return False


def _resolve_sibling_app(app_name: str, rel_script: str) -> Optional[List[str]]:
    exe = shutil.which(app_name)
    if exe:
        return [exe]
    search_roots = [
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ]
    appimage_path = os.environ.get("APPIMAGE", "").strip()
    if appimage_path:
        search_roots.insert(0, os.path.dirname(os.path.abspath(appimage_path)))
    for repo_root in search_roots:
        app_dir = os.path.join(repo_root, app_name)
        candidate = os.path.join(app_dir, rel_script)
        if os.path.isfile(candidate):
            venv_py = os.path.join(app_dir, ".venv", "bin", "python")
            py_exe = venv_py if os.path.isfile(venv_py) else (shutil.which("python3") or sys.executable)
            return [py_exe, candidate]
    return None


def open_in_agydesk(root_dir: str, tab: str = "search", query: str = "") -> str:
    """Open AgyDesk scoped to *root_dir* via IPC, or spawn it."""
    payload = {"action": "search", "root": str(root_dir), "tab": tab}
    if query:
        payload["query"] = query
    if _send_local_ipc("agydesk_companion_ipc", payload):
        return "ipc"
    cmd = _resolve_sibling_app("agydesk", os.path.join("qt_ui", "agydesk_qt.py"))
    if cmd:
        args = cmd + [str(root_dir), "--tab", tab]
        if query:
            args.extend(["--query", query])
        kwargs: Dict[str, object] = {
            "env": _clean_subprocess_env(),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            kwargs["start_new_session"] = True
        try:
            _release_active_qt_grabs()
            subprocess.Popen(args, **kwargs)  # type: ignore[arg-type]
            return "spawn"
        except OSError:
            return "missing"
    return "missing"


def reveal_in_agyfiles(path: str) -> str:
    """Reveal *path* in AgyFiles via IPC, or spawn it."""
    if _send_local_ipc("agyfiles_companion_ipc", {"action": "reveal", "path": str(path)}):
        return "ipc"
    cmd = _resolve_sibling_app("agyfiles", os.path.join("qt_ui", "agyfiles_qt.py"))
    if cmd:
        target = path if os.path.isdir(path) else os.path.dirname(path)
        kwargs: Dict[str, object] = {
            "env": _clean_subprocess_env(),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name != "nt":
            kwargs["start_new_session"] = True
        try:
            _release_active_qt_grabs()
            subprocess.Popen(cmd + [target], **kwargs)  # type: ignore[arg-type]
            return "spawn"
        except OSError:
            return "missing"
    return "missing"
