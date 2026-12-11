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
        "_AGYMOLDEN_LIBSTDCPP_CHECKED",
        "_MEIPASS",
        "_MEIPASS2",
    ):
        env.pop(var, None)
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
        os.path.expanduser("~/Projects/agemacs"),
        os.path.expanduser("~/Insync/Desktop/agyprojects/agemacs"),
        os.path.expanduser("~/Desktop/agyprojects/agemacs"),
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
                return ([sys.executable, script], agemacs_dir)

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
        sock = QtNetwork.QLocalSocket()
        sock.connectToServer("agemacs_companion_ipc")
        if sock.waitForConnected(150):
            payload = json.dumps({"action": "open", "files": clean_targets}).encode("utf-8")
            sock.write(payload)
            sock.flush()
            sock.waitForBytesWritten(150)
            sock.disconnectFromServer()
            if sock.state() != QtNetwork.QLocalSocket.LocalSocketState.UnconnectedState:
                sock.waitForDisconnected(80)
            sock.deleteLater()
            _release_active_qt_grabs()
            return True
        sock.deleteLater()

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


def start_agymolden_ipc(window: QtWidgets.QMainWindow) -> None:
    """Start QLocalServer on 'agymolden_companion_ipc' to accept files from agemacs."""
    if QtNetwork is None:
        return
    try:
        server_name = "agymolden_companion_ipc"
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
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                msg = {"action": "open", "file": raw}
            if msg.get("action") == "open":
                path = msg.get("file") or (msg.get("files") or [None])[0]
                if path and os.path.isfile(path):

                    def _open_and_raise(p: str = path) -> None:
                        _release_active_qt_grabs()
                        window.open_path(p)
                        window.showNormal()
                        window.raise_()
                        window.activateWindow()

                    QtCore.QTimer.singleShot(0, _open_and_raise)

    server.newConnection.connect(_on_connection)
    server.listen(server_name)
    window._companion_server = server
