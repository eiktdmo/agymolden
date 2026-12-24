"""
Base Calculation Runner Interface.

Manages external calculation processes (via QProcess or subprocess), captures live stdout/stderr,
parses geometry/energy updates on the fly, and emits Qt signals for UI components.
"""

import os
import re

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

import enum
import logging
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PyQt6 import QtCore

log = logging.getLogger(__name__)


def _restore_user_ld_preload(q_env) -> None:
    """Undo the GUI-only libstdc++ LD_PRELOAD (see run.py / agymolden.__init__) for child engines.

    The system libstdc++ is preloaded so Mesa/OpenGL work under Conda, but QM engines that ship
    their own C++ runtime (e.g. ORCA 6.x) abort with "free(): invalid pointer" when they inherit it.
    """
    if not q_env.contains("_AGYMOLDEN_ORIG_LD_PRELOAD"):
        return
    orig = q_env.value("_AGYMOLDEN_ORIG_LD_PRELOAD")
    q_env.remove("_AGYMOLDEN_ORIG_LD_PRELOAD")
    q_env.remove("_AGYMOLDEN_LIBSTDCPP_CHECKED")
    if orig:
        q_env.insert("LD_PRELOAD", orig)
    else:
        q_env.remove("LD_PRELOAD")


def _sanitize_qm_subprocess_env(q_env) -> None:
    """Strip GUI/AppImage/PyInstaller wrapper variables from a QProcessEnvironment."""
    _restore_user_ld_preload(q_env)
    for var in (
        "APPIMAGE",
        "APPDIR",
        "OWD",
        "ARGV0",
        "PYTHONHOME",
        "_MEIPASS",
        "_MEIPASS2",
        "QT_QPA_PLATFORM",
        "PYOPENGL_PLATFORM",
        "QT_SCALE_FACTOR",
        "QT_SCREEN_SCALE_FACTORS",
        "QT_AUTO_SCREEN_SCALE_FACTOR",
        "QT_ENABLE_HIGHDPI_SCALING",
        "QT_SCALE_FACTOR_ROUNDING_POLICY",
        "QT_PLUGIN_PATH",
    ):
        q_env.remove(var)

    if q_env.contains("XDG_DATA_DIRS"):
        xdg_parts = [
            p
            for p in q_env.value("XDG_DATA_DIRS").split(os.pathsep)
            if p and "/tmp/.mount_" not in p
        ]
        if xdg_parts:
            q_env.insert("XDG_DATA_DIRS", os.pathsep.join(xdg_parts))
        else:
            q_env.remove("XDG_DATA_DIRS")

    if q_env.contains("LD_LIBRARY_PATH_ORIG"):
        orig_ld = q_env.value("LD_LIBRARY_PATH_ORIG")
        q_env.remove("LD_LIBRARY_PATH_ORIG")
        if orig_ld:
            q_env.insert("LD_LIBRARY_PATH", orig_ld)
        else:
            q_env.remove("LD_LIBRARY_PATH")
    elif q_env.contains("LD_LIBRARY_PATH"):
        parts = [
            p
            for p in q_env.value("LD_LIBRARY_PATH").split(os.pathsep)
            if p and "/tmp/.mount_" not in p
        ]
        if parts:
            q_env.insert("LD_LIBRARY_PATH", os.pathsep.join(parts))
        else:
            q_env.remove("LD_LIBRARY_PATH")


class JobStatus(enum.Enum):
    IDLE = "Idle"
    STARTING = "Starting"
    RUNNING = "Running"
    CONVERGED = "Converged"
    FINISHED = "Finished"
    FAILED = "Failed"
    STOPPED = "Stopped by User"


@dataclass
class OptimizationStep:
    cycle: int
    energy: Optional[float] = None
    delta_e: Optional[float] = None
    gradient_norm: Optional[float] = None
    step_norm: Optional[float] = None
    symbols: Optional[List[str]] = None
    coords: Optional[np.ndarray] = None  # (N, 3) in Angstroms
    is_converged: bool = False


class BaseCalcRunner(QtCore.QObject):
    """
    Abstract base runner managing an external calculation process.

    Signals:
        line_received(str, bool): Emitted on each stdout/stderr line (line, is_stderr).
        status_changed(JobStatus, str): Emitted when calculation status changes (status, message).
        step_updated(OptimizationStep): Emitted when a new geometry or energy step is parsed.
        finished(bool, str): Emitted on calculation completion (success, summary_message).
    """

    line_received = QtCore.pyqtSignal(str, bool)
    status_changed = QtCore.pyqtSignal(object, str)
    step_updated = QtCore.pyqtSignal(object)
    finished = QtCore.pyqtSignal(bool, str)
    artifacts_downloaded = QtCore.pyqtSignal(str)

    def __init__(self, parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.process: Optional[QtCore.QProcess] = None
        self.status: JobStatus = JobStatus.IDLE
        self.work_dir: str = ""
        self.input_file: str = ""
        self.log_file: str = ""
        self.steps: List[OptimizationStep] = []
        self._raw_log_buffer: List[str] = []

    def is_running(self) -> bool:
        return (
            self.process is not None
            and self.process.state() != QtCore.QProcess.ProcessState.NotRunning
        )

    def start_job(self, input_file: str, work_dir: Optional[str] = None, **kwargs) -> bool:
        """Subclasses implement command line assembly and process launch."""
        raise NotImplementedError

    def stop_job(self):
        """Terminate the active calculation cleanly."""
        if self.process and self.is_running():
            self._set_status(JobStatus.STOPPED, "Stopping calculation process...")
            self.process.terminate()
            if not self.process.waitForFinished(3000):
                self.process.kill()

    def _setup_process(
        self,
        program: str,
        arguments: List[str],
        work_dir: str,
        extra_env: Optional[Dict[str, str]] = None,
    ):
        self.process = QtCore.QProcess(self)
        self.process.setWorkingDirectory(work_dir)
        q_env = QtCore.QProcessEnvironment.systemEnvironment()
        _sanitize_qm_subprocess_env(q_env)
        if extra_env:
            for k, v in extra_env.items():
                q_env.insert(k, v)
        self.process.setProcessEnvironment(q_env)
        if getattr(self, "stdin_file", None) and os.path.isfile(self.stdin_file):
            self.process.setStandardInputFile(self.stdin_file)
        self.process.readyReadStandardOutput.connect(self._on_stdout_ready)
        self.process.readyReadStandardError.connect(self._on_stderr_ready)
        self.process.finished.connect(self._on_process_finished)
        self.process.errorOccurred.connect(self._on_process_error)

        self._set_status(JobStatus.STARTING, f"Starting {os.path.basename(program)}...")
        log.info(f"Launching process: {program} {' '.join(arguments)} in {work_dir}")
        self.process.start(program, arguments)

    def _on_stdout_ready(self):
        if not self.process:
            return
        while self.process.canReadLine():
            line_bytes = self.process.readLine()
            line = _ANSI_RE.sub(
                "", bytes(line_bytes).decode("utf-8", errors="replace").rstrip("\r\n")
            )
            self._raw_log_buffer.append(line)
            self.line_received.emit(line, False)
            self._parse_line(line)

    def _on_stderr_ready(self):
        if not self.process:
            return
        raw = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        for line in raw.splitlines():
            line = _ANSI_RE.sub("", line)
            self._raw_log_buffer.append(line)
            self.line_received.emit(line, True)
            if hasattr(self, "_out_fh") and getattr(self, "_out_fh") is not None:
                try:
                    self._out_fh.write(line + "\n")
                    self._out_fh.flush()
                except (OSError, IOError):
                    logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

    def _parse_line(self, line: str):
        """Subclasses override to extract step info on the fly."""
        pass

    def _on_process_finished(self, exit_code: int, exit_status: QtCore.QProcess.ExitStatus):
        if self.process:
            rem_out = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
            for line in rem_out.splitlines():
                if line:
                    self._raw_log_buffer.append(line)
                    self.line_received.emit(line, False)
                    self._parse_line(line)
            rem_err = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
            for line in rem_err.splitlines():
                if line:
                    self._raw_log_buffer.append(line)
                    self.line_received.emit(line, True)
                    if hasattr(self, "_out_fh") and getattr(self, "_out_fh") is not None:
                        try:
                            self._out_fh.write(line + "\n")
                            self._out_fh.flush()
                        except (OSError, IOError) as e:
                            log.debug("Failed writing stderr line to log file: %s", e)
        success = exit_code == 0 and exit_status == QtCore.QProcess.ExitStatus.NormalExit
        if success:
            self._set_status(JobStatus.FINISHED, f"Job finished successfully (code {exit_code})")
        else:
            self._set_status(JobStatus.FAILED, f"Job terminated with exit code {exit_code}")
        self.finished.emit(success, f"Exit code {exit_code}")

    def _on_process_error(self, err: QtCore.QProcess.ProcessError):
        msg = f"Process error: {err}"
        self._set_status(JobStatus.FAILED, msg)
        self.finished.emit(False, msg)

    def _set_status(self, status: JobStatus, message: str = ""):
        self.status = status
        self.last_error_message = message if status == JobStatus.FAILED else ""
        self._status_message = message
        self.status_changed.emit(status, message)
