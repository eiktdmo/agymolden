"""
HPC Cluster Job Queue & Workload Manager for AgyMol.

Provides remote queue monitoring and management for:
- Slurm Workload Manager (squeue / scancel)
- PBS / Torque / Sun Grid Engine (qstat / qdel)

Features:
- Non-blocking remote query over SSH using configured host profiles
- Color-coded job states (RUNNING, PENDING, COMPLETED, FAILED)
- 1-Click remote job cancellation (scancel <id>)
- Automatic periodic polling or on-demand refresh
"""

import logging
import os
import shlex
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from PyQt6 import QtCore, QtGui, QtWidgets

from .remote_ssh import RemoteHostConfig, get_all_remote_hosts

log = logging.getLogger(__name__)


@dataclass
class HpcJobRecord:
    job_id: str
    name: str
    user: str
    state: str
    time_elapsed: str
    time_limit: str
    partition: str
    reason_or_nodes: str


def parse_squeue_output(raw_text: str) -> List[HpcJobRecord]:
    """
    Parse pipe-delimited or whitespace-separated Slurm squeue output.
    Expected format: JOBID|NAME|USER|STATE|TIME|TIME_LIMIT|PARTITION|NODELIST(REASON)
    """
    records: List[HpcJobRecord] = []
    lines = raw_text.strip().splitlines()
    if not lines:
        return records

    for line in lines:
        line = line.strip()
        if not line or line.lower().startswith("jobid"):
            continue

        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4:
                records.append(
                    HpcJobRecord(
                        job_id=parts[0],
                        name=parts[1] if len(parts) > 1 else "",
                        user=parts[2] if len(parts) > 2 else "",
                        state=parts[3] if len(parts) > 3 else "UNKNOWN",
                        time_elapsed=parts[4] if len(parts) > 4 else "",
                        time_limit=parts[5] if len(parts) > 5 else "",
                        partition=parts[6] if len(parts) > 6 else "",
                        reason_or_nodes=parts[7] if len(parts) > 7 else "",
                    )
                )
        else:
            # Fallback standard whitespace-separated squeue
            parts = line.split()
            if len(parts) >= 5:
                records.append(
                    HpcJobRecord(
                        job_id=parts[0],
                        partition=parts[1] if len(parts) > 1 else "",
                        name=parts[2] if len(parts) > 2 else "",
                        user=parts[3] if len(parts) > 3 else "",
                        state=parts[4] if len(parts) > 4 else "UNKNOWN",
                        time_elapsed=parts[5] if len(parts) > 5 else "",
                        reason_or_nodes=parts[6] if len(parts) > 6 else "",
                        time_limit="",
                    )
                )

    return records


def _build_hpc_ssh_argv(
    host_cfg: RemoteHostConfig, remote_cmd: str
) -> tuple[list[str], dict[str, str], str]:
    """Build SSH argv + env + display target from a RemoteHostConfig."""
    from .remote_ssh import _wrap_ssh_command

    if host_cfg.hostname:
        target = f"{host_cfg.user}@{host_cfg.hostname}" if host_cfg.user else host_cfg.hostname
    else:
        target = host_cfg.alias
    cmd_argv = ["ssh", "-o", "ConnectTimeout=5"]
    if host_cfg.password:
        cmd_argv.extend(["-o", "StrictHostKeyChecking=accept-new"])
    else:
        cmd_argv.extend(["-o", "BatchMode=yes"])
    if host_cfg.identity_file and os.path.isfile(host_cfg.identity_file):
        cmd_argv.extend(["-i", host_cfg.identity_file, "-o", "IdentitiesOnly=yes"])
    port = int(getattr(host_cfg, "port", 22) or 22)
    if port != 22:
        cmd_argv.extend(["-p", str(port)])
    cmd_argv.extend(["--", target, remote_cmd])
    wrapped, env = _wrap_ssh_command(cmd_argv, host_cfg.password)
    return wrapped, env, target


class _HpcCmdWorker(QtCore.QThread):
    done = QtCore.pyqtSignal(bool, str, str)

    def __init__(self, argv: list[str], env: dict[str, str], timeout: int, parent=None):
        super().__init__(parent)
        self._argv = argv
        self._env = env
        self._timeout = timeout

    def run(self):
        try:
            res = subprocess.run(
                self._argv,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                env=self._env,
            )
            self.done.emit(res.returncode == 0, res.stdout.strip(), res.stderr.strip())
        except subprocess.TimeoutExpired:
            self.done.emit(False, "", "timeout")
        except Exception as exc:
            self.done.emit(False, "", str(exc))


class HpcQueueWidget(QtWidgets.QWidget):
    """Interactive GUI widget for remote HPC queue monitoring."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.hosts: List[RemoteHostConfig] = get_all_remote_hosts()
        self.jobs: List[HpcJobRecord] = []
        self._busy: bool = False
        self._worker: Optional[_HpcCmdWorker] = None
        self._init_ui()

        # Polling timer (default 30 seconds, off by default)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30000)
        self.timer.timeout.connect(self.refresh_queue)

    def _init_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Header controls
        top_bar = QtWidgets.QHBoxLayout()
        top_bar.setSpacing(8)

        top_bar.addWidget(QtWidgets.QLabel("<b>Cluster Host:</b>"))
        self.combo_hosts = QtWidgets.QComboBox()
        self.combo_hosts.setMinimumWidth(160)
        for h in self.hosts:
            label = h.alias or h.hostname
            self.combo_hosts.addItem(f"🖥️ {label}", h)
        if not self.hosts:
            self.combo_hosts.addItem("Local (No SSH hosts)", None)
        top_bar.addWidget(self.combo_hosts)

        self.btn_refresh = QtWidgets.QPushButton("🔄 Refresh")
        self.btn_refresh.setStyleSheet(
            "background-color: #0284c7; color: white; font-weight: bold; padding: 2px 8px;"
        )
        self.btn_refresh.clicked.connect(self.refresh_queue)
        top_bar.addWidget(self.btn_refresh)

        self.chk_auto = QtWidgets.QCheckBox("Auto-Refresh (30s)")
        self.chk_auto.toggled.connect(lambda chk: self.timer.start() if chk else self.timer.stop())
        top_bar.addWidget(self.chk_auto)

        top_bar.addStretch()

        self.btn_cancel_job = QtWidgets.QPushButton("⏹ Cancel Job")
        self.btn_cancel_job.setStyleSheet(
            "background-color: #dc2626; color: white; font-weight: bold; padding: 2px 8px;"
        )
        self.btn_cancel_job.setToolTip("Cancel selected job on remote cluster (scancel <id>)")
        self.btn_cancel_job.clicked.connect(self._on_cancel_selected_job)
        top_bar.addWidget(self.btn_cancel_job)

        layout.addLayout(top_bar)

        # Table of Jobs
        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(
            ["Job ID", "Name", "User", "State", "Time", "Partition", "Nodes / Reason"]
        )
        header = self.table.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, stretch=1)

        # Status footer
        self.lbl_status = QtWidgets.QLabel("Queue idle. Click 'Refresh' to query remote cluster.")
        self.lbl_status.setStyleSheet("font-size: 11px;")
        layout.addWidget(self.lbl_status)

    def refresh_queue(self):
        """Query remote cluster for running/pending jobs asynchronously."""
        if getattr(self, "_busy", False):
            return
        host_cfg = self.combo_hosts.currentData()
        if not host_cfg or not isinstance(host_cfg, RemoteHostConfig):
            self.lbl_status.setText("No remote SSH host configured in ~/.ssh/config.")
            return

        user_arg = f"-u {shlex.quote(host_cfg.user)}" if host_cfg.user else ""
        # Format: JOBID|NAME|USER|STATE|TIME|TIME_LIMIT|PARTITION|NODELIST(REASON)
        remote_cmd = f"squeue {user_arg} -o '%i|%j|%u|%T|%M|%l|%P|%R' 2>/dev/null || qstat 2>/dev/null"
        cmd_argv, ssh_env, target = _build_hpc_ssh_argv(host_cfg, remote_cmd)

        self._busy = True
        self.lbl_status.setText(f"Querying {target}...")
        worker = _HpcCmdWorker(cmd_argv, ssh_env, timeout=8, parent=self)
        self._worker = worker

        def _on_done(ok: bool, out: str, err: str) -> None:
            self._busy = False
            if err == "timeout":
                self.lbl_status.setText(f"Connection to {target} timed out (check VPN / SSH).")
                return
            if not ok and not out:
                self.lbl_status.setText(f"Failed to query queue: {err or 'SSH error'}")
                return
            self.jobs = parse_squeue_output(out)
            self._populate_table()
            self.lbl_status.setText(f"Connected to {target}: {len(self.jobs)} job(s) in queue.")

        worker.done.connect(_on_done)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _populate_table(self):
        self.table.setRowCount(len(self.jobs))
        for row, job in enumerate(self.jobs):
            self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(job.job_id))
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(job.name))
            self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(job.user))

            item_state = QtWidgets.QTableWidgetItem(job.state)
            st_upper = job.state.upper()
            if "RUN" in st_upper:
                item_state.setForeground(QtGui.QBrush(QtGui.QColor("#34d399")))
            elif "PEND" in st_upper or "QUEUED" in st_upper:
                item_state.setForeground(QtGui.QBrush(QtGui.QColor("#f59e0b")))
            elif "FAIL" in st_upper or "CANCEL" in st_upper:
                item_state.setForeground(QtGui.QBrush(QtGui.QColor("#f87171")))
            self.table.setItem(row, 3, item_state)

            self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(job.time_elapsed))
            self.table.setItem(row, 5, QtWidgets.QTableWidgetItem(job.partition))
            self.table.setItem(row, 6, QtWidgets.QTableWidgetItem(job.reason_or_nodes))

    def _on_cancel_selected_job(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.jobs):
            QtWidgets.QMessageBox.information(
                self, "Cancel Job", "Please select a job from the table first."
            )
            return

        job = self.jobs[row]
        host_cfg = self.combo_hosts.currentData()
        if not host_cfg or not isinstance(host_cfg, RemoteHostConfig):
            return

        target = host_cfg.hostname or host_cfg.alias
        ret = QtWidgets.QMessageBox.question(
            self,
            "Confirm Cancellation",
            f"Are you sure you want to cancel Job ID <b>{job.job_id}</b> ({job.name}) on <b>{target}</b>?",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
        )
        if ret == QtWidgets.QMessageBox.StandardButton.Yes:
            jid_q = shlex.quote(str(job.job_id))
            cancel_argv, cancel_env, _ = _build_hpc_ssh_argv(
                host_cfg,
                f"scancel {jid_q} 2>/dev/null || qdel {jid_q} 2>/dev/null",
            )
            try:
                subprocess.run(cancel_argv, timeout=6, env=cancel_env)
                self.lbl_status.setText(f"Sent cancellation signal to Job {job.job_id}.")
                QtCore.QTimer.singleShot(1500, self.refresh_queue)
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Cancel Failed", f"Failed to cancel job {job.job_id}: {e}"
                )
