"""Lightweight HPC / SLURM queue parser and monitor dialog."""

from __future__ import annotations

import shutil
import subprocess

from PyQt6 import QtWidgets


def parse_squeue_output(text: str) -> list[dict[str, str]]:
    """Parse ``squeue -o '%i|%j|%T|%M|%R'`` pipe-delimited output into job dicts."""
    jobs: list[dict[str, str]] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("JOBID"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        jobs.append(
            {
                "job_id": parts[0],
                "name": parts[1],
                "state": parts[2],
                "time": parts[3],
                "nodelist": parts[4],
            }
        )
    return jobs


class HpcMonitorDialog(QtWidgets.QDialog):
    """Modal dialog to inspect remote SLURM queue via SSH."""

    def __init__(self, parent=None, default_host: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("HPC / SLURM Queue Monitor")
        self.resize(620, 380)
        layout = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        self.host_edit = QtWidgets.QLineEdit(default_host)
        self.host_edit.setPlaceholderText("user@cluster.edu")
        self.btn_refresh = QtWidgets.QPushButton("Refresh Queue")
        self.btn_refresh.setObjectName("primaryButton")
        self.btn_refresh.clicked.connect(self.refresh_queue)
        top.addWidget(QtWidgets.QLabel("SSH Host:"))
        top.addWidget(self.host_edit, 1)
        top.addWidget(self.btn_refresh)
        layout.addLayout(top)

        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Job ID", "Name", "State", "Time", "Node / Reason"])
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        self.status_lbl = QtWidgets.QLabel("Enter an SSH host and click Refresh Queue.")
        layout.addWidget(self.status_lbl)

    def refresh_queue(self) -> None:
        if not shutil.which("ssh"):
            self.status_lbl.setText("ssh not found on PATH. Install OpenSSH client to monitor remote jobs.")
            return
        host = self.host_edit.text().strip()
        if not host:
            self.status_lbl.setText("Please enter an SSH host (e.g., user@cluster).")
            return
        try:
            res = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, "squeue -u $USER -o '%i|%j|%T|%M|%R'"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if res.returncode != 0:
                self.status_lbl.setText(res.stderr.strip() or f"ssh exited with code {res.returncode}")
                return
            jobs = parse_squeue_output(res.stdout)
            self.table.setRowCount(len(jobs))
            for r, job in enumerate(jobs):
                for c, key in enumerate(("job_id", "name", "state", "time", "nodelist")):
                    self.table.setItem(r, c, QtWidgets.QTableWidgetItem(job[key]))
            self.status_lbl.setText(f"Loaded {len(jobs)} job(s) from {host}.")
        except Exception as exc:
            self.status_lbl.setText(f"Error: {exc}")
