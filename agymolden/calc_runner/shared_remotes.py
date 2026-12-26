"""Shared remote/cluster & VPN registry (~/.config/agyapps/remotes.json) for AgyApps."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .remote_ssh import RemoteHostConfig


def shared_remotes_path() -> Path:
    """Resolve ~/.config/agyapps/remotes.json consistently across AgyApps."""
    override = os.environ.get("AGYAPPS_REMOTES_PATH", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg) / "agyapps" / "remotes.json"
    if os.name == "nt":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "agyapps" / "remotes.json"
    return Path.home() / ".config" / "agyapps" / "remotes.json"


def load_shared_raw(path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or shared_remotes_path()
    if not target.is_file():
        return {"version": 1, "remotes": [], "vpns": []}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("version", 1)
            data.setdefault("remotes", [])
            data.setdefault("vpns", [])
            return data
    except Exception:
        pass
    return {"version": 1, "remotes": [], "vpns": []}


def _safe_int(val: Any, default: int) -> int:
    try:
        if val is None or val == "":
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _write_shared_raw(data: Dict[str, Any], path: Optional[Path] = None) -> Path:
    target = path or shared_remotes_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, target)
    return target


def load_shared_remote_hosts(path: Optional[Path] = None) -> List[RemoteHostConfig]:
    """Load SSH/cluster profiles from remotes.json (skipping FTP-only entries)."""
    data = load_shared_raw(path)
    out: List[RemoteHostConfig] = []
    for item in data.get("remotes", []):
        if not isinstance(item, dict):
            continue
        if str(item.get("protocol", "sshfs")).lower() == "ftp":
            continue
        host = str(item.get("host") or "").strip()
        if not host:
            continue
        user = str(item.get("user") or "").strip()
        if "@" in host and not user:
            user, host = host.rsplit("@", 1)
        try:
            port = int(item.get("port") or 22)
        except (TypeError, ValueError):
            port = 22
        out.append(
            RemoteHostConfig(
                alias=str(item.get("name") or host),
                hostname=host,
                user=user or os.environ.get("USER", ""),
                identity_file=os.path.expanduser(str(item.get("identity_file") or "")),
                port=port,
                remote_workdir=str(item.get("remote_path") or "~/agymolden_scratch"),
                remote_python=str(item.get("remote_python") or "python3"),
                remote_wrapper=str(item.get("remote_wrapper") or "newBRORSEN.v04.12.py"),
                vpn_command=str(item.get("vpn_command") or ""),
                use_nice=bool(item.get("use_nice", True)),
                nice_value=_safe_int(item.get("nice_value"), 10),
                use_nohup=bool(item.get("use_nohup", True)),
                use_slurm=bool(item.get("use_slurm", False)),
                slurm_partition=str(item.get("slurm_partition") or ""),
                slurm_cpus=_safe_int(item.get("slurm_cpus"), 4),
                slurm_mem=str(item.get("slurm_mem") or "8GB"),
                slurm_time=str(item.get("slurm_time") or "24:00:00"),
            )
        )
    return out


def upsert_shared_remote(cfg: RemoteHostConfig, path: Optional[Path] = None) -> Path:
    """Insert or update a RemoteHostConfig in remotes.json, preserving unknown fields."""
    data = load_shared_raw(path)
    remotes = [r for r in data.get("remotes", []) if isinstance(r, dict)]
    name = (cfg.alias or cfg.hostname).strip()

    matched: Optional[Dict[str, Any]] = None
    for r in remotes:
        if r.get("name") == name or (
            r.get("host") == cfg.hostname and r.get("user", "") == cfg.user
        ):
            matched = r
            break

    if matched is None:
        matched = {"protocol": "sshfs"}
        remotes.append(matched)

    matched.pop("password", None)
    matched.update(
        {
            "name": name,
            "protocol": matched.get("protocol", "sshfs"),
            "host": cfg.hostname,
            "user": cfg.user,
            "port": int(cfg.port or 22),
            "remote_path": cfg.remote_workdir or ".",
            "identity_file": cfg.identity_file,
            "vpn_command": cfg.vpn_command,
            "remote_python": cfg.remote_python,
            "remote_wrapper": cfg.remote_wrapper,
            "use_nice": bool(cfg.use_nice),
            "nice_value": int(cfg.nice_value),
            "use_nohup": bool(cfg.use_nohup),
            "use_slurm": bool(cfg.use_slurm),
            "slurm_partition": cfg.slurm_partition,
            "slurm_cpus": int(cfg.slurm_cpus),
            "slurm_mem": cfg.slurm_mem,
            "slurm_time": cfg.slurm_time,
        }
    )
    data["remotes"] = remotes
    return _write_shared_raw(data, path)


def delete_shared_remote(name_or_host: str, path: Optional[Path] = None) -> bool:
    data = load_shared_raw(path)
    remotes = [r for r in data.get("remotes", []) if isinstance(r, dict)]
    before = len(remotes)
    remotes = [
        r
        for r in remotes
        if r.get("name") != name_or_host and r.get("host") != name_or_host
    ]
    if len(remotes) == before:
        return False
    data["remotes"] = remotes
    _write_shared_raw(data, path)
    return True


def list_shared_vpns(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    data = load_shared_raw(path)
    return [v for v in data.get("vpns", []) if isinstance(v, dict)]
