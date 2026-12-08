"""Discover running VectorCraft apps that expose the live control protocol."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, TYPE_CHECKING, Union

from .control import DEFAULT_CONTROL_PORT, DEFAULT_CONTROL_TOKEN_FILE, DEFAULT_HOST, ENV_CONTROL_TOKEN_FILE, probe_control
from .errors import NoInstanceError, VectorCraftError

if TYPE_CHECKING:
    from .live import LiveVectorCraft

ENV_CONTROL_PORT = "VECTORCRAFT_CONTROL_PORT"
ENV_CONTROL_PORTS = "VECTORCRAFT_CONTROL_PORTS"
ENV_APP = "VECTORCRAFT_APP"

_WINDOWS_APP_DEFAULTS = (
    Path(r"C:\Program Files\VectorCraft\vectorcraft.exe"),
    Path(r"C:\Program Files (x86)\VectorCraft\vectorcraft.exe"),
)


@dataclass
class LiveInstance:
    """A VectorCraft process answering the control protocol on loopback."""

    host: str
    port: int
    pid: Optional[int] = None
    ui_inspect: Dict[str, Any] = field(default_factory=dict)


    def connect(self, **kwargs) -> "LiveVectorCraft":
        from .live import LiveVectorCraft
        return LiveVectorCraft(host=self.host, port=self.port, **kwargs)


def _parse_port_list(value: str) -> List[int]:
    ports: List[int] = []
    for part in value.replace(";", ",").split(","):
        token = part.strip()
        if not token:
            continue
        ports.append(int(token))
    ## END for part in value.replace(";", ",").split(",")...

    return ports


def _env_candidate_ports() -> List[int]:
    ports: List[int] = []
    single = os.environ.get(ENV_CONTROL_PORT)
    if single:
        ports.extend(_parse_port_list(single))
    multi = os.environ.get(ENV_CONTROL_PORTS)
    if multi:
        ports.extend(_parse_port_list(multi))
    return ports


def _windows_vectorcraft_listen_ports() -> List[tuple[int, Optional[int]]]:
    """Return ``(port, pid)`` for loopback listeners owned by ``vectorcraft`` processes."""
    if sys.platform != "win32":
        return []
    ps = r"""
$names = @('vectorcraft','VectorCraft','vectorcraft-cli')
$procs = Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }
if (-not $procs) { exit 0 }
$pids = $procs | Select-Object -ExpandProperty Id
Get-NetTCPConnection -State Listen -LocalAddress 127.0.0.1 -ErrorAction SilentlyContinue |
  Where-Object { $pids -contains $_.OwningProcess } |
  ForEach-Object { '{0}`t{1}' -f $_.LocalPort, $_.OwningProcess }
"""
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    found: List[tuple[int, Optional[int]]] = []
    for line in (completed.stdout or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split("\t")
        try:
            port = int(parts[0])
            pid = int(parts[1]) if len(parts) > 1 and parts[1] else None
        except ValueError:
            continue
        found.append((port, pid))
    ## END for line in (completed.stdout or "").splitlines()...

    return found


def _dedupe_ports(ports: Iterable[int]) -> List[int]:
    seen: Set[int] = set()
    ordered: List[int] = []
    for port in ports:
        if port in seen:
            continue
        seen.add(port)
        ordered.append(int(port))
    ## END for port in ports...

    return ordered


def collect_candidate_ports(ports: Optional[Sequence[int]] = None, *, include_windows_process_scan: bool = True) -> List[int]:
    """Build the ordered list of ports to probe (without connecting)."""
    candidates: List[int] = []
    if ports is not None:
        candidates.extend(int(p) for p in ports)
    else:
        candidates.extend(_env_candidate_ports())
        candidates.append(DEFAULT_CONTROL_PORT)
        if include_windows_process_scan:
            candidates.extend(port for port, _pid in _windows_vectorcraft_listen_ports())
    return _dedupe_ports(candidates)


def discover_instances(ports: Optional[Sequence[int]] = None, *, host: str = DEFAULT_HOST, connect_timeout: float = 0.35, include_windows_process_scan: bool = True, token: Optional[str] = None, token_file: Optional[Union[str, Path]] = None) -> List[LiveInstance]:
    """Probe candidate ports; return those that answer ``ui.inspect`` (after control auth when a token is available)."""
    pid_by_port: Dict[int, Optional[int]] = {}
    if include_windows_process_scan and ports is None:
        for port, pid in _windows_vectorcraft_listen_ports():
            pid_by_port[port] = pid
        ## END for port, pid in _windows_vectorcraft_listen_ports()...

    instances: List[LiveInstance] = []
    for port in collect_candidate_ports(ports, include_windows_process_scan=include_windows_process_scan):
        snapshot = probe_control(host=host, port=port, connect_timeout=connect_timeout, token=token, token_file=token_file)
        if snapshot is None:
            continue
        ui = snapshot if isinstance(snapshot, dict) else {"value": snapshot}
        instances.append(LiveInstance(host=host, port=port, pid=pid_by_port.get(port), ui_inspect=ui))
    ## END for port in collect_candidate_ports(ports, include_windows_process_scan=include_windows_process_scan)...

    return instances


def resolve_vectorcraft_exe(explicit: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the VectorCraft GUI binary path.

    Search order:
      1. ``explicit`` argument
      2. ``VECTORCRAFT_APP`` environment variable
      3. ``PATH`` (``vectorcraft`` / ``vectorcraft.exe``)
      4. Windows default install locations under Program Files
    """
    searched: List[str] = []
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_value = os.environ.get(ENV_APP)
    if env_value:
        candidates.append(Path(env_value))
    for name in ("vectorcraft", "vectorcraft.exe"):
        which = shutil.which(name)
        if which:
            candidates.append(Path(which))
    ## END for name in ("vectorcraft", "vectorcraft.exe")...

    if sys.platform == "win32":
        candidates.extend(_WINDOWS_APP_DEFAULTS)

    for candidate in candidates:
        searched.append(str(candidate))
        try:
            resolved = candidate.expanduser().resolve(strict=False)
        except OSError:
            continue
        if resolved.is_file():
            return resolved
    ## END for candidate in candidates...

    paths = "\n  - ".join(searched) if searched else "(none)"
    raise VectorCraftError(
        "vectorcraft.exe not found. Set VECTORCRAFT_APP, add it to PATH, "
        f"or install VectorCraft. Searched:\n  - {paths}"
    )


def _resolve_launch_port(ports: Optional[Sequence[int]] = None) -> int:
    if ports is not None and len(ports) > 0:
        return int(ports[0])
    env_ports = _env_candidate_ports()
    if env_ports:
        return int(env_ports[0])
    return DEFAULT_CONTROL_PORT


def _resolve_launch_token_file(token_file: Optional[Union[str, Path]] = None) -> Path:
    if token_file is not None:
        return Path(token_file).expanduser()
    env_file = os.environ.get(ENV_CONTROL_TOKEN_FILE)
    if env_file:
        return Path(env_file).expanduser()
    return Path(DEFAULT_CONTROL_TOKEN_FILE)


def _windows_vectorcraft_process_running() -> bool:
    """True when a VectorCraft GUI/CLI process is running on Windows."""
    if sys.platform != "win32":
        return False
    ps = r"""
$names = @('vectorcraft','VectorCraft','vectorcraft-cli')
$procs = Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }
if ($procs) { '1' } else { '0' }
"""
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return (completed.stdout or "").strip() == "1"


def launch_control_instance(*, port: int = DEFAULT_CONTROL_PORT, token_file: Optional[Union[str, Path]] = None, exe_path: Optional[Union[str, Path]] = None, new_instance: bool = False) -> subprocess.Popen:
    """Start VectorCraft with ``--control`` / ``--control-token-file`` (detached GUI process)."""
    exe = resolve_vectorcraft_exe(exe_path)
    resolved_token_file = _resolve_launch_token_file(token_file)
    resolved_token_file.parent.mkdir(parents=True, exist_ok=True)

    args: List[str] = [str(exe), "--control", str(int(port)), "--control-token-file", str(resolved_token_file)]
    if new_instance:
        args.append("--new-instance")

    os.environ[ENV_CONTROL_PORT] = str(int(port))
    os.environ[ENV_CONTROL_TOKEN_FILE] = str(resolved_token_file)

    popen_kwargs: Dict[str, Any] = {}
    if sys.platform == "win32":
        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP — GUI survives the parent notebook/kernel.
        popen_kwargs["creationflags"] = 0x00000008 | 0x00000200
        popen_kwargs["close_fds"] = True
    else:
        popen_kwargs["start_new_session"] = True

    return subprocess.Popen(args, **popen_kwargs)


def _wait_for_instances(*, ports: Sequence[int], host: str, connect_timeout: float, token: Optional[str], token_file: Optional[Union[str, Path]], launch_timeout: float, poll_interval: float = 0.5) -> List[LiveInstance]:
    deadline = time.monotonic() + float(launch_timeout)
    while time.monotonic() < deadline:
        instances = discover_instances(ports=ports, host=host, connect_timeout=connect_timeout, include_windows_process_scan=False, token=token, token_file=token_file)
        if instances:
            return instances
        time.sleep(poll_interval)
    ## END while time.monotonic() < deadline...

    return []


def connect_first(ports: Optional[Sequence[int]] = None, *, host: str = DEFAULT_HOST, connect_timeout: float = 0.35, include_windows_process_scan: bool = True, token: Optional[str] = None, token_file: Optional[Union[str, Path]] = None, launch_if_not_open: bool = True, exe_path: Optional[Union[str, Path]] = None, launch_timeout: float = 45.0, **live_kwargs) -> "LiveVectorCraft":
    """Connect to the first healthy control instance, launching VectorCraft when none is found (unless ``launch_if_not_open=False``)."""
    searched = collect_candidate_ports(ports, include_windows_process_scan=include_windows_process_scan)
    instances = discover_instances(ports=searched, host=host, connect_timeout=connect_timeout, include_windows_process_scan=False, token=token, token_file=token_file)
    if not instances and launch_if_not_open:
        launch_port = _resolve_launch_port(ports)
        launch_token_file = _resolve_launch_token_file(token_file)
        new_instance = _windows_vectorcraft_process_running()
        launch_control_instance(port=launch_port, token_file=launch_token_file, exe_path=exe_path, new_instance=new_instance)
        # Prefer the launched port first, then any other previously searched candidates.
        wait_ports = _dedupe_ports([launch_port, *searched])
        # After launch, prefer the token file we just configured when the caller did not pass one.
        if token_file is None:
            token_file = launch_token_file
        instances = _wait_for_instances(ports=wait_ports, host=host, connect_timeout=connect_timeout, token=token, token_file=token_file, launch_timeout=launch_timeout)
        searched = wait_ports
    if not instances:
        raise NoInstanceError(searched)
    live_kwargs.setdefault("token", token)
    live_kwargs.setdefault("token_file", token_file)
    return instances[0].connect(**live_kwargs)
