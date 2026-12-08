---
name: Auto-launch VectorCraft
overview: Add `launch_if_not_open=True` to `connect_first` so a missing healthy `--control` instance starts VectorCraft with the same port/token-file args as the existing PowerShell launcher, then waits and connects.
todos:
  - id: helpers
    content: Add resolve_vectorcraft_exe + launch_control_instance (+ process-running check for --new-instance) in discovery.py
    status: completed
  - id: connect-first
    content: Wire launch_if_not_open / exe_path / launch_timeout into connect_first with post-launch poll
    status: completed
  - id: docs
    content: Update README auto-launch note and notebook discovery markdown
    status: completed
isProject: false
---

# Auto-launch VectorCraft from `connect_first`

## Behavior

When [`connect_first`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/discovery.py) finds no healthy control instance and `launch_if_not_open=True` (new default):

1. Resolve launch port: first explicit `ports` entry, else first `VECTORCRAFT_CONTROL_PORT(S)`, else `7979`.
2. Resolve token file: `token_file=` → `VECTORCRAFT_CONTROL_TOKEN_FILE` → `~/.vectorcraft-control-token` (same as [`DEFAULT_CONTROL_TOKEN_FILE`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/control.py)).
3. Resolve `vectorcraft.exe` (explicit `exe_path=` → `VECTORCRAFT_APP` → PATH → `C:\Program Files\VectorCraft\vectorcraft.exe` / x86).
4. `Popen` detached GUI with args matching the notebook / [`Launch VectorCraft with Control.ps1`](Spike3D/EXTERNAL/VectorCraft_Scripting/scripts/Launch%20VectorCraft%20with%20Control.ps1):

```text
vectorcraft.exe --control <port> --control-token-file <tokenFile> [--new-instance]
```

5. Set current-process env `VECTORCRAFT_CONTROL_PORT` and `VECTORCRAFT_CONTROL_TOKEN_FILE` (notebook parity so later probes/auth see the token file).
6. Poll `discover_instances` until healthy or `launch_timeout` (default ~45s), then `connect`; if still none, raise `NoInstanceError`.

`--new-instance` is added automatically only when a VectorCraft process is already running but no healthy control answered (so a second start can actually enable control). Otherwise omit it, matching the notebook.

```mermaid
flowchart TD
  start[connect_first] --> discover[discover_instances]
  discover -->|found| connect[connect first LiveInstance]
  discover -->|none and launch_if_not_open| launch[Popen vectorcraft.exe --control]
  discover -->|none and not launch| fail[NoInstanceError]
  launch --> wait[poll discover until timeout]
  wait -->|ready| connect
  wait -->|timeout| fail
```

## Code changes

Primary file: [`discovery.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/discovery.py)

- Add helpers (same module, keep surface small):
  - `resolve_vectorcraft_exe(...)`
  - `launch_control_instance(...)` → starts process, returns `Popen`
  - `_wait_for_instances(...)` → poll loop
- Extend signature (single-line style):

```python
def connect_first(..., launch_if_not_open: bool = True, exe_path: Optional[Union[str, Path]] = None, launch_timeout: float = 45.0, **live_kwargs) -> "LiveVectorCraft":
```

- Import `DEFAULT_CONTROL_TOKEN_FILE` / token-file env name from `control.py`; use `time.sleep` for polling.
- On missing exe: raise `VectorCraftError` with searched paths (no new error class unless needed).

Docs: update the “does not auto-launch” note in [`README.md`](Spike3D/EXTERNAL/VectorCraft_Scripting/README.md) to mention `launch_if_not_open` (default on; pass `False` to keep old raise-only behavior). Lightly update the live-discovery markdown in the notebook that says discovery does not launch (notebook already in context).

## Out of scope

- No changes to `discover_instances` itself (still probe-only).
- No change to the PowerShell script beyond remaining the CLI equivalent of the new Python path.
