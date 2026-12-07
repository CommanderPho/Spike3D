---
name: Control Token Auth
overview: Add VectorCraft 0.25+ control-channel token authentication to `vectorcraft_scripting` (resolve token from kwargs/env/file, authenticate on every connect/reconnect), update error/docs/notebook launch instructions, and cover auth with unit tests.
todos:
  - id: control-auth
    content: Add resolve_control_token + auth-on-connect in control.py; thread token through probe_control
    status: completed
  - id: wire-live-discovery
    content: Pass token/token_file through discovery.py and live.py; update NoInstanceError message
    status: completed
  - id: docs-notebook
    content: Update README Live GUI section and notebook Live session launch/hint cells
    status: completed
  - id: tests-auth
    content: Add test_control_auth.py with TCP stub covering auth, reconnect, probe
    status: completed
isProject: false
---

# VectorCraft control-token support

## Problem

VectorCraft **0.25.1+** (you have **0.25.3**) requires auth on every `--control` TCP connection. Port `7979` is listening, but `ui.inspect` returns `authentication required`, so [`probe_control`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/control.py) fails and discovery reports zero instances. The Python bridge never sends `auth`.

## Approach

Implement the **plain token** handshake only (not `auth.challenge` HMAC): after TCP connect, send `{"method":"auth","params":{"token":"…"}}` before any other method. Re-auth on every `connect()` / reconnect.

Token resolution order (first non-empty wins):

1. Explicit `token=` argument
2. Explicit `token_file=` argument (read file text, strip)
3. `VECTORCRAFT_CONTROL_TOKEN`
4. `VECTORCRAFT_CONTROL_TOKEN_FILE`

Missing token: still open the socket but skip `auth` (probe fails on 0.25+ as today). Wrong/missing token surfaces clearly via updated `NoInstanceError` / `ControlError` messages pointing at `--control-token-file` and the env vars.

```mermaid
sequenceDiagram
  participant Client as ControlConnection
  participant App as VectorCraft
  Client->>App: TCP connect 127.0.0.1:7979
  Client->>App: auth params.token
  App-->>Client: ok true
  Client->>App: ui.inspect
  App-->>Client: result
```

## Code changes

### [`control.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/control.py)

- Add `ENV_CONTROL_TOKEN = "VECTORCRAFT_CONTROL_TOKEN"`, `ENV_CONTROL_TOKEN_FILE = "VECTORCRAFT_CONTROL_TOKEN_FILE"`.
- Add `resolve_control_token(token=None, token_file=None) -> Optional[str]`.
- Extend `ControlConnection.__init__` with `token=` / `token_file=`; store `self.token`.
- In `connect()`, after socket open, if `self.token`: call `auth` via an internal send that does **not** recurse; raise `ControlError` if `ok` is false or connection closes.
- Add `authenticate()` for clarity (same `auth` call).
- Thread `token` / `token_file` through `probe_control(...)`.

### [`discovery.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/discovery.py) + [`live.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/live.py)

- Pass `token` / `token_file` into `probe_control`, `discover_instances`, `connect_first`, `LiveInstance.connect`, and `LiveVectorCraft` → `ControlConnection`.
- Keep default behavior: callers with env/`~/.vectorcraft-control-token` via `VECTORCRAFT_CONTROL_TOKEN_FILE` need no code changes beyond setting the env/file.

### [`errors.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/errors.py)

- Update `NoInstanceError` text to mention `--control PORT --control-token-file PATH` (and the two env vars), since bare `--control` is no longer enough on 0.25+.

### Docs / notebook (in context)

- [`README.md`](Spike3D/EXTERNAL/VectorCraft_Scripting/README.md) Live GUI section: launch with `--control-token-file`, show setting `$env:VECTORCRAFT_CONTROL_TOKEN_FILE`, note auth is automatic on connect/reconnect.
- [`notebooks/VectorCraft_Scripting.ipynb`](Spike3D/EXTERNAL/VectorCraft_Scripting/notebooks/VectorCraft_Scripting.ipynb): update the Live session markdown + the `NoInstanceError` start hint to include `--control-token-file`.

### Tests

- Add [`tests/test_control_auth.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/tests/test_control_auth.py): local threading TCP stub that requires `auth` before `ui.inspect`; assert `ControlConnection` auths on connect, re-auths on reconnect, and `probe_control` succeeds with token / fails without.
- Existing [`tests/test_live_auto_reconnect.py`](Spike3D/EXTERNAL/VectorCraft_Scripting/tests/test_live_auto_reconnect.py) keeps using injected fakes (no change required beyond remaining compatible).

## Out of scope

- `auth.challenge` HMAC handshake (MCP-style); plain `auth {token}` is enough for this loopback client.
- Changing VectorCraft itself or creating a token file on disk for the user.