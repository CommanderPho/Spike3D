"""Unit tests for VectorCraft 0.25+ control-channel token authentication."""

from __future__ import annotations

import json
import socket
import threading
from typing import Any, Dict, List

import pytest

from vectorcraft_scripting.control import ControlConnection, ENV_CONTROL_TOKEN, ENV_CONTROL_TOKEN_FILE, probe_control, resolve_control_token
from vectorcraft_scripting.errors import ControlError


class AuthControlStub:
    """Loopback JSON-lines server that requires ``auth`` before other methods."""

    def __init__(self, expected_token: str = "deadbeef" * 8):
        self.expected_token = expected_token
        self.auth_count = 0
        self.methods: List[str] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="AuthControlStub", daemon=True)


    def start(self) -> "AuthControlStub":
        self._thread.start()
        return self


    def stop(self) -> None:
        self._stop.set()
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()
        ## END while not self._stop.is_set()...


    def _handle_client(self, conn: socket.socket) -> None:
        authenticated = False
        try:
            conn.settimeout(2.0)
            reader = conn.makefile("r", encoding="utf-8", newline="\n")
            while not self._stop.is_set():
                line = reader.readline()
                if not line:
                    break
                try:
                    request = json.loads(line)
                except json.JSONDecodeError:
                    self._reply(conn, {"ok": False, "error": "invalid json", "id": None})
                    break
                method = request.get("method")
                req_id = request.get("id")
                self.methods.append(str(method))
                if method == "auth":
                    params = request.get("params") or {}
                    token = params.get("token")
                    if token == self.expected_token:
                        self.auth_count += 1
                        authenticated = True
                        self._reply(conn, {"id": req_id, "ok": True, "result": {"authenticated": True}})
                    else:
                        self._reply(conn, {"id": req_id, "ok": False, "error": "authentication required"})
                        break
                    continue
                if not authenticated:
                    self._reply(conn, {"id": req_id, "ok": False, "error": "authentication required"})
                    break
                if method == "ui.inspect":
                    self._reply(conn, {"id": req_id, "ok": True, "result": {"tool": "select", "stub": True}})
                else:
                    self._reply(conn, {"id": req_id, "ok": False, "error": f"unknown method {method}"})
            ## END while not self._stop.is_set()...
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass


    @staticmethod
    def _reply(conn: socket.socket, payload: Dict[str, Any]) -> None:
        conn.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))


@pytest.fixture
def auth_stub():
    stub = AuthControlStub().start()
    try:
        yield stub
    finally:
        stub.stop()


def test_resolve_control_token_order(tmp_path, monkeypatch):
    token_file = tmp_path / "tok.txt"
    token_file.write_text("file-token\n", encoding="utf-8")
    env_file = tmp_path / "env-tok.txt"
    env_file.write_text("env-file-token\n", encoding="utf-8")
    default_file = tmp_path / "default-token"
    default_file.write_text("default-home-token\n", encoding="utf-8")
    monkeypatch.setattr("vectorcraft_scripting.control.DEFAULT_CONTROL_TOKEN_FILE", default_file)
    monkeypatch.setenv(ENV_CONTROL_TOKEN, "env-token")
    monkeypatch.setenv(ENV_CONTROL_TOKEN_FILE, str(env_file))

    assert resolve_control_token(token="explicit") == "explicit"
    assert resolve_control_token(token_file=token_file) == "file-token"
    assert resolve_control_token() == "env-token"
    monkeypatch.delenv(ENV_CONTROL_TOKEN)
    assert resolve_control_token() == "env-file-token"
    monkeypatch.delenv(ENV_CONTROL_TOKEN_FILE)
    assert resolve_control_token() == "default-home-token"
    default_file.unlink()
    assert resolve_control_token() is None


def test_control_connection_auths_on_connect(auth_stub):
    with ControlConnection(host="127.0.0.1", port=auth_stub.port, token=auth_stub.expected_token, connect_timeout=1.0) as conn:
        result = conn.ui_inspect()
    assert result == {"tool": "select", "stub": True}
    assert auth_stub.auth_count == 1
    assert auth_stub.methods[0] == "auth"
    assert "ui.inspect" in auth_stub.methods


def test_control_connection_reauths_on_reconnect(auth_stub):
    conn = ControlConnection(host="127.0.0.1", port=auth_stub.port, token=auth_stub.expected_token, connect_timeout=1.0)
    try:
        conn.ui_inspect()
        conn.connect()
        conn.ui_inspect()
    finally:
        conn.close()
    assert auth_stub.auth_count == 2


def test_probe_control_succeeds_with_token(auth_stub):
    snapshot = probe_control(host="127.0.0.1", port=auth_stub.port, token=auth_stub.expected_token, connect_timeout=1.0)
    assert snapshot == {"tool": "select", "stub": True}


def test_probe_control_fails_without_token(auth_stub, monkeypatch):
    monkeypatch.delenv(ENV_CONTROL_TOKEN, raising=False)
    monkeypatch.delenv(ENV_CONTROL_TOKEN_FILE, raising=False)
    snapshot = probe_control(host="127.0.0.1", port=auth_stub.port, connect_timeout=1.0)
    assert snapshot is None


def test_wrong_token_raises_control_error(auth_stub):
    with pytest.raises(ControlError, match="authentication required"):
        ControlConnection(host="127.0.0.1", port=auth_stub.port, token="wrong", connect_timeout=1.0)
